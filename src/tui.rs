//! Live terminal instrument panel (ratatui) for Wattdog.
//! Displays real-time hardware Watts, C-state residency, in-kernel NN decisions,
//! online CMA-ES loss curve, kernel p50/p95/p99 latency, top processes, and
//! interactive safe sysfs optimization with instant rollback.

use anyhow::Result;
use crossterm::event::{self, Event, KeyCode, KeyModifiers};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Block, Borders, Cell, Gauge, Paragraph, Row, Sparkline, Table, Tabs, Wrap,
};
use ratatui::{Frame, Terminal};
use std::io;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use crate::nn::{EvalMetrics, NnWeights, OnlineCmaEs};
use crate::optimize::{
    apply_safe_tweaks, audit_hardware, default_snapshot_path, restore_snapshot, HardwareTweak,
};
use crate::scheduler::{KernelPidStat, KernelStatsDelta, WattdogScheduler};
use crate::telemetry::{HardwareSnapshot, TelemetryReader};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tab {
    Dashboard,
    Optimize,
}

pub struct TuiOptions {
    pub train_enabled: bool,
    pub lat_budget_us: u64,
    pub weights_path: PathBuf,
    pub initial_weights: NnWeights,
}

struct AppState {
    tab: Tab,
    watt_history: Vec<u64>, // milliwatts for Sparkline
    loss_history: Vec<u64>, // scaled x100 for Sparkline
    hw: HardwareSnapshot,
    kstats: KernelStatsDelta,
    kpids: Vec<KernelPidStat>,
    tweaks: Vec<HardwareTweak>,
    train_enabled: bool,
    nn_attached: bool,
    nn_enabled: bool,
    cma: OnlineCmaEs,
    status_msg: String,
    weights_path: PathBuf,
    last_eval: Instant,
    eval_watts_sum: f64,
    eval_watts_cnt: u32,
    eval_p99_max: f64,
    eval_guard_trips: u64,
    eval_c3_sum: f64,
    safety_rejections: u64,
}

pub fn run_tui(
    mut tel: TelemetryReader,
    mut sched: Option<WattdogScheduler<'_>>,
    opts: TuiOptions,
    attach_err: Option<String>,
) -> Result<()> {
    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;

    let nn_attached = sched.is_some();
    let nn_enabled = sched.as_ref().map(|s| s.nn_enabled()).unwrap_or(false);
    let status_msg = if nn_attached {
        "In-kernel sched_ext NN attached (live Q10 MLP + online CMA-ES)".into()
    } else if let Some(err) = attach_err {
        format!("Diagnostic mode (kernel NN not attached: {err})")
    } else {
        "Diagnostic mode (run with sudo to attach in-kernel sched_ext NN)".into()
    };

    let hw = tel.sample();
    let tweaks = audit_hardware();
    let cma = OnlineCmaEs::new(opts.initial_weights, opts.lat_budget_us as f64, 0x5744_4F47);

    let mut state = AppState {
        tab: Tab::Dashboard,
        watt_history: Vec::with_capacity(120),
        loss_history: Vec::with_capacity(120),
        hw,
        kstats: KernelStatsDelta::default(),
        kpids: Vec::new(),
        tweaks,
        train_enabled: opts.train_enabled && nn_attached,
        nn_attached,
        nn_enabled,
        cma,
        status_msg,
        weights_path: opts.weights_path,
        last_eval: Instant::now(),
        eval_watts_sum: 0.0,
        eval_watts_cnt: 0,
        eval_p99_max: 0.0,
        eval_guard_trips: 0,
        eval_c3_sum: 0.0,
        safety_rejections: 0,
    };

    let tick_rate = Duration::from_millis(500);
    let mut last_tick = Instant::now();

    let res = (|| -> Result<()> {
        loop {
            terminal.draw(|f| draw_ui(f, &state))?;

            let timeout = tick_rate.saturating_sub(last_tick.elapsed());
            if event::poll(timeout)? {
                if let Event::Key(key) = event::read()? {
                    if key.code == KeyCode::Char('q')
                        || (key.code == KeyCode::Char('c')
                            && key.modifiers.contains(KeyModifiers::CONTROL))
                    {
                        break;
                    }
                    match key.code {
                        KeyCode::Tab => {
                            state.tab = match state.tab {
                                Tab::Dashboard => Tab::Optimize,
                                Tab::Optimize => Tab::Dashboard,
                            };
                            if state.tab == Tab::Optimize {
                                state.tweaks = audit_hardware();
                            }
                        }
                        KeyCode::Char('t') => {
                            if state.nn_attached {
                                state.train_enabled = !state.train_enabled;
                                if !state.train_enabled {
                                    // Lock in best weights when pausing training
                                    if let Some(s) = sched.as_mut() {
                                        let _ = s.hot_swap_weights(
                                            &state.cma.best_weights,
                                            state.cma.generation,
                                        );
                                    }
                                    state.status_msg =
                                        "Online CMA-ES paused — locked to best NN weights".into();
                                } else {
                                    state.status_msg = "Online CMA-ES training resumed".into();
                                }
                            } else {
                                state.status_msg =
                                    "Cannot train: kernel NN not attached (run with sudo)".into();
                            }
                        }
                        KeyCode::Char('n') => {
                            if let Some(s) = sched.as_mut() {
                                let next = !s.nn_enabled();
                                if s.set_nn_enabled(next).is_ok() {
                                    state.nn_enabled = next;
                                    state.status_msg = if next {
                                        "In-kernel NN ENABLED (live scheduling + cpuperf)".into()
                                    } else {
                                        "In-kernel NN BYPASSED (pass-through A/B comparison)".into()
                                    };
                                }
                            }
                        }
                        KeyCode::Char('a') => {
                            let snap = default_snapshot_path();
                            match apply_safe_tweaks(&snap) {
                                Ok((n, notes)) => {
                                    state.tweaks = audit_hardware();
                                    state.status_msg = if notes.is_empty() {
                                        format!("Applied {n} safe hardware power optimizations (snapshot saved)")
                                    } else {
                                        format!("Applied {n} tweaks ({} skipped/denied)", notes.len())
                                    };
                                }
                                Err(e) => {
                                    state.status_msg = format!("Optimize failed: {e}");
                                }
                            }
                        }
                        KeyCode::Char('r') => {
                            let snap = default_snapshot_path();
                            match restore_snapshot(&snap) {
                                Ok((n, errs)) => {
                                    state.tweaks = audit_hardware();
                                    state.status_msg = format!(
                                        "Restored {n} sysfs knobs from snapshot ({} errors)",
                                        errs.len()
                                    );
                                }
                                Err(e) => {
                                    state.status_msg = format!("Restore failed: {e}");
                                }
                            }
                        }
                        KeyCode::Char('s') => {
                            match state.cma.best_weights.save_profile(
                                &state.weights_path,
                                state.cma.generation,
                                state.cma.best_loss,
                            ) {
                                Ok(_) => {
                                    state.status_msg = format!(
                                        "Saved NN weights (gen {}) to {}",
                                        state.cma.generation,
                                        state.weights_path.display()
                                    );
                                }
                                Err(e) => {
                                    state.status_msg = format!("Save failed: {e}");
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }

            if last_tick.elapsed() >= tick_rate {
                last_tick = Instant::now();
                state.hw = tel.sample();

                if let Some(w) = state.hw.primary_watts {
                    state.watt_history.push((w * 100.0).round().max(0.0) as u64);
                    if state.watt_history.len() > 100 {
                        state.watt_history.remove(0);
                    }
                }

                if let Some(s) = sched.as_mut() {
                    if s.exited() {
                        let _ = s.report_exit();
                        state.nn_attached = false;
                        state.nn_enabled = false;
                        state.train_enabled = false;
                        state.status_msg =
                            "sched_ext exited cleanly; returned to stock EEVDF".into();
                        sched = None;
                    } else {
                        state.kstats = s.read_stats_delta();
                        state.kpids = s.read_top_pids(10);

                        if state.train_enabled && state.nn_enabled {
                            if let Some(w) = state.hw.primary_watts {
                                state.eval_watts_sum += w;
                                state.eval_watts_cnt += 1;
                            }
                            state.eval_p99_max = state.eval_p99_max.max(state.kstats.p99_lat_us);
                            state.eval_guard_trips += state.kstats.lat_guard_trips;
                            state.eval_c3_sum += state.hw.deepest_cstate_pct;

                            // Evaluate each candidate over a 1.5s hardware window
                            if state.last_eval.elapsed() >= Duration::from_millis(1500)
                                && state.eval_watts_cnt > 0
                            {
                                let avg_w = state.eval_watts_sum / state.eval_watts_cnt as f64;
                                let avg_c3 = state.eval_c3_sum / state.eval_watts_cnt as f64;
                                let (next_w, gen_done, rejected) =
                                    state.cma.report_and_next(EvalMetrics {
                                        avg_watts: avg_w,
                                        p99_lat_us: state.eval_p99_max,
                                        guard_trips: state.eval_guard_trips,
                                        c3_pct: avg_c3,
                                    });
                                if rejected {
                                    state.safety_rejections += 1;
                                    // Immediately protect responsiveness with incumbent best
                                    let _ = s.hot_swap_weights(
                                        &state.cma.best_weights,
                                        state.cma.generation,
                                    );
                                    state.status_msg = format!(
                                        "Guardrail rejected candidate (p99={:.0}us) — reverted to best",
                                        state.eval_p99_max
                                    );
                                } else {
                                    let _ = s.hot_swap_weights(&next_w, state.cma.generation);
                                    if gen_done {
                                        state.status_msg = format!(
                                            "CMA-ES gen {} complete | best loss {:.2} | sigma {:.3}",
                                            state.cma.generation,
                                            state.cma.best_loss,
                                            state.cma.sigma()
                                        );
                                    }
                                }

                                state.loss_history.push(
                                    (state.cma.last_loss * 100.0).clamp(0.0, 50_000.0) as u64,
                                );
                                if state.loss_history.len() > 100 {
                                    state.loss_history.remove(0);
                                }

                                state.last_eval = Instant::now();
                                state.eval_watts_sum = 0.0;
                                state.eval_watts_cnt = 0;
                                state.eval_p99_max = 0.0;
                                state.eval_guard_trips = 0;
                                state.eval_c3_sum = 0.0;
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    })();

    disable_raw_mode()?;
    execute!(terminal.backend_mut(), LeaveAlternateScreen)?;
    terminal.show_cursor()?;

    // Dropping `sched` cleanly detaches sched_ext and hands back to stock EEVDF
    drop(sched);
    res
}

fn draw_ui(f: &mut Frame, s: &AppState) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Min(10),
            Constraint::Length(2),
        ])
        .split(f.area());

    draw_header(f, chunks[0], s);

    match s.tab {
        Tab::Dashboard => draw_dashboard(f, chunks[1], s),
        Tab::Optimize => draw_optimize(f, chunks[1], s),
    }

    draw_footer(f, chunks[2], s);
}

fn draw_header(f: &mut Frame, area: Rect, s: &AppState) {
    let row = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Min(30), Constraint::Length(26)])
        .split(area);

    let mode_badge = if !s.nn_attached {
        Span::styled(" DIAGNOSTIC ", Style::default().bg(Color::DarkGray).fg(Color::White))
    } else if !s.nn_enabled {
        Span::styled(" NN BYPASSED ", Style::default().bg(Color::Yellow).fg(Color::Black))
    } else if s.train_enabled {
        Span::styled(
            " KERNEL NN · TRAINING ",
            Style::default()
                .bg(Color::Green)
                .fg(Color::Black)
                .add_modifier(Modifier::BOLD),
        )
    } else {
        Span::styled(
            " KERNEL NN · ACTIVE ",
            Style::default()
                .bg(Color::Cyan)
                .fg(Color::Black)
                .add_modifier(Modifier::BOLD),
        )
    };

    let watt_str = s
        .hw
        .primary_watts
        .map(|w| format!("{w:.2} W ({})", s.hw.primary_source))
        .unwrap_or_else(|| "n/a".into());
    let bat_str = s
        .hw
        .battery
        .as_ref()
        .map(|b| {
            let eta = b
                .remaining_hours
                .map(|h| format!(" ({h:.1}h left)"))
                .unwrap_or_default();
            format!("BAT {}% {}{}", b.capacity_pct, b.status, eta)
        })
        .unwrap_or_else(|| "AC".into());

    let header = Paragraph::new(Line::from(vec![
        Span::styled(
            " WATTDOG ",
            Style::default()
                .fg(Color::LightGreen)
                .add_modifier(Modifier::BOLD),
        ),
        mode_badge,
        Span::raw("  │  "),
        Span::styled(watt_str, Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD)),
        Span::raw("  │  "),
        Span::styled(
            format!("Deep-C {:.1}%", s.hw.deepest_cstate_pct),
            Style::default().fg(Color::Cyan),
        ),
        Span::raw("  │  "),
        Span::raw(bat_str),
    ]))
    .block(Block::default().borders(Borders::ALL));
    f.render_widget(header, row[0]);

    let titles = vec!["1: Dashboard", "2: Optimize"];
    let tabs = Tabs::new(titles)
        .block(Block::default().borders(Borders::ALL))
        .select(match s.tab {
            Tab::Dashboard => 0,
            Tab::Optimize => 1,
        })
        .highlight_style(
            Style::default()
                .fg(Color::LightGreen)
                .add_modifier(Modifier::BOLD),
        );
    f.render_widget(tabs, row[1]);
}

fn draw_dashboard(f: &mut Frame, area: Rect, s: &AppState) {
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(11), Constraint::Min(9)])
        .split(area);

    let top = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
        .split(rows[0]);

    // Left top: Power Sparkline + RAPL/CPU summary
    let power_chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(4), Constraint::Min(4)])
        .split(top[0]);

    let pkg = s
        .hw
        .rapl
        .package_w
        .map(|w| format!("{w:.2}W"))
        .unwrap_or_else(|| "n/a".into());
    let core = s
        .hw
        .rapl
        .core_w
        .map(|w| format!("{w:.2}W"))
        .unwrap_or_else(|| "n/a".into());
    let bat_w = s
        .hw
        .battery
        .as_ref()
        .and_then(|b| b.power_w)
        .map(|w| format!("{w:.2}W"))
        .unwrap_or_else(|| "n/a".into());

    let pinfo = Paragraph::new(vec![
        Line::from(format!(
            "RAPL Pkg: {pkg}  Core: {core}  Battery: {bat_w}"
        )),
        Line::from(format!(
            "CPU: {:.0} MHz  Gov: {}  EPP: {}  C0 Active: {:.1}%",
            s.hw.avg_freq_mhz, s.hw.governor, s.hw.epp, s.hw.c0_active_pct
        )),
    ])
    .block(
        Block::default()
            .title(" Hardware Power & Clocks ")
            .borders(Borders::ALL),
    );
    f.render_widget(pinfo, power_chunks[0]);

    let spark = Sparkline::default()
        .block(
            Block::default()
                .title(" Live Power Trace (cW) ")
                .borders(Borders::ALL),
        )
        .data(&s.watt_history)
        .style(Style::default().fg(Color::Yellow));
    f.render_widget(spark, power_chunks[1]);

    // Right top: In-Kernel NN Telemetry & Online CMA-ES
    let nn_chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Length(3),
            Constraint::Min(3),
        ])
        .split(top[1]);

    let perf_ratio = (s.kstats.avg_perf / 1024.0).clamp(0.0, 1.0);
    let perf_gauge = Gauge::default()
        .block(
            Block::default()
                .title(" In-Kernel NN: Avg cpuperf Target ")
                .borders(Borders::ALL),
        )
        .gauge_style(Style::default().fg(Color::Cyan))
        .ratio(perf_ratio)
        .label(format!(
            "{:.0}/1024  (Pack: {:.0}% | Bias: {:+})",
            s.kstats.avg_perf, s.kstats.pack_ratio_pct, s.kstats.last_pack_bias
        ));
    f.render_widget(perf_gauge, nn_chunks[0]);

    let nn_lines = if s.nn_attached {
        vec![Line::from(vec![
            Span::raw(format!(
                "Gen {} (cand {}/6) σ={:.3}  BestLoss={:.2}  GuardTrips={}  Rej={}",
                s.cma.generation,
                s.cma.candidate_idx + 1,
                s.cma.sigma(),
                if s.cma.best_loss.is_finite() {
                    s.cma.best_loss
                } else {
                    0.0
                },
                s.kstats.lat_guard_trips,
                s.safety_rejections
            )),
        ])]
    } else {
        vec![Line::styled(
            "Kernel NN inactive — run `sudo wattdog` to attach sched_ext INT16/Q10 MLP",
            Style::default().fg(Color::DarkGray),
        )]
    };
    let nn_meta = Paragraph::new(nn_lines)
        .block(
            Block::default()
                .title(" Online CMA-ES & Guardrail ")
                .borders(Borders::ALL),
        )
        .wrap(Wrap { trim: true });
    f.render_widget(nn_meta, nn_chunks[1]);

    let lat_line = Paragraph::new(vec![
        Line::from(format!(
            "Kernel Sched Latency:  p50={:.0}µs   p95={:.0}µs   p99={:.0}µs  (budget {:.0}µs)",
            s.kstats.p50_lat_us, s.kstats.p95_lat_us, s.kstats.p99_lat_us, s.cma.lat_budget_us
        )),
        Line::from(format!(
            "NN Inferences/tick: {}   Dispatches: {}   Wakeups: {}   Pack: {} / Spread: {}",
            s.kstats.nn_inferences, s.kstats.dispatches, s.kstats.wakeups, s.kstats.packed, s.kstats.spread
        )),
    ])
    .block(
        Block::default()
            .title(" Zero-Throttle Proof (In-Kernel Histogram) ")
            .borders(Borders::ALL),
    );
    f.render_widget(lat_line, nn_chunks[2]);

    // Bottom split: C-State Breakdown + Top Power/Wakeup Offenders
    let bottom = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(34), Constraint::Percentage(66)])
        .split(rows[1]);

    // C-state list + CMA-ES loss sparkline
    let left_b = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Percentage(58), Constraint::Percentage(42)])
        .split(bottom[0]);

    let mut c_lines = vec![Line::from(format!(
        "{:<8} {:5.1}%  {}",
        "C0(act)",
        s.hw.c0_active_pct,
        bar_str(s.hw.c0_active_pct, 14)
    ))];
    for cs in &s.hw.cstates {
        c_lines.push(Line::from(format!(
            "{:<8} {:5.1}%  {}",
            cs.name,
            cs.pct,
            bar_str(cs.pct, 14)
        )));
    }
    let cpanel = Paragraph::new(c_lines).block(
        Block::default()
            .title(" CPU C-State Residency ")
            .borders(Borders::ALL),
    );
    f.render_widget(cpanel, left_b[0]);

    let loss_spark = Sparkline::default()
        .block(
            Block::default()
                .title(" CMA-ES Loss Curve ")
                .borders(Borders::ALL),
        )
        .data(&s.loss_history)
        .style(Style::default().fg(Color::LightGreen));
    f.render_widget(loss_spark, left_b[1]);

    // Top wakeup / power processes table
    let (header_cells, table_rows): (Vec<&str>, Vec<Row>) = if s.nn_attached && !s.kpids.is_empty()
    {
        let r = s
            .kpids
            .iter()
            .map(|p| {
                Row::new(vec![
                    Cell::from(p.pid.to_string()),
                    Cell::from(p.comm.clone()),
                    Cell::from(format!("{:.0}/s", p.wakeups_per_sec)),
                    Cell::from(format!("{:.1}%", p.cpu_pct)),
                    Cell::from(format!("{:.0}%", p.pack_pct)),
                    Cell::from(format!("{:.0}µs", p.max_lat_us)),
                ])
            })
            .collect();
        (vec!["PID", "Command", "Wakeups", "CPU%", "Packed", "MaxLat"], r)
    } else {
        let r = s
            .hw
            .top_procs
            .iter()
            .map(|p| {
                Row::new(vec![
                    Cell::from(p.pid.to_string()),
                    Cell::from(p.comm.clone()),
                    Cell::from(format!("{:.0}/s", p.wakeups_per_sec)),
                    Cell::from(format!("{:.1}%", p.cpu_pct)),
                    Cell::from("—"),
                    Cell::from("—"),
                ])
            })
            .collect();
        (vec!["PID", "Command", "CtxSw/s", "CPU%", "Packed", "MaxLat"], r)
    };

    let widths = [
        Constraint::Length(7),
        Constraint::Min(14),
        Constraint::Length(10),
        Constraint::Length(8),
        Constraint::Length(8),
        Constraint::Length(9),
    ];
    let table = Table::new(table_rows, widths)
        .header(
            Row::new(header_cells)
                .style(Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD)),
        )
        .block(
            Block::default()
                .title(" Top Wakeup & Power Offenders ")
                .borders(Borders::ALL),
        );
    f.render_widget(table, bottom[1]);
}

fn draw_optimize(f: &mut Frame, area: Rect, s: &AppState) {
    let rows: Vec<Row> = s
        .tweaks
        .iter()
        .map(|tw| {
            let (badge, style) = if !tw.safe {
                ("HID-SAFE", Style::default().fg(Color::Cyan))
            } else if tw.is_optimal {
                ("GOOD", Style::default().fg(Color::Green))
            } else {
                ("TUNE", Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD))
            };
            Row::new(vec![
                Cell::from(badge).style(style),
                Cell::from(tw.label.clone()),
                Cell::from(tw.current.clone()),
                Cell::from(tw.target.clone()),
                Cell::from(tw.note.clone()),
            ])
        })
        .collect();

    let widths = [
        Constraint::Length(10),
        Constraint::Percentage(30),
        Constraint::Length(16),
        Constraint::Length(16),
        Constraint::Percentage(38),
    ];
    let opt_count = s.tweaks.iter().filter(|t| t.safe && !t.is_optimal).count();
    let table = Table::new(rows, widths)
        .header(
            Row::new(vec!["Status", "Hardware Knob", "Current", "Target", "Impact"])
                .style(Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD)),
        )
        .block(
            Block::default()
                .title(format!(
                    " Hardware Sysfs Power Audit ({opt_count} safe tweaks available · press 'a' to apply, 'r' to restore) "
                ))
                .borders(Borders::ALL),
        );
    f.render_widget(table, area);
}

fn draw_footer(f: &mut Frame, area: Rect, s: &AppState) {
    let lines = vec![
        Line::styled(&s.status_msg, Style::default().fg(Color::LightGreen)),
        Line::styled(
            " [Tab] View   [t] Train CMA-ES   [n] NN On/Off   [a] Apply Safe Tweaks   [r] Restore   [s] Save NN   [q] Quit & Detach",
            Style::default().fg(Color::DarkGray),
        ),
    ];
    f.render_widget(Paragraph::new(lines), area);
}

fn bar_str(pct: f64, width: usize) -> String {
    let filled = ((pct / 100.0) * width as f64).round().clamp(0.0, width as f64) as usize;
    format!("{}{}", "█".repeat(filled), "░".repeat(width - filled))
}
