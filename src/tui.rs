//! Live 4-tab systems instrument panel (ratatui) for Wattdog:
//!   1. Overview  — Real-time Watts, Energy/Thermals, NN DVFS/Pack/Slice, CMA-ES, C-States, Top PIDs
//!   2. Cores&NN  — Per-Core SMT/LLC Neural Heatmap + Live 10->16->3 Neural Brain X-Ray
//!   3. Latency   — 16-Bucket Log2 In-Kernel Scheduling Latency Histogram + p50/p95/p99 Traces
//!   4. Optimize  — Interactive Scrollable Hardware Sysfs Auditor with Single-Knob Apply & Rollback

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
    Bar, BarChart, BarGroup, Block, Borders, Cell, Clear, Gauge, Paragraph, Row, Sparkline, Table,
    TableState, Tabs, Wrap,
};
use ratatui::{Frame, Terminal};
use std::io;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use crate::config::{AppPolicySync, ThermalPolicy, WattdogConfig};
use crate::dvfs::DynamicDvfsController;
use crate::nn::{
    EvalMetrics, NnWeights, PowerProfile, RegimeCmaBank, FEATURE_NAMES, HIDDEN_NAMES, NN_IN,
};
use crate::optimize::{
    apply_safe_tweaks, apply_safe_tweaks_for_mode, apply_single_tweak, audit_hardware_for_mode,
    default_snapshot_path, restore_snapshot, HardwareTweak, OptimizeMode,
};
use crate::scheduler::{
    KernelPidStat, KernelStatsDelta, PidPolicy, WattdogScheduler, LAT_BUCKET_BOUNDS_US,
    LAT_BUCKET_LABELS,
};
use crate::telemetry::{CpuTopologyEntry, HardwareSnapshot, TelemetryReader};
use crate::{demote_pid_os, undemote_pid_os};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tab {
    Overview,
    CoresNn,
    Latency,
    Optimize,
}

impl Tab {
    fn index(self) -> usize {
        match self {
            Self::Overview => 0,
            Self::CoresNn => 1,
            Self::Latency => 2,
            Self::Optimize => 3,
        }
    }

    fn next(self) -> Self {
        match self {
            Self::Overview => Self::CoresNn,
            Self::CoresNn => Self::Latency,
            Self::Latency => Self::Optimize,
            Self::Optimize => Self::Overview,
        }
    }

    fn prev(self) -> Self {
        match self {
            Self::Overview => Self::Optimize,
            Self::CoresNn => Self::Overview,
            Self::Latency => Self::CoresNn,
            Self::Optimize => Self::Latency,
        }
    }
}

pub struct TuiOptions {
    pub train_enabled: bool,
    pub lat_budget_us: u64,
    pub profile: PowerProfile,
    pub thermal_policy: ThermalPolicy,
    pub max_temp_c: Option<f64>,
    pub guided_dvfs: bool,
    pub auto_hz: bool,
    pub weights_path: PathBuf,
    pub initial_bank: [NnWeights; 3],
    pub calibrated_knee_pct: Option<f64>,
    pub config: WattdogConfig,
}

struct AppState {
    tab: Tab,
    show_help: bool,
    profile: PowerProfile,
    thermal_policy: ThermalPolicy,
    max_temp_c: Option<f64>,
    heavy_app_active: Option<String>,
    lat_budget_us: u64,
    topology: Vec<CpuTopologyEntry>,
    calibrated_knee_mhz: Option<u32>,

    watt_history: Vec<u64>, // centiwatts for Sparkline
    watt_min: f64,
    watt_max: f64,
    watt_sum: f64,
    watt_samples: u64,
    session_joules: f64,

    // Live A/B tracker when toggling NN on/off with `n`
    ab_on_w_sum: f64,
    ab_on_n: u64,
    ab_off_w_sum: f64,
    ab_off_n: u64,

    loss_history: Vec<u64>,
    p50_history: Vec<u64>,
    p99_history: Vec<u64>,
    cum_lat_hist: [u64; 16],
    total_inferences: u64,
    total_dispatches: u64,
    total_guard_trips: u64,
    total_preempt_kicks: u64,

    hw: HardwareSnapshot,
    kstats: KernelStatsDelta,
    kpids: Vec<KernelPidStat>,
    tweaks: Vec<HardwareTweak>,
    opt_table_state: TableState,

    train_enabled: bool,
    nn_attached: bool,
    nn_enabled: bool,
    active_weights: NnWeights,
    bank: RegimeCmaBank,
    last_demoted_pid: Option<u32>,
    status_msg: String,
    weights_path: PathBuf,

    last_eval: Instant,
    eval_watts_sum: f64,
    eval_watts_cnt: u32,
    eval_p99_max: f64,
    eval_guard_trips: u64,
    eval_c3_sum: f64,
    eval_c0_sum: f64,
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
        "In-kernel sched_ext Q10 MLP (10->16->3) attached · Antithetic CMA-ES online".into()
    } else if let Some(err) = attach_err {
        format!("Diagnostic mode (kernel NN not attached: {err})")
    } else {
        "Diagnostic mode (run with sudo to attach in-kernel sched_ext NN)".into()
    };

    let hw = if nn_attached {
        tel.sample_fast()
    } else {
        tel.sample()
    };
    let topology = tel.topology().to_vec();
    let tweaks = audit_hardware_for_mode(OptimizeMode::Endurance);
    let mut opt_table_state = TableState::default();
    if !tweaks.is_empty() {
        opt_table_state.select(Some(0));
    }

    let mut dvfs =
        DynamicDvfsController::with_options(nn_attached, true, opts.guided_dvfs, opts.auto_hz);
    dvfs.set_calibrated_knee_pct(opts.calibrated_knee_pct);
    let calibrated_knee_mhz = dvfs.status.calibrated_knee_mhz;
    let mut app_sync = AppPolicySync::new(&opts.config);
    let initial_heavy = app_sync.sync(sched.as_mut());
    if nn_attached {
        dvfs.update(
            opts.profile,
            opts.thermal_policy,
            opts.max_temp_c,
            hw.hwmon.cpu_temp_c,
            hw.on_battery,
            hw.battery.as_ref().map(|b| b.capacity_pct),
            256.0,
            hw.c0_active_pct,
            0,
        );
    }

    let (_, _, eff_budget, _, _) = opts.profile.bounds(opts.lat_budget_us);
    let active_weights = opts.initial_bank[0].clone();
    let bank = RegimeCmaBank::new(opts.initial_bank, eff_budget as f64, 0x5744_4F47);

    let mut state = AppState {
        tab: Tab::Overview,
        show_help: false,
        profile: opts.profile,
        thermal_policy: opts.thermal_policy,
        max_temp_c: opts.max_temp_c,
        heavy_app_active: initial_heavy,
        lat_budget_us: opts.lat_budget_us,
        topology,
        calibrated_knee_mhz,
        watt_history: Vec::with_capacity(120),
        watt_min: f64::INFINITY,
        watt_max: 0.0,
        watt_sum: 0.0,
        watt_samples: 0,
        session_joules: 0.0,
        ab_on_w_sum: 0.0,
        ab_on_n: 0,
        ab_off_w_sum: 0.0,
        ab_off_n: 0,
        loss_history: Vec::with_capacity(120),
        p50_history: Vec::with_capacity(120),
        p99_history: Vec::with_capacity(120),
        cum_lat_hist: [0; 16],
        total_inferences: 0,
        total_dispatches: 0,
        total_guard_trips: 0,
        total_preempt_kicks: 0,
        hw,
        kstats: KernelStatsDelta::default(),
        kpids: Vec::new(),
        tweaks,
        opt_table_state,
        train_enabled: opts.train_enabled && nn_attached,
        nn_attached,
        nn_enabled,
        active_weights,
        bank,
        last_demoted_pid: None,
        status_msg,
        weights_path: opts.weights_path,
        last_eval: Instant::now(),
        eval_watts_sum: 0.0,
        eval_watts_cnt: 0,
        eval_p99_max: 0.0,
        eval_guard_trips: 0,
        eval_c3_sum: 0.0,
        eval_c0_sum: 0.0,
        safety_rejections: 0,
    };

    let tick_rate = Duration::from_millis(500);
    let mut last_tick = Instant::now();
    let mut last_app_sync = Instant::now();

    let res = (|| -> Result<()> {
        loop {
            terminal.draw(|f| draw_ui(f, &mut state))?;

            let timeout = tick_rate.saturating_sub(last_tick.elapsed());
            if event::poll(timeout)? {
                if let Event::Key(key) = event::read()? {
                    if key.code == KeyCode::Char('q')
                        || (key.code == KeyCode::Char('c')
                            && key.modifiers.contains(KeyModifiers::CONTROL))
                    {
                        break;
                    }
                    if state.show_help && matches!(key.code, KeyCode::Esc | KeyCode::Char('?')) {
                        state.show_help = false;
                        continue;
                    }
                    match key.code {
                        KeyCode::Char('?') => state.show_help = !state.show_help,
                        KeyCode::Tab => {
                            state.tab = state.tab.next();
                            if state.tab == Tab::Optimize {
                                refresh_tweaks(&mut state);
                            }
                        }
                        KeyCode::BackTab => {
                            state.tab = state.tab.prev();
                            if state.tab == Tab::Optimize {
                                refresh_tweaks(&mut state);
                            }
                        }
                        KeyCode::Char('1') => state.tab = Tab::Overview,
                        KeyCode::Char('2') => state.tab = Tab::CoresNn,
                        KeyCode::Char('3') => state.tab = Tab::Latency,
                        KeyCode::Char('4') => {
                            state.tab = Tab::Optimize;
                            refresh_tweaks(&mut state);
                        }
                        KeyCode::Up | KeyCode::Char('k') if state.tab == Tab::Optimize => {
                            if !state.tweaks.is_empty() {
                                let i = state.opt_table_state.selected().unwrap_or(0);
                                let next = if i == 0 {
                                    state.tweaks.len() - 1
                                } else {
                                    i - 1
                                };
                                state.opt_table_state.select(Some(next));
                            }
                        }
                        KeyCode::Down | KeyCode::Char('j') if state.tab == Tab::Optimize => {
                            if !state.tweaks.is_empty() {
                                let i = state.opt_table_state.selected().unwrap_or(0);
                                let next = (i + 1) % state.tweaks.len();
                                state.opt_table_state.select(Some(next));
                            }
                        }
                        KeyCode::Enter | KeyCode::Char(' ') if state.tab == Tab::Optimize => {
                            if let Some(idx) = state.opt_table_state.selected() {
                                if let Some(tw) = state.tweaks.get(idx).cloned() {
                                    let snap = default_snapshot_path();
                                    match apply_single_tweak(&tw, &snap) {
                                        Ok(()) => {
                                            refresh_tweaks(&mut state);
                                            state.status_msg = format!(
                                                "Applied `{}` -> {} (snapshot saved)",
                                                tw.label, tw.target
                                            );
                                        }
                                        Err(e) => {
                                            state.status_msg = format!("Cannot apply: {e}");
                                        }
                                    }
                                }
                            }
                        }
                        KeyCode::Char('f') => {
                            state.thermal_policy = state.thermal_policy.next();
                            push_live_ctrl(&mut state, sched.as_mut(), &mut dvfs);
                            state.status_msg = format!(
                                "Thermal/Fan policy -> {} ({})",
                                state.thermal_policy.label(),
                                match state.thermal_policy {
                                    ThermalPolicy::Silent => "quiet fan, cool-lap ~62°C cap",
                                    ThermalPolicy::Balanced => "balanced, trim only above 78°C",
                                    ThermalPolicy::Performance => "full fan cooling & max clocks",
                                }
                            );
                        }
                        KeyCode::Char('p') => {
                            state.profile = state.profile.next();
                            push_live_ctrl(&mut state, sched.as_mut(), &mut dvfs);
                            let (pmin, pmax, lg, smin, smax) =
                                state.profile.bounds(state.lat_budget_us);
                            let cap = state
                                .profile
                                .active_cpu_cap(state.topology.len(), state.hw.on_battery);
                            state.bank.set_lat_budget_us(lg as f64);
                            state.status_msg = format!(
                                "Profile -> {} (perf {}..{} | cap {} | slice {:.1}..{:.1}ms | guard {}µs)",
                                state.profile.label(),
                                pmin,
                                pmax,
                                if cap == 0 {
                                    "all".into()
                                } else {
                                    format!("{cap}CPUs")
                                },
                                smin as f64 / 1000.0,
                                smax as f64 / 1000.0,
                                lg
                            );
                        }
                        KeyCode::Char('[') => {
                            state.lat_budget_us = state.lat_budget_us.saturating_sub(250).max(500);
                            push_live_ctrl(&mut state, sched.as_mut(), &mut dvfs);
                            let (_, _, lg, _, _) = state.profile.bounds(state.lat_budget_us);
                            state.bank.set_lat_budget_us(lg as f64);
                            state.status_msg =
                                format!("Tightened latency guardrail budget -> {lg} µs");
                        }
                        KeyCode::Char(']') => {
                            state.lat_budget_us = (state.lat_budget_us + 250).min(15_000);
                            push_live_ctrl(&mut state, sched.as_mut(), &mut dvfs);
                            let (_, _, lg, _, _) = state.profile.bounds(state.lat_budget_us);
                            state.bank.set_lat_budget_us(lg as f64);
                            state.status_msg =
                                format!("Relaxed latency guardrail budget -> {lg} µs");
                        }
                        KeyCode::Char('d') => {
                            let target = if state.nn_attached {
                                state.kpids.first().map(|p| (p.pid, p.comm.clone()))
                            } else {
                                state.hw.top_procs.first().map(|p| (p.pid, p.comm.clone()))
                            };
                            if let Some((pid, comm)) = target {
                                let _ = demote_pid_os(pid);
                                if let Some(s) = sched.as_mut() {
                                    let _ = s.set_pid_policy(pid, PidPolicy::Quarantine);
                                }
                                state.last_demoted_pid = Some(pid);
                                state.status_msg = format!(
                                    "Quarantined & demoted PID {pid} ({comm}) -> Core 0 + nice +19 (press 'u' to undo)"
                                );
                            }
                        }
                        KeyCode::Char('u') => {
                            if let Some(pid) = state.last_demoted_pid.take() {
                                let _ = undemote_pid_os(pid);
                                if let Some(s) = sched.as_mut() {
                                    let _ = s.set_pid_policy(pid, PidPolicy::Normal);
                                }
                                state.status_msg = format!(
                                    "Restored PID {pid} -> normal priority & kernel scheduling"
                                );
                            }
                        }
                        KeyCode::Char('t') => {
                            if state.nn_attached {
                                state.train_enabled = !state.train_enabled;
                                if !state.train_enabled {
                                    state.active_weights = state.bank.active().best_weights.clone();
                                    if let Some(s) = sched.as_mut() {
                                        let _ = s.hot_swap_weights(
                                            &state.active_weights,
                                            state.bank.active().generation,
                                        );
                                    }
                                    state.status_msg =
                                        "Online CMA-ES paused — locked to best NN weights".into();
                                } else {
                                    state.status_msg =
                                        "Online Antithetic CMA-ES training resumed".into();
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
                                        "In-kernel NN ENABLED (live A/B comparison active)".into()
                                    } else {
                                        "In-kernel NN BYPASSED (collecting stock A/B baseline)"
                                            .into()
                                    };
                                }
                            }
                        }
                        KeyCode::Char('R') => {
                            let prior = NnWeights::energy_aware_prior();
                            let (_, _, lg, _, _) = state.profile.bounds(state.lat_budget_us);
                            state.bank =
                                RegimeCmaBank::from_single(prior.clone(), lg as f64, 0x5744_4F47);
                            state.active_weights = prior;
                            state.loss_history.clear();
                            if let Some(s) = sched.as_mut() {
                                let _ = s.hot_swap_weights(&state.active_weights, 0);
                            }
                            state.status_msg =
                                "Reset all 3 regime NN banks to built-in energy-aware prior".into();
                        }
                        KeyCode::Char('e') => {
                            let snap = default_snapshot_path();
                            match apply_safe_tweaks_for_mode(&snap, OptimizeMode::Endurance) {
                                Ok((n, notes)) => {
                                    state.profile = PowerProfile::Endurance;
                                    push_live_ctrl(&mut state, sched.as_mut(), &mut dvfs);
                                    refresh_tweaks(&mut state);
                                    state.status_msg = if notes.is_empty() {
                                        format!("ENDURANCE active: applied {n} max-hours tweaks (turbo OFF, EPP=power, ABM=3, Wi-Fi PS)")
                                    } else {
                                        format!(
                                            "ENDURANCE applied {n} tweaks ({} skipped/denied)",
                                            notes.len()
                                        )
                                    };
                                }
                                Err(e) => {
                                    state.status_msg = format!("Endurance failed: {e}");
                                }
                            }
                        }
                        KeyCode::Char('a') => {
                            let snap = default_snapshot_path();
                            match apply_safe_tweaks(&snap) {
                                Ok((n, notes)) => {
                                    refresh_tweaks(&mut state);
                                    state.status_msg = if notes.is_empty() {
                                        format!("Applied {n} safe hardware power optimizations (snapshot saved)")
                                    } else {
                                        format!(
                                            "Applied {n} tweaks ({} skipped/denied)",
                                            notes.len()
                                        )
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
                                    refresh_tweaks(&mut state);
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
                            match state.bank.save_to(&state.weights_path) {
                                Ok(_) => {
                                    state.status_msg = format!(
                                        "Saved 3-regime NN weights (total gen {}) to {}",
                                        state.bank.total_generations(),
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
                let dt_secs = last_tick.elapsed().as_secs_f64();
                last_tick = Instant::now();

                // Skip /proc scan overhead when sched_ext is providing zero-cost in-kernel PID stats
                state.hw = if state.nn_attached {
                    tel.sample_fast()
                } else {
                    tel.sample()
                };

                if let Some(w) = state.hw.primary_watts {
                    state.watt_history.push((w * 100.0).round().max(0.0) as u64);
                    if state.watt_history.len() > 120 {
                        state.watt_history.remove(0);
                    }
                    state.watt_min = state.watt_min.min(w);
                    state.watt_max = state.watt_max.max(w);
                    state.watt_sum += w;
                    state.watt_samples += 1;
                    state.session_joules += w * dt_secs;

                    if state.nn_attached {
                        if state.nn_enabled {
                            state.ab_on_w_sum += w;
                            state.ab_on_n += 1;
                        } else {
                            state.ab_off_w_sum += w;
                            state.ab_off_n += 1;
                        }
                    }
                }

                // Periodically sync config.json exempt/quarantine app rules & heavy game/build boost (~2s)
                if last_app_sync.elapsed() >= Duration::from_secs(2) {
                    last_app_sync = Instant::now();
                    state.heavy_app_active = app_sync.sync(sched.as_mut());
                }

                // Keep kernel AC/Battery + thermal power_pressure + core-cap + dynamic DVFS synchronized live
                push_live_ctrl(&mut state, sched.as_mut(), &mut dvfs);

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

                        state.total_inferences += state.kstats.nn_inferences;
                        state.total_dispatches += state.kstats.dispatches;
                        state.total_guard_trips += state.kstats.lat_guard_trips;
                        state.total_preempt_kicks += state.kstats.preempt_kicks;
                        for i in 0..16 {
                            state.cum_lat_hist[i] += state.kstats.lat_hist[i];
                        }
                        state.p50_history.push(state.kstats.p50_lat_us.round() as u64);
                        if state.p50_history.len() > 100 {
                            state.p50_history.remove(0);
                        }
                        state.p99_history.push(state.kstats.p99_lat_us.round() as u64);
                        if state.p99_history.len() > 100 {
                            state.p99_history.remove(0);
                        }

                        // Regime-aware hot-swap between Idle/Light, Mixed/UI, and Compute banks
                        if let Some(regime_w) = state.bank.observe_regime(state.hw.c0_active_pct) {
                            state.active_weights = regime_w;
                            let _ = s.hot_swap_weights(
                                &state.active_weights,
                                state.bank.active().generation,
                            );
                        }

                        if state.train_enabled && state.nn_enabled {
                            if let Some(w) = state.hw.primary_watts {
                                state.eval_watts_sum += w;
                                state.eval_watts_cnt += 1;
                            }
                            state.eval_p99_max = state.eval_p99_max.max(state.kstats.p99_lat_us);
                            state.eval_guard_trips += state.kstats.lat_guard_trips;
                            state.eval_c3_sum += state.hw.deepest_cstate_pct;
                            state.eval_c0_sum += state.hw.c0_active_pct;

                            if state.last_eval.elapsed() >= Duration::from_millis(1500)
                                && state.eval_watts_cnt > 0
                            {
                                let avg_w = state.eval_watts_sum / state.eval_watts_cnt as f64;
                                let avg_c3 = state.eval_c3_sum / state.eval_watts_cnt as f64;
                                let avg_c0 = state.eval_c0_sum / state.eval_watts_cnt as f64;
                                let regime_label = state.bank.active_regime.label();
                                let active = state.bank.active_mut();
                                let (next_w, gen_done, rejected) =
                                    active.report_and_next(EvalMetrics {
                                        avg_watts: avg_w,
                                        p99_lat_us: state.eval_p99_max,
                                        guard_trips: state.eval_guard_trips,
                                        c3_pct: avg_c3,
                                        active_util_frac: avg_c0 / 100.0,
                                        edp_score: None,
                                    });
                                let cur_gen = active.generation;
                                let cur_best = active.best_loss;
                                let cur_sigma = active.sigma();
                                let cur_resid = active.last_residual_w;
                                let cur_last_loss = active.last_loss;
                                let best_w = active.best_weights.clone();

                                if rejected {
                                    state.safety_rejections += 1;
                                    state.active_weights = best_w;
                                    let _ = s.hot_swap_weights(&state.active_weights, cur_gen);
                                    state.status_msg = format!(
                                        "[{regime_label}] Guardrail rejected candidate (p99={:.0}µs) — reverted to best",
                                        state.eval_p99_max
                                    );
                                } else {
                                    state.active_weights = next_w;
                                    let _ = s.hot_swap_weights(&state.active_weights, cur_gen);
                                    if gen_done {
                                        state.status_msg = format!(
                                            "[{regime_label}] CMA-ES gen {cur_gen} | best {cur_best:.2} | σ={cur_sigma:.3} | resid {cur_resid:+.2}W"
                                        );
                                    }
                                }

                                state.loss_history.push(
                                    (cur_last_loss * 100.0).clamp(0.0, 50_000.0) as u64,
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
                                state.eval_c0_sum = 0.0;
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

    drop(dvfs);
    drop(sched);
    res
}

fn push_live_ctrl(
    state: &mut AppState,
    sched: Option<&mut WattdogScheduler<'_>>,
    dvfs: &mut DynamicDvfsController,
) {
    if let Some(s) = sched {
        // Temporarily lift Endurance/Eco caps if a heavy game/build app is detected (unless locked Performance)
        let eff_profile = if state.heavy_app_active.is_some()
            && matches!(state.profile, PowerProfile::Auto | PowerProfile::Eco)
        {
            if state.hw.on_battery {
                PowerProfile::Balanced
            } else {
                PowerProfile::Performance
            }
        } else {
            state.profile
        };

        let (pmin, pmax, lg, smin, smax) = eff_profile.bounds(state.lat_budget_us);
        let pp = eff_profile.power_pressure(state.hw.on_battery, state.hw.hwmon.cpu_temp_c);
        let cap = eff_profile.active_cpu_cap(state.topology.len(), state.hw.on_battery);
        let _ = s.update_ctrl_live(pmin, pmax, lg, smin, smax, pp, cap);
        dvfs.update(
            eff_profile,
            state.thermal_policy,
            state.max_temp_c,
            state.hw.hwmon.cpu_temp_c,
            state.hw.on_battery,
            state.hw.battery.as_ref().map(|b| b.capacity_pct),
            state.kstats.avg_perf,
            state.hw.c0_active_pct,
            state.kstats.lat_guard_trips,
        );
    }
}

fn refresh_tweaks(state: &mut AppState) {
    state.tweaks = audit_hardware_for_mode(OptimizeMode::Endurance);
    if state.tweaks.is_empty() {
        state.opt_table_state.select(None);
    } else if let Some(sel) = state.opt_table_state.selected() {
        if sel >= state.tweaks.len() {
            state.opt_table_state.select(Some(state.tweaks.len() - 1));
        }
    } else {
        state.opt_table_state.select(Some(0));
    }
}

fn draw_ui(f: &mut Frame, s: &mut AppState) {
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
        Tab::Overview => draw_overview(f, chunks[1], s),
        Tab::CoresNn => draw_cores_nn(f, chunks[1], s),
        Tab::Latency => draw_latency(f, chunks[1], s),
        Tab::Optimize => draw_optimize(f, chunks[1], s),
    }

    draw_footer(f, chunks[2], s);

    if s.show_help {
        draw_help_overlay(f, f.area());
    }
}

fn draw_header(f: &mut Frame, area: Rect, s: &AppState) {
    let row = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Min(38), Constraint::Length(44)])
        .split(area);

    let mode_badge = if !s.nn_attached {
        Span::styled(
            " DIAGNOSTIC ",
            Style::default().bg(Color::DarkGray).fg(Color::White),
        )
    } else if !s.nn_enabled {
        Span::styled(
            " NN BYPASSED ",
            Style::default().bg(Color::Yellow).fg(Color::Black),
        )
    } else if s.train_enabled {
        Span::styled(
            " NN · LEARN ",
            Style::default()
                .bg(Color::Green)
                .fg(Color::Black)
                .add_modifier(Modifier::BOLD),
        )
    } else {
        Span::styled(
            " NN · LOCKED ",
            Style::default()
                .bg(Color::Cyan)
                .fg(Color::Black)
                .add_modifier(Modifier::BOLD),
        )
    };

    let prof_color = match s.profile {
        PowerProfile::Endurance => Color::Green,
        PowerProfile::Eco => Color::LightGreen,
        PowerProfile::Balanced | PowerProfile::Auto => Color::Cyan,
        PowerProfile::Performance => Color::LightMagenta,
    };
    let prof_badge = Span::styled(
        format!(" {} ", s.profile.label()),
        Style::default()
            .bg(prof_color)
            .fg(Color::Black)
            .add_modifier(Modifier::BOLD),
    );

    let watt_str = if let Some(sys_w) = s.hw.system_watts {
        if let Some(cpu_w) = s.hw.primary_watts {
            format!("SYS {sys_w:.1}W (CPU {cpu_w:.1}W)")
        } else {
            format!("SYS {sys_w:.2}W")
        }
    } else {
        s.hw.primary_watts
            .map(|w| format!("{w:.2}W ({})", s.hw.primary_source))
            .unwrap_or_else(|| "n/a".into())
    };
    let temp_str = s
        .hw
        .hwmon
        .cpu_temp_c
        .map(|t| format!("{t:.0}°C"))
        .unwrap_or_else(|| "—".into());
    let bat_str = s
        .hw
        .battery
        .as_ref()
        .map(|b| {
            let eta = s
                .hw
                .projected_hours
                .map(|h| format!(" ~{h:.1}h"))
                .unwrap_or_default();
            format!("BAT {}%{eta}", b.capacity_pct)
        })
        .unwrap_or_else(|| "AC".into());

    let therm_color = match s.thermal_policy {
        ThermalPolicy::Silent => Color::LightCyan,
        ThermalPolicy::Balanced => Color::DarkGray,
        ThermalPolicy::Performance => Color::LightRed,
    };
    let therm_badge = Span::styled(
        format!(" {} ", s.thermal_policy.label()),
        Style::default().bg(therm_color).fg(Color::Black),
    );

    let header = Paragraph::new(Line::from(vec![
        Span::styled(
            " WATTDOG ",
            Style::default()
                .fg(Color::LightGreen)
                .add_modifier(Modifier::BOLD),
        ),
        mode_badge,
        Span::raw(" "),
        prof_badge,
        Span::raw(" "),
        therm_badge,
        Span::raw(" │ "),
        Span::styled(
            watt_str,
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw(" │ "),
        Span::styled(temp_str, Style::default().fg(Color::LightRed)),
        Span::raw(" │ "),
        Span::styled(
            format!("DeepC {:.0}%", s.hw.deepest_cstate_pct),
            Style::default().fg(Color::Cyan),
        ),
        Span::raw(" │ "),
        Span::raw(bat_str),
    ]))
    .block(Block::default().borders(Borders::ALL));
    f.render_widget(header, row[0]);

    let titles = vec!["1:Overview", "2:Cores&NN", "3:Latency", "4:Optimize"];
    let tabs = Tabs::new(titles)
        .block(Block::default().borders(Borders::ALL))
        .select(s.tab.index())
        .divider("│")
        .highlight_style(
            Style::default()
                .fg(Color::LightGreen)
                .add_modifier(Modifier::BOLD),
        );
    f.render_widget(tabs, row[1]);
}

fn draw_overview(f: &mut Frame, area: Rect, s: &AppState) {
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(13), Constraint::Min(9)])
        .split(area);

    let top = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
        .split(rows[0]);

    // Left top: Power & Thermals summary + Live Power Trace
    let power_chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(6), Constraint::Min(5)])
        .split(top[0]);

    let pkg = s
        .hw
        .rapl
        .package_w
        .map(|w| format!("{w:.2}W"))
        .unwrap_or_else(|| "—".into());
    let core = s
        .hw
        .rapl
        .core_w
        .map(|w| format!("{w:.2}W"))
        .unwrap_or_else(|| "—".into());
    let soc = s
        .hw
        .hwmon
        .soc_power_w
        .map(|w| format!("{w:.2}W"))
        .unwrap_or_else(|| "—".into());
    let bat_w = s
        .hw
        .battery
        .as_ref()
        .and_then(|b| b.power_w)
        .map(|w| format!("{w:.2}W"))
        .unwrap_or_else(|| "—".into());

    let cpu_t = s
        .hw
        .hwmon
        .cpu_temp_c
        .map(|t| format!("{t:.1}°C"))
        .unwrap_or_else(|| "—".into());
    let gpu_t = s
        .hw
        .hwmon
        .gpu_temp_c
        .map(|t| format!("{t:.1}°C"))
        .unwrap_or_else(|| "—".into());
    let fan_s = s
        .hw
        .hwmon
        .fan_rpm
        .map(|r| format!("{r}rpm"))
        .unwrap_or_else(|| "—".into());

    let session_wh = s.session_joules / 3600.0;
    let ab_line = if s.ab_on_n > 0 && s.ab_off_n > 0 {
        let on_w = s.ab_on_w_sum / s.ab_on_n as f64;
        let off_w = s.ab_off_w_sum / s.ab_off_n as f64;
        let delta_pct = if off_w > 0.05 {
            ((on_w - off_w) / off_w) * 100.0
        } else {
            0.0
        };
        Line::from(vec![
            Span::styled("Live A/B: ", Style::default().fg(Color::Cyan)),
            Span::raw(format!("NN ON {on_w:.2}W vs OFF {off_w:.2}W (")),
            Span::styled(
                format!("{delta_pct:+.1}%"),
                Style::default()
                    .fg(if delta_pct <= 0.0 {
                        Color::LightGreen
                    } else {
                        Color::LightRed
                    })
                    .add_modifier(Modifier::BOLD),
            ),
            Span::raw(")"),
        ])
    } else {
        Line::from(format!(
            "Session: {:.3} Wh ({:.0} J)  |  Platform: {}  |  Driver: {}",
            session_wh,
            s.session_joules,
            s.hw.platform_profile.as_deref().unwrap_or("n/a"),
            s.hw.scaling_driver
        ))
    };

    let boost_s = s
        .hw
        .boost_enabled
        .map(|b| if b { "ON" } else { "OFF" })
        .unwrap_or("—");
    let abm_s = s
        .hw
        .abm_level
        .map(|l| format!("L{l}"))
        .unwrap_or_else(|| "—".into());
    let bl_s = s
        .hw
        .backlight_pct
        .map(|b| format!("{b:.0}%"))
        .unwrap_or_else(|| "—".into());
    let power_line = if let Some(sys_w) = s.hw.system_watts {
        let plat_s = s
            .hw
            .platform_watts
            .map(|p| format!("{p:.2}W"))
            .unwrap_or_else(|| "—".into());
        format!("SYS(BAT0): {sys_w:.2}W  CPU(RAPL): {pkg}  Disp/Plat: {plat_s}  BL: {bl_s}")
    } else {
        format!("RAPL Pkg: {pkg}  Core: {core}  SoC: {soc}  Bat: {bat_w}  BL: {bl_s}")
    };
    let pinfo = Paragraph::new(vec![
        Line::from(power_line),
        Line::from(format!(
            "Clocks: {:.0} MHz  Gov: {}  EPP: {}  Boost: {boost_s}  C0: {:.1}%",
            s.hw.avg_freq_mhz, s.hw.governor, s.hw.epp, s.hw.c0_active_pct
        )),
        Line::from(format!(
            "Thermals: CPU {cpu_t}  GPU {gpu_t}  Fan {fan_s}  ABM: {abm_s}  Idle: {}",
            s.hw.cpuidle_governor
        )),
        ab_line,
    ])
    .block(
        Block::default()
            .title(" Hardware Power, Clocks & Thermals ")
            .borders(Borders::ALL),
    );
    f.render_widget(pinfo, power_chunks[0]);

    let avg_w = if s.watt_samples > 0 {
        s.watt_sum / s.watt_samples as f64
    } else {
        0.0
    };
    let min_w = if s.watt_min.is_finite() {
        s.watt_min
    } else {
        0.0
    };
    let spark_color = match s.hw.primary_watts {
        Some(w) if w < 10.0 => Color::LightGreen,
        Some(w) if w < 22.0 => Color::Yellow,
        Some(_) => Color::LightRed,
        None => Color::DarkGray,
    };
    let spark = Sparkline::default()
        .block(
            Block::default()
                .title(format!(
                    " Live Power Trace (min {min_w:.1}W · avg {avg_w:.1}W · max {:.1}W) ",
                    s.watt_max
                ))
                .borders(Borders::ALL),
        )
        .data(&s.watt_history)
        .style(Style::default().fg(spark_color));
    f.render_widget(spark, power_chunks[1]);

    // Right top: NN Telemetry, CMA-ES, Zero-Throttle Proof
    let nn_chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Length(3),
            Constraint::Length(3),
            Constraint::Min(3),
        ])
        .split(top[1]);

    let perf_ratio = (s.kstats.avg_perf / 1024.0).clamp(0.0, 1.0);
    let perf_gauge = Gauge::default()
        .block(
            Block::default()
                .title(" In-Kernel NN: cpuperf & Dynamic Timeslice ")
                .borders(Borders::ALL),
        )
        .gauge_style(Style::default().fg(Color::Cyan))
        .ratio(perf_ratio)
        .label(format!(
            "cpuperf {:.0}/1024 ({:.0}%)  ·  slice {:.2} ms",
            s.kstats.avg_perf,
            perf_ratio * 100.0,
            s.kstats.avg_slice_ms
        ));
    f.render_widget(perf_gauge, nn_chunks[0]);

    let pack_ratio = (s.kstats.pack_ratio_pct / 100.0).clamp(0.0, 1.0);
    let pack_gauge = Gauge::default()
        .block(
            Block::default()
                .title(" In-Kernel NN: Core Packing vs Spread ")
                .borders(Borders::ALL),
        )
        .gauge_style(Style::default().fg(Color::LightGreen))
        .ratio(pack_ratio)
        .label(format!(
            "PACK {:.0}% │ SPREAD {:.0}% (park {} · quar {})",
            s.kstats.pack_ratio_pct,
            (100.0 - s.kstats.pack_ratio_pct).clamp(0.0, 100.0),
            s.kstats.parked_saves,
            s.kstats.quarantined
        ));
    f.render_widget(pack_gauge, nn_chunks[1]);

    let active_cma = s.bank.active();
    let nn_lines = if s.nn_attached {
        vec![Line::from(format!(
            "[{}] Gen {} ({}/{}) σ={:.3} Best={:.2} Resid={:+.2}W Rej={}",
            s.bank.active_regime.label(),
            active_cma.generation,
            active_cma.candidate_idx + 1,
            active_cma.lambda(),
            active_cma.sigma(),
            if active_cma.best_loss.is_finite() {
                active_cma.best_loss
            } else {
                0.0
            },
            active_cma.last_residual_w,
            s.safety_rejections,
        ))]
    } else {
        vec![Line::styled(
            "Kernel NN inactive — run `sudo wattdog` to attach sched_ext 10->16->3 Q10 MLP",
            Style::default().fg(Color::DarkGray),
        )]
    };
    let nn_meta = Paragraph::new(nn_lines)
        .block(
            Block::default()
                .title(" Multi-Regime Antithetic CMA-ES (Workload-Normalized) ")
                .borders(Borders::ALL),
        )
        .wrap(Wrap { trim: true });
    f.render_widget(nn_meta, nn_chunks[2]);

    let p99_color = if s.kstats.p99_lat_us > active_cma.lat_budget_us {
        Color::LightRed
    } else if s.kstats.p99_lat_us > active_cma.lat_budget_us * 0.7 {
        Color::Yellow
    } else {
        Color::LightGreen
    };
    let lat_line = Paragraph::new(vec![
        Line::from(vec![
            Span::raw(format!(
                "p50={:.0}µs  p95={:.0}µs  ",
                s.kstats.p50_lat_us, s.kstats.p95_lat_us
            )),
            Span::styled(
                format!("p99={:.0}µs", s.kstats.p99_lat_us),
                Style::default().fg(p99_color).add_modifier(Modifier::BOLD),
            ),
            Span::raw(format!(
                " (budget {:.0}µs)  Guard={}",
                active_cma.lat_budget_us, s.total_guard_trips
            )),
        ]),
        Line::from(format!(
            "NN/s: {}  Disp/s: {}  Wake/s: {}",
            s.kstats.nn_inferences * 2,
            s.kstats.dispatches * 2,
            s.kstats.wakeups * 2
        )),
    ])
    .block(
        Block::default()
            .title(" Zero-Throttle Proof (In-Kernel Histogram) ")
            .borders(Borders::ALL),
    );
    f.render_widget(lat_line, nn_chunks[3]);

    // Bottom split: C-State Breakdown + Loss Curve | Top Wakeup Offenders
    let bottom = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(36), Constraint::Percentage(64)])
        .split(rows[1]);

    let left_b = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Percentage(60), Constraint::Percentage(40)])
        .split(bottom[0]);

    let mut c_lines = vec![Line::from(vec![
        Span::styled(
            format!("{:<8} {:5.1}%  ", "C0(act)", s.hw.c0_active_pct),
            Style::default().fg(Color::Yellow),
        ),
        Span::styled(
            bar_str(s.hw.c0_active_pct, 16),
            Style::default().fg(if s.hw.c0_active_pct > 50.0 {
                Color::LightRed
            } else {
                Color::Yellow
            }),
        ),
    ])];
    for (idx, cs) in s.hw.cstates.iter().enumerate() {
        let color = if cs.name.eq_ignore_ascii_case("POLL") {
            Color::DarkGray
        } else if idx + 1 == s.hw.cstates.len() {
            Color::LightGreen
        } else {
            Color::Cyan
        };
        c_lines.push(Line::from(vec![
            Span::raw(format!("{:<8} {:5.1}%  ", cs.name, cs.pct)),
            Span::styled(bar_str(cs.pct, 16), Style::default().fg(color)),
        ]));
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
                .title(format!(
                    " CMA-ES Loss Curve (P_hat slope {:.1}W/cpu) ",
                    s.bank.active().power_model.slope_w
                ))
                .borders(Borders::ALL),
        )
        .data(&s.loss_history)
        .style(Style::default().fg(Color::LightGreen));
    f.render_widget(loss_spark, left_b[1]);

    // Top wakeup / power processes table with per-app estimated mW blame & quarantine %
    let cpu_w = s.hw.primary_watts.unwrap_or(4.0);
    let (header_cells, table_rows): (Vec<&str>, Vec<Row>) =
        if s.nn_attached && !s.kpids.is_empty() {
            let tot_cpu: f64 = s.kpids.iter().map(|p| p.cpu_pct).sum::<f64>().max(1.0);
            let r = s
                .kpids
                .iter()
                .map(|p| {
                    let est_mw = ((cpu_w * 1000.0) * (p.cpu_pct / tot_cpu)
                        + p.wakeups_per_sec * 1.2)
                        .min(cpu_w * 1000.0);
                    Row::new(vec![
                        Cell::from(p.pid.to_string()),
                        Cell::from(p.comm.clone()),
                        Cell::from(format!("{est_mw:.0}mW")),
                        Cell::from(format!("{:.0}/s", p.wakeups_per_sec)),
                        Cell::from(format!("{:.1}%", p.cpu_pct)),
                        Cell::from(format!("{:.0}%/{:.0}%", p.pack_pct, p.quarantine_pct)),
                    ])
                })
                .collect();
            (
                vec!["PID", "Command", "Est mW", "Wake/s", "CPU%", "Pk/Q%"],
                r,
            )
        } else {
            let tot_cpu: f64 = s
                .hw
                .top_procs
                .iter()
                .map(|p| p.cpu_pct)
                .sum::<f64>()
                .max(1.0);
            let r = s
                .hw
                .top_procs
                .iter()
                .map(|p| {
                    let est_mw = ((cpu_w * 1000.0) * (p.cpu_pct / tot_cpu)
                        + p.wakeups_per_sec * 1.2)
                        .min(cpu_w * 1000.0);
                    Row::new(vec![
                        Cell::from(p.pid.to_string()),
                        Cell::from(p.comm.clone()),
                        Cell::from(format!("{est_mw:.0}mW")),
                        Cell::from(format!("{:.0}/s", p.wakeups_per_sec)),
                        Cell::from(format!("{:.1}%", p.cpu_pct)),
                        Cell::from("—"),
                    ])
                })
                .collect();
            (
                vec!["PID", "Command", "Est mW", "CtxSw", "CPU%", "Pk/Q%"],
                r,
            )
        };

    let widths = [
        Constraint::Length(7),
        Constraint::Min(14),
        Constraint::Length(8),
        Constraint::Length(8),
        Constraint::Length(7),
        Constraint::Length(9),
    ];
    let table = Table::new(table_rows, widths)
        .header(
            Row::new(header_cells)
                .style(Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD)),
        )
        .block(
            Block::default()
                .title(if s.nn_attached {
                    " Top Power & Wakeup Offenders (eBPF · 'd' demote top / 'u' undo) "
                } else {
                    " Top Power & Wakeup Offenders (/proc · 'd' demote top / 'u' undo) "
                })
                .borders(Borders::ALL),
        );
    f.render_widget(table, bottom[1]);
}

/// Tab 2: Live Per-Core Neural Heatmap (with CPPC ★ Golden Cores & V²·f Knee) + 18->20->4+skip NN X-Ray
fn draw_cores_nn(f: &mut Frame, area: Rect, s: &AppState) {
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Percentage(52), Constraint::Percentage(48)])
        .split(area);

    // Top: Per-Core Matrix (2 columns if >= 8 CPUs)
    let nr = s.topology.len().max(s.hw.per_cpu_freq_mhz.len());
    let mid = nr.div_ceil(2);
    let max_pref = s.topology.iter().map(|t| t.prefcore_rank).max().unwrap_or(0);
    let min_pref = s.topology.iter().map(|t| t.prefcore_rank).min().unwrap_or(0);
    let has_pref_tiers = max_pref > min_pref;
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
        .split(rows[0]);

    for (panel_idx, range) in [(0, 0..mid), (1, mid..nr)] {
        let mut lines = Vec::new();
        for cpu in range {
            let topo = s.topology.get(cpu);
            let mhz = s.hw.per_cpu_freq_mhz.get(cpu).copied().unwrap_or(0.0);
            let kcpu = s.kstats.per_cpu.get(cpu);
            let core_id = topo.map(|t| t.core_id).unwrap_or(cpu as u32);
            let sib = topo.map(|t| t.smt_sibling).unwrap_or(-1);
            let is_golden = has_pref_tiers
                && topo.map(|t| t.prefcore_rank == max_pref).unwrap_or(false);

            let (dot, dot_col, util, perf_s, bias_s, lat_s) = if let Some(kc) = kcpu {
                let d = if kc.is_busy { "●" } else { "○" };
                let dc = if kc.is_busy {
                    Color::LightGreen
                } else {
                    Color::DarkGray
                };
                let b_str = if kc.last_pack_bias > 0 {
                    format!("PACK{:+4}", kc.last_pack_bias)
                } else {
                    format!("SPRD{:+4}", kc.last_pack_bias)
                };
                (
                    d,
                    dc,
                    kc.util_pct,
                    format!("{:4}", kc.last_perf),
                    b_str,
                    format!("{:4}µs", kc.last_lat_us),
                )
            } else {
                let est_util = (mhz / 4500.0 * 100.0).clamp(0.0, 100.0);
                (
                    "·",
                    Color::Cyan,
                    est_util,
                    " n/a".into(),
                    "   —    ".into(),
                    "   —  ".into(),
                )
            };

            let bar_col = if util > 75.0 {
                Color::LightRed
            } else if util > 35.0 {
                Color::Yellow
            } else {
                Color::Cyan
            };
            let sib_tag = if sib >= 0 {
                format!("C{core_id:02}")
            } else {
                format!("P{core_id:02}")
            };

            let star_span = if is_golden {
                Span::styled("★", Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD))
            } else {
                Span::raw(" ")
            };

            lines.push(Line::from(vec![
                Span::styled(format!("{dot}"), Style::default().fg(dot_col)),
                star_span,
                Span::raw(format!("cpu{cpu:02}({sib_tag}) ")),
                Span::styled(bar_str(util, 10), Style::default().fg(bar_col)),
                Span::raw(format!(" {:4.0}MHz ", mhz)),
                Span::styled(format!("p:{perf_s} "), Style::default().fg(Color::Cyan)),
                Span::styled(
                    format!("{bias_s} "),
                    Style::default().fg(if bias_s.starts_with("PACK") {
                        Color::LightGreen
                    } else {
                        Color::Yellow
                    }),
                ),
                Span::raw(lat_s),
            ]));
        }
        let knee_tag = s
            .calibrated_knee_mhz
            .map(|m| format!(" · Knee {m}MHz"))
            .unwrap_or_default();
        let star_tag = if has_pref_tiers { " · ★Golden" } else { "" };
        let title = if panel_idx == 0 {
            format!(" Per-Core Matrix (0..{}{star_tag}) ", mid.saturating_sub(1))
        } else {
            format!(" Per-Core Matrix ({mid}..{}{knee_tag}) ", nr.saturating_sub(1))
        };
        f.render_widget(
            Paragraph::new(lines).block(Block::default().title(title).borders(Borders::ALL)),
            cols[panel_idx],
        );
    }

    // Bottom: Live In-Kernel Residual Neural Network X-Ray (18 Inputs -> 20 ReLU Hidden -> 4 Outputs + W_skip)
    let xray = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(46), Constraint::Percentage(54)])
        .split(rows[1]);

    // Use real live kernel features if attached, else synthesize live host telemetry features
    let feat: [i32; NN_IN] = if s.nn_attached && s.kstats.nn_inferences > 0 {
        s.kstats.avg_feat
    } else {
        let u = ((s.hw.c0_active_pct / 100.0) * 1024.0) as i32;
        let pp = s
            .profile
            .power_pressure(s.hw.on_battery, s.hw.hwmon.cpu_temp_c) as i32;
        [
            u.clamp(0, 1024),
            0,
            192,
            u.clamp(0, 1024),
            32,
            u.clamp(0, 1024),
            0,
            0,
            pp,
            512,
            0,
            0,
            0,
            256,
            512,
            1024,
            512,
            512,
            0,
            512,
        ]
    };

    let detail = s.active_weights.infer_detailed(feat);

    // 20 Q10 inputs rendered cleanly in 2 compact columns of 10 (with ▲/▼ arrows for velocity inputs!)
    let mut feat_lines = Vec::with_capacity(10);
    for row_idx in 0..10 {
        let a = row_idx;
        let b = row_idx + 10;
        let pa = (feat[a] as f64 / 1024.0 * 100.0).clamp(0.0, 100.0);
        let pb = (feat[b] as f64 / 1024.0 * 100.0).clamp(0.0, 100.0);
        let (b_val_str, b_val_col) = if b == 16 || b == 17 {
            if feat[b] > 560 {
                (format!("▲{:3}", feat[b]), Color::LightRed)
            } else if feat[b] < 464 {
                (format!("▼{:3}", feat[b]), Color::LightGreen)
            } else {
                (format!("─{:3}", feat[b]), Color::Cyan)
            }
        } else {
            (format!("{:4}", feat[b]), Color::Reset)
        };
        feat_lines.push(Line::from(vec![
            Span::styled(format!("{:<10}", FEATURE_NAMES[a]), Style::default().fg(Color::Cyan)),
            Span::styled(bar_str(pa, 6), Style::default().fg(Color::Yellow)),
            Span::raw(format!(" {:4} │ ", feat[a])),
            Span::styled(format!("{:<10}", FEATURE_NAMES[b]), Style::default().fg(Color::Cyan)),
            Span::styled(bar_str(pb, 6), Style::default().fg(Color::Yellow)),
            Span::styled(format!(" {b_val_str}"), Style::default().fg(b_val_col)),
        ]));
    }
    let feat_title = if s.nn_attached {
        " Live Kernel NN Inputs (20 Q10 + Recurrent) "
    } else {
        " Synthesized Host NN Inputs (20 Q10 + Recurrent) "
    };
    f.render_widget(
        Paragraph::new(feat_lines).block(Block::default().title(feat_title).borders(Borders::ALL)),
        xray[0],
    );

    // Hidden layer (12 SwiGLU-Q10 Bilinear Gated Pairs in 2 columns of 6) + 5 outputs
    let mut hid_lines = Vec::new();
    for row_idx in 0..6 {
        let a = row_idx;
        let b = row_idx + 6;
        let va = detail.hidden[a];
        let vb = detail.hidden[b];
        let ga = (detail.gates[a] as f64 / 1024.0 * 100.0).round() as u32;
        let gb = (detail.gates[b] as f64 / 1024.0 * 100.0).round() as u32;
        let pa = (va as f64 / 1024.0 * 100.0).clamp(0.0, 100.0);
        let pb = (vb as f64 / 1024.0 * 100.0).clamp(0.0, 100.0);
        let ca = if va > 50 {
            Color::LightGreen
        } else {
            Color::DarkGray
        };
        let cb = if vb > 50 {
            Color::LightGreen
        } else {
            Color::DarkGray
        };
        hid_lines.push(Line::from(vec![
            Span::styled(format!("{:<10} ", HIDDEN_NAMES[a]), Style::default().fg(ca)),
            Span::styled(bar_str(pa, 5), Style::default().fg(ca)),
            Span::raw(format!(" {:3}@{:>3}%│", va, ga)),
            Span::styled(format!("{:<10} ", HIDDEN_NAMES[b]), Style::default().fg(cb)),
            Span::styled(bar_str(pb, 5), Style::default().fg(cb)),
            Span::raw(format!(" {:3}@{:>3}%", vb, gb)),
        ]));
    }
    let (pmin, pmax, _, smin, smax) = s.profile.bounds(s.lat_budget_us);
    let nr_cpus = s.topology.len().max(2) as u32;
    let raw_perf = (detail.out[0] + 512).clamp(0, 1024) as u32;
    let mapped_perf = pmin + ((raw_perf * (pmax - pmin)) >> 10);
    let raw_slice = (detail.out[2] + 512).clamp(0, 1024) as u64;
    let mapped_slice_ms = (smin + (((smax - smin) * raw_slice) >> 10)) as f64 / 1000.0;
    let raw_cl = (detail.out[3] + 512).clamp(0, 1024) as u32;
    let cl_cpus = (2 + ((raw_cl * nr_cpus.saturating_sub(2) + 512) >> 10)).clamp(2, nr_cpus);
    let urg = detail.out[4].clamp(-1024, 1024);
    let route_str = if detail.out[1] > 0 { "PACK" } else { "SPREAD" };

    hid_lines.push(Line::from(""));
    hid_lines.push(Line::from(vec![
        Span::styled(
            "OUT -> ",
            Style::default()
                .fg(Color::LightMagenta)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!("perf={mapped_perf} "),
            Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!("{route_str}({:+}) ", detail.out[1]),
            Style::default()
                .fg(if detail.out[1] > 0 {
                    Color::LightGreen
                } else {
                    Color::Yellow
                })
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!("sl={mapped_slice_ms:.1}ms cl={cl_cpus}/{nr_cpus} "),
            Style::default().fg(Color::White),
        ),
        Span::styled(
            format!("urg={urg:+}"),
            Style::default()
                .fg(if urg > 200 {
                    Color::LightRed
                } else if urg < -200 {
                    Color::DarkGray
                } else {
                    Color::Cyan
                })
                .add_modifier(Modifier::BOLD),
        ),
    ]));

    f.render_widget(
        Paragraph::new(hid_lines).block(
            Block::default()
                .title(" SwiGLU-Q10 Brain X-Ray: 12 Gated Pairs (h@gate%) -> 5 Outputs ")
                .borders(Borders::ALL),
        ),
        xray[1],
    );
}

/// Tab 3: In-Kernel 16-Bucket Log2 Scheduling Latency Histogram + Rolling Traces
fn draw_latency(f: &mut Frame, area: Rect, s: &AppState) {
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Percentage(55),
            Constraint::Length(4),
            Constraint::Min(5),
        ])
        .split(area);

    // Use delta histogram if active, fallback to cumulative
    let active_hist = if s.kstats.lat_hist.iter().sum::<u64>() > 0 {
        &s.kstats.lat_hist
    } else {
        &s.cum_lat_hist
    };

    let budget_us = s.bank.active().lat_budget_us;
    let bars: Vec<Bar> = (0..16)
        .map(|i| {
            let over_budget = LAT_BUCKET_BOUNDS_US[i] > budget_us;
            let color = if over_budget {
                Color::LightRed
            } else if LAT_BUCKET_BOUNDS_US[i] > budget_us * 0.5 {
                Color::Yellow
            } else {
                Color::LightGreen
            };
            Bar::default()
                .label(Line::from(LAT_BUCKET_LABELS[i]))
                .value(active_hist[i])
                .style(Style::default().fg(color))
        })
        .collect();

    let chart = BarChart::default()
        .block(
            Block::default()
                .title(format!(
                    " Live In-Kernel Wakeup-to-Run Latency Histogram (µs / ms) · Budget: {:.0} µs (use [ / ] to tune live) ",
                    budget_us
                ))
                .borders(Borders::ALL),
        )
        .data(BarGroup::default().bars(&bars))
        .bar_width(4)
        .bar_gap(1)
        .value_style(Style::default().fg(Color::White));
    f.render_widget(chart, rows[0]);

    let summary = Paragraph::new(vec![
        Line::from(format!(
            "Current Window: p50={:.0}µs  p95={:.0}µs  p99={:.0}µs   |   Total Dispatches: {}   Total NN Inferences: {}",
            s.kstats.p50_lat_us,
            s.kstats.p95_lat_us,
            s.kstats.p99_lat_us,
            s.total_dispatches,
            s.total_inferences
        )),
        Line::from(format!(
            "Hard Guardrail Trips: {}   Preempt Kicks: {}   CMA-ES Safety Rejections: {}",
            s.total_guard_trips, s.total_preempt_kicks, s.safety_rejections
        )),
    ])
    .block(
        Block::default()
            .title(" Guardrail & Scheduler Counters ")
            .borders(Borders::ALL),
    );
    f.render_widget(summary, rows[1]);

    let traces = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
        .split(rows[2]);

    let p50_spark = Sparkline::default()
        .block(
            Block::default()
                .title(" Rolling p50 Latency (µs) ")
                .borders(Borders::ALL),
        )
        .data(&s.p50_history)
        .style(Style::default().fg(Color::Cyan));
    f.render_widget(p50_spark, traces[0]);

    let p99_spark = Sparkline::default()
        .block(
            Block::default()
                .title(" Rolling p99 Latency (µs) ")
                .borders(Borders::ALL),
        )
        .data(&s.p99_history)
        .style(Style::default().fg(Color::Yellow));
    f.render_widget(p99_spark, traces[1]);
}

/// Tab 4: Interactive Scrollable Hardware Sysfs Auditor
fn draw_optimize(f: &mut Frame, area: Rect, s: &mut AppState) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(8), Constraint::Length(5)])
        .split(area);

    let rows: Vec<Row> = s
        .tweaks
        .iter()
        .map(|tw| {
            let (badge, style) = if !tw.safe {
                ("HID-SAFE", Style::default().fg(Color::Cyan))
            } else if tw.is_optimal {
                ("GOOD", Style::default().fg(Color::Green))
            } else {
                (
                    "TUNE",
                    Style::default()
                        .fg(Color::Yellow)
                        .add_modifier(Modifier::BOLD),
                )
            };
            Row::new(vec![
                Cell::from(badge).style(style),
                Cell::from(tw.category.tag()).style(Style::default().fg(Color::DarkGray)),
                Cell::from(tw.label.clone()),
                Cell::from(tw.current.clone()),
                Cell::from(tw.target.clone()),
            ])
        })
        .collect();

    let widths = [
        Constraint::Length(10),
        Constraint::Length(6),
        Constraint::Percentage(50),
        Constraint::Length(18),
        Constraint::Length(18),
    ];
    let opt_count = s.tweaks.iter().filter(|t| t.safe && !t.is_optimal).count();
    let table = Table::new(rows, widths)
        .header(
            Row::new(vec!["Status", "Cat", "Hardware Knob", "Current", "Target"])
                .style(Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD)),
        )
        .row_highlight_style(
            Style::default()
                .bg(Color::DarkGray)
                .fg(Color::White)
                .add_modifier(Modifier::BOLD),
        )
        .highlight_symbol("▶ ")
        .block(
            Block::default()
                .title(format!(
                    " Hardware Sysfs Power Audit ({opt_count} safe tweaks · ↑/↓ select · Enter apply one · 'a' apply all · 'r' restore) "
                ))
                .borders(Borders::ALL),
        );
    f.render_stateful_widget(table, chunks[0], &mut s.opt_table_state);

    let detail_lines = if let Some(tw) = s
        .opt_table_state
        .selected()
        .and_then(|idx| s.tweaks.get(idx))
    {
        vec![
            Line::from(vec![
                Span::styled("Path: ", Style::default().fg(Color::Cyan)),
                Span::raw(tw.path.display().to_string()),
            ]),
            Line::from(vec![
                Span::styled("Impact: ", Style::default().fg(Color::LightGreen)),
                Span::raw(tw.note.clone()),
            ]),
            Line::from(format!(
                "State: {} -> {}  ({})",
                tw.current,
                tw.target,
                if !tw.safe {
                    "Protected HID device"
                } else if tw.is_optimal {
                    "Already optimal"
                } else {
                    "Press Enter to apply this knob safely"
                }
            )),
        ]
    } else {
        vec![Line::raw("No hardware sysfs knobs detected.")]
    };

    f.render_widget(
        Paragraph::new(detail_lines)
            .block(
                Block::default()
                    .title(" Selected Knob Details ")
                    .borders(Borders::ALL),
            )
            .wrap(Wrap { trim: true }),
        chunks[1],
    );
}

fn draw_footer(f: &mut Frame, area: Rect, s: &AppState) {
    let lines = vec![
        Line::styled(&s.status_msg, Style::default().fg(Color::LightGreen)),
        Line::styled(
            " [1-4/Tab] Views  [p] Profile  [f] Fan/Therm  [e] Endurance  [t] Train  [d/u] Demote  [a/r] Sysfs  [?] Help  [q] Quit",
            Style::default().fg(Color::DarkGray),
        ),
    ];
    f.render_widget(Paragraph::new(lines), area);
}

fn draw_help_overlay(f: &mut Frame, area: Rect) {
    let w = 68u16.min(area.width.saturating_sub(4));
    let h = 16u16.min(area.height.saturating_sub(4));
    let rect = Rect {
        x: area.x + (area.width.saturating_sub(w)) / 2,
        y: area.y + (area.height.saturating_sub(h)) / 2,
        width: w,
        height: h,
    };
    let lines = vec![
        Line::styled(
            " WATTDOG Keybindings",
            Style::default()
                .fg(Color::LightGreen)
                .add_modifier(Modifier::BOLD),
        ),
        Line::raw(""),
        Line::raw("  1 / 2 / 3 / 4, Tab   Switch between Overview, Cores&NN, Latency, Optimize"),
        Line::raw("  p                    Cycle profile (AUTO / ENDUR / ECO / BALANCED / PERF)"),
        Line::raw("  f                    Cycle thermal/fan policy (BALANCED / SILENT / PERF)"),
        Line::raw("  e                    Apply all ENDURANCE max-battery-hours tweaks now"),
        Line::raw("  t                    Pause / resume live Antithetic CMA-ES training"),
        Line::raw("  n                    Toggle in-kernel NN On/Off (records live A/B Watts)"),
        Line::raw("  [ / ]                Tighten / relax hard latency guardrail (±250 µs)"),
        Line::raw("  ↑/↓ or j/k, Enter    Navigate & apply single knob in Optimize tab"),
        Line::raw("  a / r                Apply all safe sysfs tweaks / Restore snapshot"),
        Line::raw("  s / R                Save best NN weights / Reset to energy-aware prior"),
        Line::raw("  d / u                Quarantine & demote top offender / Undo demotion"),
        Line::raw("  ? / Esc              Close this help overlay"),
        Line::raw("  q / Ctrl+C           Quit and cleanly return to stock EEVDF"),
    ];
    f.render_widget(Clear, rect);
    f.render_widget(
        Paragraph::new(lines).block(
            Block::default()
                .title(" Help (press ? or Esc to close) ")
                .borders(Borders::ALL)
                .style(Style::default().bg(Color::Black).fg(Color::White)),
        ),
        rect,
    );
}

fn bar_str(pct: f64, width: usize) -> String {
    let filled = ((pct / 100.0) * width as f64)
        .round()
        .clamp(0.0, width as f64) as usize;
    format!("{}{}", "█".repeat(filled), "░".repeat(width - filled))
}
