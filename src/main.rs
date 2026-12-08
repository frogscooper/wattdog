mod bench;
mod bpf_intf;
mod bpf_skel;
mod nn;
mod optimize;
mod scheduler;
mod telemetry;
mod tui;

use anyhow::Result;
use clap::{Parser, Subcommand};
use libbpf_rs::OpenObject;
use serde::Serialize;
use std::mem::MaybeUninit;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use crate::bench::{run_benchmark, BenchOptions};
use crate::nn::{
    canonical_scenarios, EvalMetrics, NnWeights, OnlineCmaEs, PowerProfile, HIDDEN_NAMES,
    NN_HIDDEN, NN_IN, NN_OUT, NN_PARAM_COUNT,
};
use crate::optimize::{
    apply_safe_tweaks, audit_hardware, default_snapshot_path, generate_systemd_export,
    restore_snapshot, HardwareTweak,
};
use crate::scheduler::{SchedulerConfig, WattdogScheduler};
use crate::telemetry::{resolve_config_dir, HardwareSnapshot, TelemetryReader};
use crate::tui::{run_tui, TuiOptions};

#[derive(Parser)]
#[command(
    name = "wattdog",
    version,
    about = "In-kernel sched_ext eBPF neural network (10->16->3 Q10) + hardware power profiler & optimizer"
)]
struct Cli {
    /// Path to saved NN weight profile JSON
    #[arg(long, global = true)]
    weights: Option<PathBuf>,

    /// Target p99 scheduling latency budget in microseconds (hard no-throttle guardrail)
    #[arg(long, global = true, default_value_t = 2000)]
    lat_budget_us: u64,

    /// Power/latency profile (auto adapts to AC/Battery + CPU temperature)
    #[arg(long, global = true, value_enum, default_value_t = PowerProfile::Auto)]
    profile: PowerProfile,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    /// Launch the interactive 4-tab TUI (attaches in-kernel NN when run with sudo)
    Tui {
        /// Start with online CMA-ES training paused (use loaded/prior weights directly)
        #[arg(long)]
        no_train: bool,

        /// Run in read-only diagnostic mode without attaching sched_ext
        #[arg(long)]
        no_sched: bool,
    },

    /// Run the in-kernel sched_ext NN headless (Ctrl+C cleanly returns to stock EEVDF)
    Run {
        /// Disable online CMA-ES weight adaptation
        #[arg(long)]
        no_train: bool,

        /// Evaluation window in milliseconds per CMA-ES candidate
        #[arg(long, default_value_t = 1500)]
        eval_ms: u64,

        /// Override minimum SCX cpuperf target [64..1024]
        #[arg(long)]
        perf_min: Option<u32>,
    },

    /// One-shot hardware power, thermal, C-state, and sysfs diagnostic report (no root needed)
    Diagnose {
        /// Emit machine-readable JSON
        #[arg(long)]
        json: bool,
    },

    /// Inspect NN weights (saved or prior) across canonical workload regimes (no root needed)
    Inspect,

    /// Audit, safely apply, restore, or A/B verify hardware sysfs power optimizations
    Optimize {
        /// Apply all safe hardware tweaks (snapshots originals first; HID devices protected)
        #[arg(long)]
        apply: bool,

        /// Restore original sysfs values from the saved snapshot
        #[arg(long)]
        restore: bool,

        /// Measure baseline Watts, apply safe tweaks, and measure post-tweak Watt delta
        #[arg(long)]
        verify: bool,
    },

    /// Interleaved A/B benchmark: Stock Linux vs Wattdog In-Kernel NN (Watts, Joules, EDP, C3%, p99)
    Bench {
        /// Duration in seconds per workload
        #[arg(long, default_value_t = 4)]
        duration: u64,

        /// Seconds of online CMA-ES warmup before measuring Wattdog (0 to use prior/loaded weights)
        #[arg(long, default_value_t = 8)]
        warmup: u64,

        /// Number of interleaved A/B rounds (alternates order to cancel thermal drift)
        #[arg(long, default_value_t = 1)]
        rounds: usize,

        /// Cooldown pause in seconds between Stock and Wattdog runs
        #[arg(long, default_value_t = 1)]
        cooldown: u64,

        /// Save warmup-trained weights to --weights path
        #[arg(long)]
        save_weights: bool,

        /// Print GitHub-flavored Markdown table
        #[arg(long)]
        markdown: bool,

        /// Emit machine-readable JSON report
        #[arg(long)]
        json: bool,
    },

    /// Print persistent udev rules + systemd unit(s) for safe hardware tuning
    ExportSystemd {
        /// Also emit wattdog-sched.service for running the in-kernel sched_ext NN on boot
        #[arg(long)]
        with_sched: bool,
    },
}

#[derive(Serialize)]
struct DiagnoseJson {
    nr_cpus: usize,
    hardware: HardwareSnapshot,
    tweaks: Vec<HardwareTweak>,
}

fn default_weights_path() -> PathBuf {
    resolve_config_dir().join("weights.json")
}

fn load_or_prior_weights(path: &PathBuf) -> (NnWeights, Option<(u32, f64)>) {
    if path.exists() {
        match NnWeights::load_profile(path) {
            Ok(p) => return (p.weights, Some((p.generation, p.best_loss))),
            Err(e) => eprintln!(
                "note: could not load {}: {e}; using {NN_IN}->{NN_HIDDEN}->{NN_OUT} energy-aware prior",
                path.display()
            ),
        }
    }
    (NnWeights::energy_aware_prior(), None)
}

fn main() -> Result<()> {
    // Restore default UNIX SIGPIPE handling so piping to `head`/`grep` exits cleanly without panic
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_DFL);
    }

    let cli = Cli::parse();
    let weights_path = cli.weights.unwrap_or_else(default_weights_path);

    match cli.command.unwrap_or(Commands::Tui {
        no_train: false,
        no_sched: false,
    }) {
        Commands::Tui { no_train, no_sched } => {
            let mut tel = TelemetryReader::new();
            let nr_cpus = tel.nr_cpus();
            let (initial_weights, _) = load_or_prior_weights(&weights_path);
            let probe = tel.sample_fast();
            let (pmin, pmax, lg, smin, smax) = cli.profile.bounds(cli.lat_budget_us);
            let pwr_press = cli
                .profile
                .power_pressure(probe.on_battery, probe.hwmon.cpu_temp_c);

            let mut open_obj = MaybeUninit::<OpenObject>::uninit();
            let (sched, attach_err) = if no_sched {
                (None, None)
            } else {
                let cfg = SchedulerConfig {
                    perf_min: pmin,
                    perf_max: pmax,
                    lat_guard_us: lg,
                    slice_min_us: smin,
                    slice_max_us: smax,
                    power_pressure: pwr_press,
                    nn_enabled: true,
                };
                match WattdogScheduler::attach(&mut open_obj, nr_cpus, &initial_weights, &cfg) {
                    Ok(s) => (Some(s), None),
                    Err(e) => (None, Some(e.to_string())),
                }
            };

            run_tui(
                tel,
                sched,
                TuiOptions {
                    train_enabled: !no_train,
                    lat_budget_us: cli.lat_budget_us,
                    profile: cli.profile,
                    weights_path,
                    initial_weights,
                },
                attach_err,
            )
        }

        Commands::Run {
            no_train,
            eval_ms,
            perf_min,
        } => {
            let train = !no_train;
            let mut tel = TelemetryReader::new();
            let nr_cpus = tel.nr_cpus();
            let (initial_weights, _) = load_or_prior_weights(&weights_path);
            let probe = tel.sample_fast();
            let (base_pmin, pmax, lg, smin, smax) = cli.profile.bounds(cli.lat_budget_us);
            let pmin = perf_min.unwrap_or(base_pmin).clamp(64, pmax);
            let pwr_press = cli
                .profile
                .power_pressure(probe.on_battery, probe.hwmon.cpu_temp_c);

            let cfg = SchedulerConfig {
                perf_min: pmin,
                perf_max: pmax,
                lat_guard_us: lg,
                slice_min_us: smin,
                slice_max_us: smax,
                power_pressure: pwr_press,
                nn_enabled: true,
            };

            let mut open_obj = MaybeUninit::<OpenObject>::uninit();
            let mut sched =
                WattdogScheduler::attach(&mut open_obj, nr_cpus, &initial_weights, &cfg)?;

            let running = Arc::new(AtomicBool::new(true));
            let r = running.clone();
            ctrlc::set_handler(move || {
                r.store(false, Ordering::SeqCst);
            })?;

            println!(
                "wattdog attached to sched_ext ({nr_cpus} CPUs | Q10 {NN_IN}->{NN_HIDDEN}->{NN_OUT} ({NN_PARAM_COUNT} params) | profile={} | budget={lg}µs)",
                cli.profile.label()
            );
            println!("Press Ctrl+C to cleanly detach and restore stock Linux scheduler.\n");

            let mut cma = OnlineCmaEs::new(initial_weights, lg as f64, 0x5744_4F47);
            let _ = tel.sample_fast();
            let _ = sched.read_stats_delta();

            while running.load(Ordering::SeqCst) {
                if sched.exited() {
                    sched.report_exit()?;
                    break;
                }
                thread::sleep(Duration::from_millis(eval_ms.max(400)));
                let hw = tel.sample_fast();
                let ks = sched.read_stats_delta();
                let watts = hw.primary_watts.unwrap_or(0.0);

                // Push live AC/Battery + CPU thermal pressure into the kernel NN
                let live_pp = cli
                    .profile
                    .power_pressure(hw.on_battery, hw.hwmon.cpu_temp_c);
                let _ = sched.update_ctrl_live(pmin, pmax, lg, smin, smax, live_pp);

                if train && hw.primary_watts.is_some() {
                    let (next_w, _, rejected) = cma.report_and_next(EvalMetrics {
                        avg_watts: watts,
                        p99_lat_us: ks.p99_lat_us,
                        guard_trips: ks.lat_guard_trips,
                        c3_pct: hw.deepest_cstate_pct,
                        active_util_frac: hw.c0_active_pct / 100.0,
                    });
                    let swap_target = if rejected { &cma.best_weights } else { &next_w };
                    sched.hot_swap_weights(swap_target, cma.generation)?;
                }

                let temp_s = hw
                    .hwmon
                    .cpu_temp_c
                    .map(|t| format!("{t:4.1}°C"))
                    .unwrap_or_else(|| "  n/a ".into());
                println!(
                    "gen={:<3} W={:5.2} ({:<10}) ΔW={:+5.2} {} deepC={:4.1}% perf={:4.0} slice={:4.1}ms pack={:4.1}% p50={:4.0}µs p99={:5.0}µs guard={}",
                    cma.generation,
                    watts,
                    hw.primary_source,
                    cma.last_residual_w,
                    temp_s,
                    hw.deepest_cstate_pct,
                    ks.avg_perf,
                    ks.avg_slice_ms,
                    ks.pack_ratio_pct,
                    ks.p50_lat_us,
                    ks.p99_lat_us,
                    ks.lat_guard_trips,
                );
            }

            if train && cma.generation > 0 {
                if let Ok(()) =
                    cma.best_weights
                        .save_profile(&weights_path, cma.generation, cma.best_loss)
                {
                    println!("\nSaved best NN weights to {}", weights_path.display());
                }
            }
            println!("Detaching wattdog cleanly...");
            drop(sched);
            Ok(())
        }

        Commands::Diagnose { json } => {
            let mut tel = TelemetryReader::new();
            let _ = tel.sample();
            thread::sleep(Duration::from_millis(600));
            let hw = tel.sample();
            let tweaks = audit_hardware();

            if json {
                let payload = DiagnoseJson {
                    nr_cpus: tel.nr_cpus(),
                    hardware: hw,
                    tweaks,
                };
                println!("{}", serde_json::to_string_pretty(&payload)?);
                return Ok(());
            }

            let topo = tel.topology();
            let phys_cores = {
                let mut ids: Vec<u32> = topo.iter().map(|t| t.core_id).collect();
                ids.sort_unstable();
                ids.dedup();
                ids.len()
            };
            let llc_domains = {
                let mut ids: Vec<i32> = topo.iter().map(|t| t.llc_id).collect();
                ids.sort_unstable();
                ids.dedup();
                ids.len()
            };

            println!("=== wattdog hardware power diagnosis ===");
            println!(
                "CPUs: {} logical ({} physical cores, {} LLC) | Avg Freq: {:.0} MHz | Driver: {}",
                tel.nr_cpus(),
                phys_cores,
                llc_domains,
                hw.avg_freq_mhz,
                hw.scaling_driver
            );
            println!(
                "Governor: {} | EPP: {} | Platform Profile: {}",
                hw.governor,
                hw.epp,
                hw.platform_profile.as_deref().unwrap_or("n/a")
            );
            if let Some(w) = hw.primary_watts {
                println!("Power Draw: {:.2} W ({})", w, hw.primary_source);
            } else {
                println!("Power Draw: {}", hw.primary_source);
            }
            if let Some(b) = &hw.battery {
                let eta = b
                    .remaining_hours
                    .map(|h| format!(" · {:.1}h remaining", h))
                    .unwrap_or_default();
                println!(
                    "Battery: {}% ({}){}{}",
                    b.capacity_pct,
                    b.status,
                    b.power_w
                        .map(|w| format!(" · {:.2} W", w))
                        .unwrap_or_default(),
                    eta
                );
            }
            let mut therm_parts = Vec::new();
            if let Some(t) = hw.hwmon.cpu_temp_c {
                therm_parts.push(format!("CPU {t:.1}°C"));
            }
            if let Some(t) = hw.hwmon.gpu_temp_c {
                therm_parts.push(format!("GPU {t:.1}°C"));
            }
            if let Some(t) = hw.hwmon.nvme_temp_c {
                therm_parts.push(format!("NVMe {t:.1}°C"));
            }
            if let Some(rpm) = hw.hwmon.fan_rpm {
                therm_parts.push(format!("Fan {rpm} RPM"));
            }
            if !therm_parts.is_empty() {
                println!("Thermals & Fan: {}", therm_parts.join(" | "));
            }

            println!("\nCPU C-States (C0 active: {:.1}%):", hw.c0_active_pct);
            for cs in &hw.cstates {
                let bar = ascii_bar(cs.pct, 20);
                println!("  {:<8} {:5.1}%  {}", cs.name, cs.pct, bar);
            }

            let bad: Vec<_> = tweaks.iter().filter(|t| t.safe && !t.is_optimal).collect();
            let hid_protected = tweaks.iter().filter(|t| !t.safe).count();
            println!(
                "\nHardware Sysfs Audit: {} safe tweaks available ({} HID input devices protected)",
                bad.len(),
                hid_protected
            );
            for tw in bad.iter().take(14) {
                println!(
                    "  [TUNE {:<5}] {:<40} {} -> {}",
                    tw.category.tag(),
                    tw.label,
                    tw.current,
                    tw.target
                );
            }
            if bad.len() > 14 {
                println!(
                    "  ... and {} more (`wattdog optimize` for full list)",
                    bad.len() - 14
                );
            }

            println!("\nTop Wakeup / CPU Processes:");
            for p in hw.top_procs.iter().take(8) {
                println!(
                    "  PID {:<7} {:<18} CPU={:5.1}%  CtxSw={:6.0}/s",
                    p.pid, p.comm, p.cpu_pct, p.wakeups_per_sec
                );
            }
            Ok(())
        }

        Commands::Inspect => {
            let (weights, meta) = load_or_prior_weights(&weights_path);
            let (pmin, pmax, lg, smin, smax) = cli.profile.bounds(cli.lat_budget_us);

            println!(
                "=== wattdog Q10 neural network inspector ({NN_IN} -> {NN_HIDDEN} ReLU -> {NN_OUT}, {NN_PARAM_COUNT} params) ==="
            );
            match meta {
                Some((generation, loss)) => println!(
                    "Source: {} (gen {generation}, best_loss {loss:.2})",
                    weights_path.display()
                ),
                None => println!("Source: built-in energy-aware prior (no saved weights yet)"),
            }
            println!(
                "Profile: {} | cpuperf=[{pmin}..{pmax}] | slice=[{:.1}..{:.1}ms] | lat_guard={lg}µs\n",
                cli.profile.label(),
                smin as f64 / 1000.0,
                smax as f64 / 1000.0
            );
            println!(
                "{:<22} | {:>9} | {:>14} | {:>8} | {}",
                "Scenario", "cpuperf", "Routing", "Slice", "Top Active Hidden Units"
            );
            println!("{}", "-".repeat(100));

            for (name, _desc, feat) in canonical_scenarios() {
                let det = weights.infer_detailed(feat);
                let raw_perf = (det.out[0] + 512).clamp(0, 1024) as u32;
                let perf = pmin + ((raw_perf * (pmax - pmin)) >> 10);
                let bias = det.out[1].clamp(-1024, 1024);
                let routing = if bias > 0 {
                    format!("PACK ({:+4})", bias)
                } else {
                    format!("SPREAD ({:+4})", bias)
                };
                let raw_slice = (det.out[2] + 512).clamp(0, 1024) as u64;
                let slice_ms = (smin + (((smax - smin) * raw_slice) >> 10)) as f64 / 1000.0;

                let mut active: Vec<(usize, i32)> = det
                    .hidden
                    .iter()
                    .copied()
                    .enumerate()
                    .filter(|&(_, v)| v > 40)
                    .collect();
                active.sort_by(|a, b| b.1.cmp(&a.1));
                let top_str: String = active
                    .iter()
                    .take(3)
                    .map(|&(idx, v)| format!("{}({:.2})", HIDDEN_NAMES[idx], v as f64 / 1024.0))
                    .collect::<Vec<_>>()
                    .join(", ");

                println!(
                    "{:<22} | {:>4}/1024 | {:>14} | {:>6.1}ms | {}",
                    name, perf, routing, slice_ms, top_str
                );
            }
            Ok(())
        }

        Commands::Optimize {
            apply,
            restore,
            verify,
        } => {
            let snap = default_snapshot_path();
            if restore {
                let (n, errs) = restore_snapshot(&snap)?;
                println!("Restored {n} sysfs knobs from {}", snap.display());
                for e in errs {
                    eprintln!("  warn: {e}");
                }
                return Ok(());
            }

            if verify {
                let mut tel = TelemetryReader::new();
                println!("Measuring baseline idle power (3s)...");
                let _ = tel.sample_fast();
                let t0 = Instant::now();
                let mut base_sum = 0.0;
                let mut base_n = 0;
                while t0.elapsed() < Duration::from_secs(3) {
                    thread::sleep(Duration::from_millis(500));
                    if let Some(w) = tel.sample_fast().primary_watts {
                        base_sum += w;
                        base_n += 1;
                    }
                }
                let base_w = if base_n > 0 {
                    base_sum / base_n as f64
                } else {
                    0.0
                };

                let (applied, notes) = apply_safe_tweaks(&snap)?;
                println!(
                    "Applied {applied} safe hardware tweaks (snapshot: {})",
                    snap.display()
                );
                for note in notes {
                    eprintln!("  note: {note}");
                }

                println!("Measuring post-optimization power (3s)...");
                thread::sleep(Duration::from_millis(500));
                let _ = tel.sample_fast();
                let t1 = Instant::now();
                let mut after_sum = 0.0;
                let mut after_n = 0;
                while t1.elapsed() < Duration::from_secs(3) {
                    thread::sleep(Duration::from_millis(500));
                    if let Some(w) = tel.sample_fast().primary_watts {
                        after_sum += w;
                        after_n += 1;
                    }
                }
                let after_w = if after_n > 0 {
                    after_sum / after_n as f64
                } else {
                    0.0
                };
                println!(
                    "\nMeasured Power Delta: {:.2} W -> {:.2} W ({:+.2} W)",
                    base_w,
                    after_w,
                    after_w - base_w
                );
                return Ok(());
            }

            if apply {
                let (applied, notes) = apply_safe_tweaks(&snap)?;
                println!(
                    "Applied {applied} safe hardware power optimizations (rollback snapshot: {})",
                    snap.display()
                );
                for n in notes {
                    eprintln!("  note: {n}");
                }
                return Ok(());
            }

            let tweaks = audit_hardware();
            println!(
                "{:<10} {:<6} {:<42} {:<16} {:<16}",
                "STATUS", "CAT", "KNOB", "CURRENT", "TARGET"
            );
            println!("{}", "-".repeat(94));
            for tw in tweaks {
                let status = if !tw.safe {
                    "HID-SAFE"
                } else if tw.is_optimal {
                    "GOOD"
                } else {
                    "TUNE"
                };
                println!(
                    "{:<10} {:<6} {:<42} {:<16} {:<16}",
                    status,
                    tw.category.tag(),
                    tw.label,
                    tw.current,
                    tw.target
                );
            }
            println!("\nRun `sudo wattdog optimize --apply` or `--verify` to apply safely.");
            Ok(())
        }

        Commands::Bench {
            duration,
            warmup,
            rounds,
            cooldown,
            save_weights,
            markdown,
            json,
        } => {
            let (initial_weights, _) = load_or_prior_weights(&weights_path);
            let save_path = if save_weights {
                Some(weights_path.as_path())
            } else {
                None
            };
            run_benchmark(BenchOptions {
                duration_secs: duration,
                warmup_secs: warmup,
                rounds,
                cooldown_secs: cooldown,
                lat_budget_us: cli.lat_budget_us,
                profile: cli.profile,
                initial_weights,
                save_weights_path: save_path,
                markdown,
                json,
            })
        }

        Commands::ExportSystemd { with_sched } => {
            print!("{}", generate_systemd_export(with_sched));
            Ok(())
        }
    }
}

fn ascii_bar(pct: f64, width: usize) -> String {
    let filled = ((pct / 100.0) * width as f64)
        .round()
        .clamp(0.0, width as f64) as usize;
    format!("{}{}", "█".repeat(filled), "░".repeat(width - filled))
}
