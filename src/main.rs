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
use std::mem::MaybeUninit;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use crate::nn::{EvalMetrics, NnWeights, OnlineCmaEs};
use crate::optimize::{
    apply_safe_tweaks, audit_hardware, default_snapshot_path, generate_systemd_export,
    restore_snapshot,
};
use crate::scheduler::{SchedulerConfig, WattdogScheduler};
use crate::telemetry::TelemetryReader;
use crate::tui::{run_tui, TuiOptions};

#[derive(Parser)]
#[command(
    name = "wattdog",
    version,
    about = "In-kernel sched_ext eBPF neural network + hardware power profiler & optimizer"
)]
struct Cli {
    /// Path to saved NN weight profile JSON
    #[arg(long, global = true)]
    weights: Option<PathBuf>,

    /// Target p99 scheduling latency budget in microseconds (no-throttle guardrail)
    #[arg(long, global = true, default_value_t = 2000)]
    lat_budget_us: u64,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    /// Launch the interactive TUI (attaches in-kernel NN when run with sudo)
    Tui {
        /// Enable live online CMA-ES learning on startup
        #[arg(long, default_value_t = true)]
        train: bool,

        /// Run in read-only diagnostic mode without attaching sched_ext
        #[arg(long)]
        no_sched: bool,
    },

    /// Run the in-kernel sched_ext NN headless (Ctrl+C cleanly returns to stock EEVDF)
    Run {
        /// Enable online CMA-ES weight adaptation
        #[arg(long, default_value_t = true)]
        train: bool,

        /// Evaluation window in milliseconds per CMA-ES candidate
        #[arg(long, default_value_t = 1500)]
        eval_ms: u64,

        /// Minimum SCX cpuperf target [64..1024]
        #[arg(long, default_value_t = 160)]
        perf_min: u32,
    },

    /// One-shot hardware power, C-state, and sysfs diagnostic report (no root needed)
    Diagnose,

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

    /// Benchmark Stock Linux vs Wattdog In-Kernel NN (Watts, Joules, Wall Time, C3%, p99)
    Bench {
        /// Duration in seconds per workload
        #[arg(long, default_value_t = 4)]
        duration: u64,

        /// Seconds of online CMA-ES warmup before measuring Wattdog (0 to use prior/loaded weights)
        #[arg(long, default_value_t = 8)]
        warmup: u64,

        /// Print GitHub-flavored Markdown table
        #[arg(long)]
        markdown: bool,
    },

    /// Print zero-daemon udev rules + systemd unit for persistent safe hardware tuning
    ExportSystemd,
}

fn default_weights_path() -> PathBuf {
    if let Ok(home) = std::env::var("HOME") {
        PathBuf::from(home).join(".config/wattdog/weights.json")
    } else {
        PathBuf::from("wattdog_weights.json")
    }
}

fn load_or_prior_weights(path: &PathBuf) -> NnWeights {
    if path.exists() {
        match NnWeights::load_profile(path) {
            Ok(p) => return p.weights,
            Err(e) => eprintln!("note: could not load {}: {e}; using energy-aware prior", path.display()),
        }
    }
    NnWeights::energy_aware_prior()
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let weights_path = cli.weights.unwrap_or_else(default_weights_path);

    match cli.command.unwrap_or(Commands::Tui {
        train: true,
        no_sched: false,
    }) {
        Commands::Tui { train, no_sched } => {
            let tel = TelemetryReader::new();
            let nr_cpus = tel.nr_cpus();
            let initial_weights = load_or_prior_weights(&weights_path);
            let mut open_obj = MaybeUninit::<OpenObject>::uninit();

            let (sched, attach_err) = if no_sched {
                (None, None)
            } else {
                let cfg = SchedulerConfig {
                    lat_guard_us: cli.lat_budget_us,
                    ..Default::default()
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
                    train_enabled: train,
                    lat_budget_us: cli.lat_budget_us,
                    weights_path,
                    initial_weights,
                },
                attach_err,
            )
        }

        Commands::Run {
            train,
            eval_ms,
            perf_min,
        } => {
            let mut tel = TelemetryReader::new();
            let nr_cpus = tel.nr_cpus();
            let initial_weights = load_or_prior_weights(&weights_path);
            let cfg = SchedulerConfig {
                perf_min,
                lat_guard_us: cli.lat_budget_us,
                ..Default::default()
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
                "wattdog attached to sched_ext ({nr_cpus} CPUs | Q10 8->12->2 in-kernel NN | budget={}µs)",
                cli.lat_budget_us
            );
            println!("Press Ctrl+C to cleanly detach and restore stock Linux scheduler.\n");

            let mut cma = OnlineCmaEs::new(initial_weights, cli.lat_budget_us as f64, 0x5744_4F47);
            let _ = tel.sample();
            let _ = sched.read_stats_delta();

            while running.load(Ordering::SeqCst) {
                if sched.exited() {
                    sched.report_exit()?;
                    break;
                }
                thread::sleep(Duration::from_millis(eval_ms.max(400)));
                let hw = tel.sample();
                let ks = sched.read_stats_delta();
                let watts = hw.primary_watts.unwrap_or(0.0);

                if train && hw.primary_watts.is_some() {
                    let (next_w, _, rejected) = cma.report_and_next(EvalMetrics {
                        avg_watts: watts,
                        p99_lat_us: ks.p99_lat_us,
                        guard_trips: ks.lat_guard_trips,
                        c3_pct: hw.deepest_cstate_pct,
                    });
                    let swap_target = if rejected { &cma.best_weights } else { &next_w };
                    sched.hot_swap_weights(swap_target, cma.generation)?;
                }

                println!(
                    "gen={:<3} W={:5.2} ({})  deepC={:4.1}%  perf={:4.0}/1024  pack={:4.1}%  p50={:4.0}µs  p99={:5.0}µs  guard={}",
                    cma.generation,
                    watts,
                    hw.primary_source,
                    hw.deepest_cstate_pct,
                    ks.avg_perf,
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

        Commands::Diagnose => {
            let mut tel = TelemetryReader::new();
            let _ = tel.sample();
            thread::sleep(Duration::from_millis(600));
            let hw = tel.sample();
            let tweaks = audit_hardware();

            println!("=== wattdog hardware power diagnosis ===");
            println!(
                "CPUs: {} | Avg Freq: {:.0} MHz | Governor: {} | EPP: {}",
                tel.nr_cpus(),
                hw.avg_freq_mhz,
                hw.governor,
                hw.epp
            );
            if let Some(w) = hw.primary_watts {
                println!("Power Draw: {:.2} W ({})", w, hw.primary_source);
            } else {
                println!("Power Draw: unavailable (run with sudo for RAPL MSR/powercap)");
            }
            if let Some(b) = &hw.battery {
                println!(
                    "Battery: {}% ({}){}",
                    b.capacity_pct,
                    b.status,
                    b.power_w
                        .map(|w| format!(" · {:.2} W", w))
                        .unwrap_or_default()
                );
            }

            println!("\nCPU C-States (C0 active: {:.1}%):", hw.c0_active_pct);
            for cs in &hw.cstates {
                println!("  {:<8} {:5.1}%", cs.name, cs.pct);
            }

            let bad: Vec<_> = tweaks.iter().filter(|t| t.safe && !t.is_optimal).collect();
            let hid_protected = tweaks.iter().filter(|t| !t.safe).count();
            println!(
                "\nHardware Sysfs Audit: {} safe tweaks available ({} HID input devices protected)",
                bad.len(),
                hid_protected
            );
            for tw in bad.iter().take(12) {
                println!("  [TUNE] {:<42} {} -> {}", tw.label, tw.current, tw.target);
            }
            if bad.len() > 12 {
                println!("  ... and {} more (`wattdog optimize` for full list)", bad.len() - 12);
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
                let _ = tel.sample();
                let t0 = Instant::now();
                let mut base_sum = 0.0;
                let mut base_n = 0;
                while t0.elapsed() < Duration::from_secs(3) {
                    thread::sleep(Duration::from_millis(500));
                    if let Some(w) = tel.sample().primary_watts {
                        base_sum += w;
                        base_n += 1;
                    }
                }
                let base_w = if base_n > 0 { base_sum / base_n as f64 } else { 0.0 };

                let (applied, notes) = apply_safe_tweaks(&snap)?;
                println!("Applied {applied} safe hardware tweaks (snapshot: {})", snap.display());
                for note in notes {
                    eprintln!("  note: {note}");
                }

                println!("Measuring post-optimization power (3s)...");
                thread::sleep(Duration::from_millis(500));
                let _ = tel.sample();
                let t1 = Instant::now();
                let mut after_sum = 0.0;
                let mut after_n = 0;
                while t1.elapsed() < Duration::from_secs(3) {
                    thread::sleep(Duration::from_millis(500));
                    if let Some(w) = tel.sample().primary_watts {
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

            // Default: print full audit table
            let tweaks = audit_hardware();
            println!("{:<10} {:<44} {:<16} {:<16}", "STATUS", "KNOB", "CURRENT", "TARGET");
            println!("{}", "-".repeat(88));
            for tw in tweaks {
                let status = if !tw.safe {
                    "HID-SAFE"
                } else if tw.is_optimal {
                    "GOOD"
                } else {
                    "TUNE"
                };
                println!(
                    "{:<10} {:<44} {:<16} {:<16}",
                    status, tw.label, tw.current, tw.target
                );
            }
            println!("\nRun `sudo wattdog optimize --apply` or `--verify` to apply safely.");
            Ok(())
        }

        Commands::Bench {
            duration,
            warmup,
            markdown,
        } => {
            let initial_weights = load_or_prior_weights(&weights_path);
            bench::run_benchmark(duration, warmup, cli.lat_budget_us, initial_weights, markdown)
        }

        Commands::ExportSystemd => {
            print!("{}", generate_systemd_export());
            Ok(())
        }
    }
}
