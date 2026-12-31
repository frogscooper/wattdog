mod battery;
mod bench;
mod bpf_intf;
mod bpf_skel;
mod config;
mod dvfs;
mod install;
mod nn;
mod optimize;
mod scheduler;
mod telemetry;
mod tui;

use anyhow::{Result, bail};
use clap::{Parser, Subcommand};
use libbpf_rs::OpenObject;
use serde::Serialize;
use std::mem::MaybeUninit;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use crate::battery::{print_battery_report, set_battery_limit};
use crate::bench::{BenchOptions, run_benchmark, run_silicon_trainer};
use crate::config::{AppPolicySync, ThermalPolicy, WattdogConfig, default_config_path};
use crate::dvfs::DynamicDvfsController;
use crate::install::{install_wattdog, uninstall_wattdog};
use crate::nn::{
    EvalMetrics, HIDDEN_NAMES, NN_HIDDEN, NN_IN, NN_OUT, NN_PAIRS, NN_PARAM_COUNT, NnWeights,
    PowerProfile, RegimeCmaBank, canonical_scenarios,
};
use crate::optimize::{
    HardwareTweak, OptimizeMode, apply_safe_tweaks_for_mode, audit_hardware_for_mode,
    boot_cmdline_tips, default_snapshot_path, generate_systemd_export, park_smt_siblings,
    restore_snapshot,
};
use crate::scheduler::{SchedulerConfig, WattdogScheduler};
use crate::telemetry::{HardwareSnapshot, TelemetryReader, read_trimmed, resolve_config_dir};
use crate::tui::{TuiOptions, run_tui};

#[derive(Parser)]
#[command(
    name = "wattdog",
    version,
    about = "In-kernel sched_ext eBPF Recurrent SwiGLU-Q10 neural network + hardware power profiler & optimizer"
)]
struct Cli {
    /// Path to saved NN weight profile JSON
    #[arg(long, global = true)]
    weights: Option<PathBuf>,

    /// Target p99 scheduling latency budget in microseconds (hard no-throttle guardrail)
    #[arg(long, global = true, default_value_t = 2000)]
    lat_budget_us: u64,

    /// Power/latency profile (defaults to config.json or `auto`)
    #[arg(long, global = true, value_enum)]
    profile: Option<PowerProfile>,

    /// Thermal / fan policy mode: `balanced` (78°C trim), `silent` (cool-lap ~62°C / 0 RPM), or `performance` (full fan cooling & max clocks)
    #[arg(long, global = true, value_enum)]
    thermal_policy: Option<ThermalPolicy>,

    /// Custom CPU temperature ceiling in °C for proportional frequency control (used in silent/balanced thermal policies)
    #[arg(long, global = true)]
    max_temp: Option<f64>,

    /// Opt-in direct microsecond in-kernel DVFS (switches amd_pstate=guided / intel_pstate=passive + schedutil; restored on exit)
    #[arg(long, global = true)]
    guided_dvfs: bool,

    /// Disable automatic >60Hz -> 60Hz internal display downshift when on battery
    #[arg(long, global = true)]
    no_auto_hz: bool,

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

    /// Rank running processes by estimated milliwatts burned & wakeup chatter (no root needed)
    Top {
        /// Number of top processes to display
        #[arg(long, default_value_t = 15)]
        limit: usize,

        /// Sampling window in milliseconds
        #[arg(long, default_value_t = 1200)]
        sample_ms: u64,
    },

    /// Demote a noisy background PID to nice +19 & SCHED_IDLE to stop C-state wakeups
    Demote {
        /// Process ID (PID) to demote
        pid: u32,
    },

    /// Restore a demoted PID back to normal priority (nice 0 & SCHED_OTHER)
    Undemote {
        /// Process ID (PID) to restore
        pid: u32,
    },

    /// Compact single-line power/battery/thermal output for status bars (Waybar, Quickshell, Polybar, eww)
    Status {
        /// Emit Waybar-compatible JSON (`{"text","tooltip","class","alt"}`)
        #[arg(long)]
        waybar: bool,

        /// Emit structured machine-readable JSON for custom bars/scripts
        #[arg(long)]
        json: bool,
    },

    /// Inspect or initialize `~/.config/wattdog/config.json` (app rules, default profile & fan policy)
    Config {
        /// Write default `~/.config/wattdog/config.json` so you can customize exempt/quarantine apps
        #[arg(long)]
        init: bool,
    },

    /// Inspect battery health, cycles, and manage vendor-agnostic charge thresholds
    Battery {
        /// Set charge stop threshold (40..100, e.g. 80 to preserve battery longevity)
        #[arg(long)]
        limit: Option<u32>,

        /// Optional charge start threshold (defaults to limit - 5)
        #[arg(long)]
        start: Option<u32>,
    },

    /// Live silicon auto-calibrator: evolves all 3 NN regimes directly on your CPU's RAPL + p99
    Train {
        /// CMA-ES generations per workload regime (7 candidates/gen)
        #[arg(long, default_value_t = 2)]
        gens: u32,
    },

    /// Inspect NN weights (saved or prior) across canonical workload regimes (no root needed)
    Inspect,

    /// Audit, safely apply, restore, or A/B verify hardware sysfs & radio power optimizations
    Optimize {
        /// Apply all safe hardware tweaks (snapshots originals first; HID & active BT protected)
        #[arg(long)]
        apply: bool,

        /// Use maximum-battery-hours Endurance targets (turbo OFF, EPP=power, EC=low-power, ABM=3, GPU=battery, idle BT off)
        #[arg(long)]
        endurance: bool,

        /// Restore original sysfs & radio values from the saved snapshot
        #[arg(long)]
        restore: bool,

        /// Measure baseline Watts & actual battery hours, apply safe tweaks, and measure post-tweak delta
        #[arg(long)]
        verify: bool,
    },

    /// One-command MAX BATTERY HOURS mode: applies all Endurance tweaks (with rollback snapshot) and measures Watt & hour gains
    Endurance {
        /// Also attach the in-kernel sched_ext NN in Endurance mode (soft core-parking + chatty quarantine)
        #[arg(long)]
        run: bool,

        /// Also offline secondary SMT sibling threads to cut per-CPU timer/RCU interrupts by ~50% (reversible via `--restore`)
        #[arg(long)]
        park_smt: bool,

        /// Skip before/after Watt verification (apply immediately)
        #[arg(long)]
        fast: bool,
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

        /// Disable DynamicDvfsController during bench for a 100% pure in-kernel NN apples-to-apples comparison (zero sysfs changes)
        #[arg(long)]
        nn_only: bool,

        /// Print GitHub-flavored Markdown table
        #[arg(long)]
        markdown: bool,

        /// Emit machine-readable JSON report
        #[arg(long)]
        json: bool,

        /// Benchmark a real-world shell command instead of the built-in 5-workload suite (e.g. "cargo build --release")
        #[arg(long)]
        cmd: Option<String>,

        /// Unmeasured setup command run before each --cmd round (e.g. "cargo clean")
        #[arg(long)]
        prepare_cmd: Option<String>,

        /// Override the baseline column label in output tables (e.g. "EEVDF + TLP" or "scx_lavd")
        #[arg(long)]
        baseline_label: Option<String>,

        /// Launch another sched_ext scheduler as the baseline during baseline rounds (e.g. "scx_lavd --autopower")
        #[arg(long)]
        baseline_scx: Option<String>,
    },

    /// Print persistent udev rules + systemd unit(s) for safe hardware tuning
    ExportSystemd {
        /// Also emit wattdog-sched.service for running the in-kernel sched_ext NN on boot
        #[arg(long)]
        with_sched: bool,

        /// Configure exported units for maximum-hours Endurance mode
        #[arg(long)]
        endurance: bool,
    },

    /// Install wattdog to /usr/local/bin + udev rules + systemd auto-tuning service(s)
    Install {
        /// Also install & enable wattdog-sched.service (in-kernel NN daemon on boot)
        #[arg(long)]
        with_sched: bool,

        /// Configure installed services for Endurance mode instead of Auto AC/Battery
        #[arg(long)]
        endurance: bool,

        /// Print planned actions without modifying system files
        #[arg(long)]
        dry_run: bool,
    },

    /// Remove installed wattdog binary, udev rules, and systemd services
    Uninstall {
        /// Also restore original hardware sysfs knobs from snapshot
        #[arg(long)]
        restore: bool,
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

fn load_or_prior_bank(path: &Path) -> ([NnWeights; 3], Option<(u32, f64)>, Option<f64>) {
    if path.exists() {
        match NnWeights::load_profile(path) {
            Ok(p) => {
                let bank = p
                    .regime_weights
                    .unwrap_or_else(|| [p.weights.clone(), p.weights.clone(), p.weights.clone()]);
                return (
                    bank,
                    Some((p.generation, p.best_loss)),
                    p.calibrated_knee_pct,
                );
            }
            Err(e) => eprintln!(
                "note: could not load {}: {e}; using {NN_IN}->{NN_HIDDEN}->{NN_OUT} energy-aware prior",
                path.display()
            ),
        }
    }
    let prior = NnWeights::energy_aware_prior();
    ([prior.clone(), prior.clone(), prior], None, None)
}

pub fn demote_pid_os(pid: u32) -> Result<()> {
    let rc1 = unsafe { libc::setpriority(libc::PRIO_PROCESS, pid as libc::id_t, 19) };
    if rc1 != 0 {
        bail!(
            "setpriority(pid={pid}, +19) failed: {}",
            std::io::Error::last_os_error()
        );
    }
    let param = libc::sched_param { sched_priority: 0 };
    let _ = unsafe { libc::sched_setscheduler(pid as libc::pid_t, libc::SCHED_IDLE, &param) };
    let _ = config::set_process_timerslack_ns(pid, config::QUARANTINE_TIMER_SLACK_NS);
    Ok(())
}

pub fn undemote_pid_os(pid: u32) -> Result<()> {
    let param = libc::sched_param { sched_priority: 0 };
    let rc_sched =
        unsafe { libc::sched_setscheduler(pid as libc::pid_t, libc::SCHED_OTHER, &param) };
    let rc_prio = unsafe { libc::setpriority(libc::PRIO_PROCESS, pid as libc::id_t, 0) };
    let _ = config::restore_process_timerslack(pid);
    if rc_sched != 0 || rc_prio != 0 {
        let err = std::io::Error::last_os_error();
        if err.raw_os_error() == Some(libc::EPERM) || err.raw_os_error() == Some(libc::EACCES) {
            bail!(
                "restoring PID {pid} from SCHED_IDLE / nice +19 requires CAP_SYS_NICE — run: sudo wattdog undemote {pid}"
            );
        }
        bail!("restoring PID {pid} failed: {err}");
    }
    Ok(())
}

fn main() -> Result<()> {
    // Restore default UNIX SIGPIPE handling so piping to `head`/`grep` exits cleanly without panic
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_DFL);
    }

    let cli = Cli::parse();
    let cfg_path = default_config_path();
    let file_cfg = WattdogConfig::load_or_default(&cfg_path);
    let profile = cli.profile.unwrap_or(file_cfg.profile);
    let thermal_policy = cli.thermal_policy.unwrap_or(file_cfg.thermal_policy);
    let max_temp_c = cli.max_temp.or(file_cfg.max_temp_c);
    let guided_dvfs = cli.guided_dvfs || file_cfg.guided_dvfs;
    let weights_path = cli.weights.unwrap_or_else(default_weights_path);
    let auto_hz = !cli.no_auto_hz && file_cfg.auto_hz;

    match cli.command.unwrap_or(Commands::Tui {
        no_train: false,
        no_sched: false,
    }) {
        Commands::Tui { no_train, no_sched } => {
            let mut tel = TelemetryReader::new();
            let nr_cpus = tel.nr_cpus();
            let (initial_bank, _, calibrated_knee_pct) = load_or_prior_bank(&weights_path);
            let probe = tel.sample_fast();
            let (pmin, pmax, lg, smin, smax) = profile.bounds(cli.lat_budget_us);
            let pwr_press = profile.power_pressure(probe.on_battery, probe.hwmon.cpu_temp_c);
            let cpu_cap = profile.active_cpu_cap(nr_cpus, probe.on_battery);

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
                    active_cpu_cap: cpu_cap,
                    quarantine_enabled: true,
                    nn_enabled: true,
                };
                match WattdogScheduler::attach(&mut open_obj, nr_cpus, &initial_bank[0], &cfg) {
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
                    profile,
                    thermal_policy,
                    max_temp_c,
                    guided_dvfs,
                    auto_hz,
                    weights_path,
                    initial_bank,
                    calibrated_knee_pct,
                    config: file_cfg,
                },
                attach_err,
            )
        }

        Commands::Run {
            no_train,
            eval_ms,
            perf_min,
        } => run_headless_scheduler(
            profile,
            thermal_policy,
            max_temp_c,
            cli.lat_budget_us,
            &weights_path,
            !no_train,
            eval_ms,
            perf_min,
            true,
            guided_dvfs,
            auto_hz,
            &file_cfg,
        ),

        Commands::Diagnose { json } => {
            let mut tel = TelemetryReader::new();
            let _ = tel.sample();
            thread::sleep(Duration::from_millis(600));
            let hw = tel.sample();
            let tweaks = audit_hardware_for_mode(OptimizeMode::Endurance);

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
            let boost_s = hw
                .boost_enabled
                .map(|b| if b { "on" } else { "off" })
                .unwrap_or("n/a");
            let abm_s = hw
                .abm_level
                .map(|l| format!("level {l}"))
                .unwrap_or_else(|| "n/a".into());
            println!(
                "Governor: {} | EPP: {} | Boost: {} | IdleGov: {} | Platform: {} | Panel ABM: {}",
                hw.governor,
                hw.epp,
                boost_s,
                hw.cpuidle_governor,
                hw.platform_profile.as_deref().unwrap_or("n/a"),
                abm_s
            );
            if let Some(sys_w) = hw.system_watts {
                let rem_s = hw
                    .projected_hours
                    .map(|h| format!(" ──► {h:.1}h remaining"))
                    .unwrap_or_default();
                let bl_s = hw
                    .backlight_pct
                    .map(|b| format!("Backlight {b:.0}%"))
                    .unwrap_or_else(|| "Backlight n/a".into());
                let wifi_s = hw
                    .wifi_power_save
                    .map(|on| format!("Wi-Fi PS {}", if on { "on" } else { "off" }))
                    .unwrap_or_else(|| "Wi-Fi n/a".into());
                println!("Whole System (BAT0): {:.2} W{rem_s}", sys_w);
                if let Some(cpu_w) = hw.rapl.package_w {
                    let cpu_pct = (cpu_w / sys_w * 100.0).clamp(0.0, 100.0);
                    println!(
                        "  ├─ CPU / SoC (RAPL pkg): {:.2} W ({:.0}%)",
                        cpu_w, cpu_pct
                    );
                    let plat_w = (sys_w - cpu_w).max(0.0);
                    let plat_pct = (plat_w / sys_w * 100.0).clamp(0.0, 100.0);
                    println!(
                        "  └─ Display / Radio / Platform: {:.2} W ({:.0}%)  [{bl_s} · ABM {abm_s} · {wifi_s}]",
                        plat_w, plat_pct
                    );
                } else {
                    println!(
                        "  └─ {bl_s} · ABM {abm_s} · {wifi_s}  (run with sudo for RAPL CPU vs Platform split)"
                    );
                }
            } else if let Some(w) = hw.primary_watts {
                let proj = hw
                    .projected_hours
                    .map(|h| format!(" · projected ~{h:.1}h battery life"))
                    .unwrap_or_default();
                println!("Power Draw: {:.2} W ({}){proj}", w, hw.primary_source);
            } else {
                println!("Power Draw: {}", hw.primary_source);
            }
            if let Some(b) = &hw.battery {
                let cap_wh = b
                    .energy_full_wh
                    .map(|wh| format!(" · {wh:.1} Wh"))
                    .unwrap_or_default();
                let health = b
                    .health_pct
                    .map(|h| format!(" ({h:.0}% health"))
                    .unwrap_or_default();
                let cycles = b
                    .cycle_count
                    .map(|c| {
                        if health.is_empty() {
                            format!(" ({c} cycles)")
                        } else {
                            format!(", {c} cycles)")
                        }
                    })
                    .unwrap_or_else(|| {
                        if health.is_empty() {
                            String::new()
                        } else {
                            ")".into()
                        }
                    });
                let eta = b
                    .remaining_hours
                    .map(|h| format!(" · {:.1}h remaining", h))
                    .unwrap_or_default();
                println!(
                    "Battery: {}% ({}){cap_wh}{health}{cycles}{eta}",
                    b.capacity_pct, b.status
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
            let protected = tweaks.iter().filter(|t| !t.safe).count();
            println!(
                "\nHardware Sysfs Audit: {} safe tweaks available ({} active HID/BT devices protected)",
                bad.len(),
                protected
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
                    "  ... and {} more (`wattdog optimize --endurance` for full list)",
                    bad.len() - 14
                );
            }

            let boot_tips = boot_cmdline_tips();
            if !boot_tips.is_empty() {
                println!("\nBoot-Time Ultra-Idle Tips:");
                for tip in boot_tips {
                    println!("  • {tip}");
                }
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

        Commands::Top { limit, sample_ms } => {
            let mut tel = TelemetryReader::new();
            let _ = tel.sample();
            thread::sleep(Duration::from_millis(sample_ms.max(300)));
            let hw = tel.sample();

            let cpu_w = hw.primary_watts.unwrap_or(5.0);
            let total_cpu_pct: f64 = hw.top_procs.iter().map(|p| p.cpu_pct).sum::<f64>().max(1.0);

            println!(
                "=== wattdog top — per-app power blame (CPU/SoC: {:.2} W {}{}) ===",
                cpu_w,
                hw.primary_source,
                hw.system_watts
                    .map(|s| format!(" · Whole System: {s:.2} W"))
                    .unwrap_or_default()
            );
            println!(
                "{:<8} {:<22} {:>9} {:>7} {:>9}  NOTE",
                "PID", "COMMAND", "EST mW", "CPU%", "WAKE/s"
            );
            println!("{}", "-".repeat(86));

            let mut scored: Vec<_> = hw
                .top_procs
                .iter()
                .map(|p| {
                    let est_mw = ((cpu_w * 1000.0) * (p.cpu_pct / total_cpu_pct)
                        + p.wakeups_per_sec * 1.2)
                        .min(cpu_w * 1000.0);
                    (p, est_mw)
                })
                .collect();
            scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

            for (p, est_mw) in scored.into_iter().take(limit) {
                let is_system_critical = is_system_critical_comm(&p.comm);
                let note = if is_system_critical {
                    "system/interactive (do not demote)".into()
                } else if p.wakeups_per_sec > 120.0 && p.cpu_pct < 12.0 {
                    format!("chatty bg poller -> `wattdog demote {}`", p.pid)
                } else if est_mw > 800.0 {
                    format!("heavy CPU consumer (`wattdog demote {}`)", p.pid)
                } else {
                    String::new()
                };
                println!(
                    "{:<8} {:<22} {:>7.0}mW {:>6.1}% {:>8.0}/s  {}",
                    p.pid,
                    truncate_str(&p.comm, 22),
                    est_mw,
                    p.cpu_pct,
                    p.wakeups_per_sec,
                    note
                );
            }
            Ok(())
        }

        Commands::Demote { pid } => {
            demote_pid_os(pid)?;
            println!(
                "Demoted PID {pid} -> nice +19 & SCHED_IDLE (restore with `wattdog undemote {pid}`)"
            );
            Ok(())
        }

        Commands::Undemote { pid } => {
            undemote_pid_os(pid)?;
            println!("Restored PID {pid} -> nice 0 & SCHED_OTHER");
            Ok(())
        }

        Commands::Status { waybar, json } => print_status(waybar, json),

        Commands::Config { init } => {
            if init {
                file_cfg.save(&cfg_path)?;
                println!("Wrote default config -> {}", cfg_path.display());
            } else {
                println!(
                    "# Effective config ({}{})\n{}",
                    cfg_path.display(),
                    if cfg_path.exists() {
                        ""
                    } else {
                        " — defaults; run `wattdog config --init` to create"
                    },
                    serde_json::to_string_pretty(&file_cfg)?
                );
            }
            Ok(())
        }

        Commands::Battery { limit, start } => {
            if let Some(lim) = limit {
                set_battery_limit(lim, start)?;
            }
            print_battery_report()
        }

        Commands::Train { gens } => {
            let (initial_bank, _, _) = load_or_prior_bank(&weights_path);
            run_silicon_trainer(
                profile,
                cli.lat_budget_us,
                guided_dvfs,
                gens,
                initial_bank,
                &weights_path,
            )
        }

        Commands::Inspect => {
            let (bank, meta, knee) = load_or_prior_bank(&weights_path);
            let weights = &bank[0];
            let (pmin, pmax, lg, smin, smax) = profile.bounds(cli.lat_budget_us);
            let nr_cpus = TelemetryReader::new().nr_cpus() as u32;

            println!(
                "=== wattdog Q10 Recurrent SwiGLU Neural Scheduler ({NN_IN} -> {NN_PAIRS}×2 Gated -> {NN_OUT} + W_skip, {NN_PARAM_COUNT} params × 3 regimes) ==="
            );
            let knee_str = knee
                .map(|k| format!(", V²·f knee {:.0}%", k * 100.0))
                .unwrap_or_default();
            match meta {
                Some((generation, loss)) => println!(
                    "Source: {} (gen {generation}, best_loss {loss:.2}{knee_str})",
                    weights_path.display()
                ),
                None => {
                    println!("Source: built-in SwiGLU energy-aware prior (no saved weights yet)")
                }
            }
            println!(
                "Profile: {} | Thermal: {} | cpuperf=[{pmin}..{pmax}] | slice=[{:.1}..{:.1}ms] | lat_guard={lg}µs\n",
                profile.label(),
                thermal_policy.label(),
                smin as f64 / 1000.0,
                smax as f64 / 1000.0
            );
            println!(
                "{:<22} | {:>9} | {:>14} | {:>7} | {:>8} | {:>7} | Top Active SwiGLU Pairs (h@gate)",
                "Scenario", "cpuperf", "Routing", "Slice", "Cluster", "Urgency"
            );
            println!("{}", "-".repeat(124));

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
                let raw_cl = (det.out[3] + 512).clamp(0, 1024) as u32;
                let mut cl_cpus = 2 + ((raw_cl * nr_cpus.saturating_sub(2) + 512) >> 10);
                if cl_cpus % 2 == 1 && cl_cpus < nr_cpus {
                    cl_cpus += 1;
                }
                cl_cpus = cl_cpus.clamp(2, nr_cpus.max(2));
                let urg = det.out[4].clamp(-1024, 1024);

                let mut active: Vec<(usize, i32)> = det
                    .hidden
                    .iter()
                    .copied()
                    .enumerate()
                    .filter(|&(_, v)| v > 40)
                    .collect();
                active.sort_by_key(|a| std::cmp::Reverse(a.1));
                let top_str: String = active
                    .iter()
                    .take(3)
                    .map(|&(idx, v)| {
                        let g_pct = (det.gates[idx] as f64 / 1024.0 * 100.0).round() as u32;
                        format!("{}({:.2}@{g_pct}%)", HIDDEN_NAMES[idx], v as f64 / 1024.0)
                    })
                    .collect::<Vec<_>>()
                    .join(", ");

                println!(
                    "{:<22} | {:>4}/1024 | {:>14} | {:>5.1}ms | {:>2}/{:<2}CPU | {:>+7} | {}",
                    name, perf, routing, slice_ms, cl_cpus, nr_cpus, urg, top_str
                );
            }
            Ok(())
        }

        Commands::Optimize {
            apply,
            endurance,
            restore,
            verify,
        } => {
            let mode = if endurance {
                OptimizeMode::Endurance
            } else {
                OptimizeMode::Balanced
            };
            let snap = default_snapshot_path();
            if restore {
                let (n, errs) = restore_snapshot(&snap)?;
                println!("Restored {n} hardware/radio knobs from {}", snap.display());
                for e in errs {
                    eprintln!("  warn: {e}");
                }
                return Ok(());
            }

            if verify {
                run_optimize_verify(&snap, mode)?;
                return Ok(());
            }

            if apply {
                let (applied, notes) = apply_safe_tweaks_for_mode(&snap, mode)?;
                println!(
                    "Applied {applied} safe {} hardware optimizations (rollback snapshot: {})",
                    if endurance { "Endurance" } else { "Balanced" },
                    snap.display()
                );
                for n in notes {
                    eprintln!("  note: {n}");
                }
                return Ok(());
            }

            let tweaks = audit_hardware_for_mode(mode);
            println!(
                "{:<10} {:<6} {:<44} {:<16} {:<16}",
                "STATUS", "CAT", "KNOB", "CURRENT", "TARGET"
            );
            println!("{}", "-".repeat(96));
            for tw in tweaks {
                let status = if !tw.safe {
                    "PROTECTED"
                } else if tw.is_optimal {
                    "GOOD"
                } else {
                    "TUNE"
                };
                println!(
                    "{:<10} {:<6} {:<44} {:<16} {:<16}",
                    status,
                    tw.category.tag(),
                    tw.label,
                    tw.current,
                    tw.target
                );
            }
            println!(
                "\nRun `sudo wattdog optimize --apply` (Balanced) or `sudo wattdog endurance` (Max Battery Hours)."
            );
            Ok(())
        }

        Commands::Endurance {
            run,
            park_smt,
            fast,
        } => {
            let snap = default_snapshot_path();
            if fast {
                let (applied, notes) = apply_safe_tweaks_for_mode(&snap, OptimizeMode::Endurance)?;
                println!(
                    "Endurance mode active: applied {applied} max-battery-hours tweaks (restore: `sudo wattdog optimize --restore`)"
                );
                for n in notes {
                    eprintln!("  note: {n}");
                }
            } else {
                run_optimize_verify(&snap, OptimizeMode::Endurance)?;
            }

            if park_smt {
                let parked = park_smt_siblings(&snap)?;
                println!(
                    "SMT hard-parking: offlined {parked} secondary sibling thread(s) (~50% fewer timer/RCU IRQs; restore via `sudo wattdog optimize --restore`)"
                );
            }

            if run {
                println!(
                    "\nLaunching in-kernel sched_ext NN in ENDURANCE mode (soft core-parking + chatty quarantine)...\n"
                );
                return run_headless_scheduler(
                    PowerProfile::Endurance,
                    thermal_policy,
                    max_temp_c,
                    cli.lat_budget_us,
                    &weights_path,
                    true,
                    1500,
                    None,
                    false,
                    guided_dvfs,
                    auto_hz,
                    &file_cfg,
                );
            }
            Ok(())
        }

        Commands::Bench {
            duration,
            warmup,
            rounds,
            cooldown,
            save_weights,
            nn_only,
            markdown,
            json,
            cmd,
            prepare_cmd,
            baseline_label,
            baseline_scx,
        } => {
            let (bank, _, calibrated_knee_pct) = load_or_prior_bank(&weights_path);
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
                profile,
                guided_dvfs,
                nn_only,
                initial_bank: bank,
                calibrated_knee_pct,
                save_weights_path: save_path,
                markdown,
                json,
                custom_cmd: cmd.as_deref(),
                prepare_cmd: prepare_cmd.as_deref(),
                baseline_label: baseline_label.as_deref(),
                baseline_scx_cmd: baseline_scx.as_deref(),
            })
        }

        Commands::ExportSystemd {
            with_sched,
            endurance,
        } => {
            print!("{}", generate_systemd_export(with_sched, endurance));
            Ok(())
        }

        Commands::Install {
            with_sched,
            endurance,
            dry_run,
        } => install_wattdog(with_sched, endurance, guided_dvfs, dry_run),

        Commands::Uninstall { restore } => uninstall_wattdog(restore),
    }
}

fn run_optimize_verify(snap: &std::path::Path, mode: OptimizeMode) -> Result<()> {
    let mut tel = TelemetryReader::new();
    let mode_name = if mode == OptimizeMode::Endurance {
        "ENDURANCE (Max Battery Hours)"
    } else {
        "Balanced"
    };
    println!("=== wattdog {mode_name} verified hardware optimization ===");
    println!("[1/3] Measuring baseline power (3s)...");
    let _ = tel.sample_fast();
    let t0 = Instant::now();
    let mut base_sum = 0.0;
    let mut base_n = 0;
    let mut base_sys_sum = 0.0;
    let mut base_sys_n = 0;
    let mut last_hw = tel.sample_fast();
    while t0.elapsed() < Duration::from_secs(3) {
        thread::sleep(Duration::from_millis(500));
        last_hw = tel.sample_fast();
        if let Some(w) = last_hw.primary_watts {
            base_sum += w;
            base_n += 1;
        }
        if let Some(sw) = last_hw.system_watts {
            base_sys_sum += sw;
            base_sys_n += 1;
        }
    }
    let base_w = if base_n > 0 {
        base_sum / base_n as f64
    } else {
        0.0
    };
    let base_sys_w = if base_sys_n > 0 {
        Some(base_sys_sum / base_sys_n as f64)
    } else {
        None
    };
    let cap_wh = last_hw
        .battery
        .as_ref()
        .and_then(|b| b.energy_now_wh.or(b.energy_full_wh))
        .unwrap_or(50.0);

    println!(
        "[2/3] Applying safe {mode_name} hardware tweaks (snapshot -> {})...",
        snap.display()
    );
    let (applied, notes) = apply_safe_tweaks_for_mode(snap, mode)?;
    println!("      Applied {applied} hardware/radio tweaks (HID & active BT protected).");
    for note in notes {
        eprintln!("      note: {note}");
    }

    println!("[3/3] Settling & measuring post-optimization power (3.5s)...");
    thread::sleep(Duration::from_millis(1200));
    let _ = tel.sample_fast();
    let t1 = Instant::now();
    let mut after_sum = 0.0;
    let mut after_n = 0;
    let mut after_sys_sum = 0.0;
    let mut after_sys_n = 0;
    while t1.elapsed() < Duration::from_secs(3) {
        thread::sleep(Duration::from_millis(500));
        let hw = tel.sample_fast();
        if let Some(w) = hw.primary_watts {
            after_sum += w;
            after_n += 1;
        }
        if let Some(sw) = hw.system_watts {
            after_sys_sum += sw;
            after_sys_n += 1;
        }
    }
    let after_w = if after_n > 0 {
        after_sum / after_n as f64
    } else {
        0.0
    };
    let after_sys_w = if after_sys_n > 0 {
        Some(after_sys_sum / after_sys_n as f64)
    } else {
        None
    };

    let pct = if base_w > 0.1 {
        ((after_w - base_w) / base_w) * 100.0
    } else {
        0.0
    };
    println!(
        "\nCPU/SoC Power Delta:       {base_w:.2} W -> {after_w:.2} W ({:+.2} W / {pct:+.1}%)",
        after_w - base_w
    );

    if let (Some(bs), Some(asw)) = (base_sys_w, after_sys_w) {
        let sys_pct = if bs > 0.1 {
            ((asw - bs) / bs) * 100.0
        } else {
            0.0
        };
        let b_hrs = cap_wh / bs.max(0.5);
        let a_hrs = cap_wh / asw.max(0.5);
        println!(
            "Whole-System BAT0 Delta:   {bs:.2} W -> {asw:.2} W ({:+.2} W / {sys_pct:+.1}%)",
            asw - bs
        );
        println!(
            "Actual Battery Runtime:    {b_hrs:.1} hrs -> {a_hrs:.1} hrs ({:+.1} hrs on {cap_wh:.1} Wh available)",
            a_hrs - b_hrs
        );
    } else if base_w > 0.1 && after_w > 0.1 {
        let base_hrs = cap_wh / (base_w + 3.2);
        let after_hrs = cap_wh / (after_w + 3.2);
        println!(
            "Projected Battery Runtime: ~{base_hrs:.1} hrs -> ~{after_hrs:.1} hrs ({:+.1} hrs on {cap_wh:.1} Wh pack)",
            after_hrs - base_hrs
        );
    }
    println!("Rollback anytime with:     sudo wattdog optimize --restore");
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_headless_scheduler(
    profile: PowerProfile,
    thermal_policy: ThermalPolicy,
    max_temp_c: Option<f64>,
    lat_budget_us: u64,
    weights_path: &Path,
    train: bool,
    eval_ms: u64,
    perf_min_override: Option<u32>,
    restore_dvfs_on_exit: bool,
    guided_dvfs: bool,
    auto_hz: bool,
    file_cfg: &WattdogConfig,
) -> Result<()> {
    let mut tel = TelemetryReader::new();
    let nr_cpus = tel.nr_cpus();
    let (initial_bank, _, calibrated_knee_pct) = load_or_prior_bank(weights_path);
    let probe = tel.sample_fast();
    let (base_pmin, pmax, lg, smin, smax) = profile.bounds(lat_budget_us);
    let pmin = perf_min_override.unwrap_or(base_pmin).clamp(64, pmax);
    let pwr_press = profile.power_pressure(probe.on_battery, probe.hwmon.cpu_temp_c);
    let cpu_cap = profile.active_cpu_cap(nr_cpus, probe.on_battery);

    let cfg = SchedulerConfig {
        perf_min: pmin,
        perf_max: pmax,
        lat_guard_us: lg,
        slice_min_us: smin,
        slice_max_us: smax,
        power_pressure: pwr_press,
        active_cpu_cap: cpu_cap,
        quarantine_enabled: true,
        nn_enabled: true,
    };

    let mut open_obj = MaybeUninit::<OpenObject>::uninit();
    let mut sched = WattdogScheduler::attach(&mut open_obj, nr_cpus, &initial_bank[0], &cfg)?;
    let mut app_sync = AppPolicySync::new(file_cfg);
    let _ = app_sync.sync(Some(&mut sched));

    let mut dvfs =
        DynamicDvfsController::with_options(true, restore_dvfs_on_exit, guided_dvfs, auto_hz);
    dvfs.set_calibrated_knee_pct(calibrated_knee_pct);
    dvfs.update(
        profile,
        thermal_policy,
        max_temp_c,
        probe.hwmon.cpu_temp_c,
        probe.on_battery,
        probe.battery.as_ref().map(|b| b.capacity_pct),
        256.0,
        probe.c0_active_pct,
        0,
    );

    let running = Arc::new(AtomicBool::new(true));
    let r = running.clone();
    ctrlc::set_handler(move || {
        r.store(false, Ordering::SeqCst);
    })?;

    println!(
        "wattdog attached to sched_ext ({nr_cpus} CPUs | Q10 {NN_IN}->{NN_HIDDEN}->{NN_OUT} ({NN_PARAM_COUNT}×3 regimes) | profile={} | {} | core_cap={} | dvfs={} | budget={lg}µs)",
        profile.label(),
        thermal_policy.label(),
        if cpu_cap == 0 {
            "all".into()
        } else {
            format!("{cpu_cap} CPUs")
        },
        if dvfs.status.guided_in_kernel {
            "in-kernel-guided"
        } else {
            "closed-loop-epp"
        }
    );
    println!("Press Ctrl+C to cleanly detach and restore stock Linux scheduler.\n");

    let mut bank = RegimeCmaBank::new(initial_bank, lg as f64, 0x5744_4F47);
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

        let heavy_app = app_sync.sync(Some(&mut sched));
        let eff_profile =
            if heavy_app.is_some() && matches!(profile, PowerProfile::Auto | PowerProfile::Eco) {
                if hw.on_battery {
                    PowerProfile::Balanced
                } else {
                    PowerProfile::Performance
                }
            } else {
                profile
            };

        let (epmin, epmax, elg, esmin, esmax) = eff_profile.bounds(lat_budget_us);
        let eff_pmin = perf_min_override.unwrap_or(epmin).clamp(64, epmax);
        let live_pp = eff_profile.power_pressure(hw.on_battery, hw.hwmon.cpu_temp_c);
        let live_cap = eff_profile.active_cpu_cap(nr_cpus, hw.on_battery);
        let _ = sched.update_ctrl_live(eff_pmin, epmax, elg, esmin, esmax, live_pp, live_cap);
        dvfs.update(
            eff_profile,
            thermal_policy,
            max_temp_c,
            hw.hwmon.cpu_temp_c,
            hw.on_battery,
            hw.battery.as_ref().map(|b| b.capacity_pct),
            ks.avg_perf,
            hw.c0_active_pct,
            ks.lat_guard_trips,
        );

        // Regime-aware hot-swap (prevents catastrophic forgetting across Idle / Mixed / Compute)
        if let Some(regime_w) = bank.observe_regime(hw.c0_active_pct) {
            let _ = sched.hot_swap_weights(&regime_w, bank.active().generation);
        }

        if train && hw.primary_watts.is_some() {
            let active = bank.active_mut();
            let (next_w, _, rejected) = active.report_and_next(EvalMetrics {
                avg_watts: watts,
                p99_lat_us: ks.p99_lat_us,
                guard_trips: ks.lat_guard_trips,
                c3_pct: hw.deepest_cstate_pct,
                active_util_frac: hw.c0_active_pct / 100.0,
                edp_score: None,
            });
            let swap_target = if rejected {
                &active.best_weights
            } else {
                &next_w
            };
            sched.hot_swap_weights(swap_target, active.generation)?;
        }

        let hrs_s = hw
            .projected_hours
            .map(|h| format!("~{h:4.1}h"))
            .unwrap_or_else(|| "  n/a".into());
        let sys_s = hw
            .system_watts
            .map(|sw| format!(" sys={sw:4.1}W"))
            .unwrap_or_default();
        println!(
            "[{:<10}] gen={:<2} cpu={:4.2}W{sys_s} ({}) deepC={:4.1}% cl={:4.1} pack={:4.1}% ipc={:<4} quar={:<4} p99={:4.0}µs",
            bank.active_regime.label(),
            bank.active().generation,
            watts,
            hrs_s,
            hw.deepest_cstate_pct,
            ks.avg_cluster_cap,
            ks.pack_ratio_pct,
            ks.ipc_colocated,
            ks.quarantined,
            ks.p99_lat_us,
        );
    }

    if train
        && bank.total_generations() > 0
        && let Ok(()) = bank.save_to(weights_path)
    {
        println!("\nSaved 3-regime NN weights to {}", weights_path.display());
    }
    println!("Detaching wattdog cleanly...");
    drop(dvfs);
    drop(sched);
    Ok(())
}

fn print_status(waybar: bool, json: bool) -> Result<()> {
    let mut tel = TelemetryReader::new();
    let _ = tel.sample_fast();
    thread::sleep(Duration::from_millis(300));
    let hw = tel.sample_fast();

    let scx_state = read_trimmed("/sys/kernel/sched_ext/state").unwrap_or_else(|| "off".into());
    let scx_ops = read_trimmed("/sys/kernel/sched_ext/root/ops").unwrap_or_default();
    let scx_active = scx_state == "enabled";
    let display_w = hw.system_watts.or(hw.primary_watts);

    if waybar {
        let w_s = display_w
            .map(|w| format!("{w:.1}W"))
            .unwrap_or_else(|| "—".into());
        let h_s = hw
            .projected_hours
            .map(|h| format!(" · {h:.1}h"))
            .unwrap_or_default();
        let icon = if hw.on_battery { "🔋" } else { "⚡" };
        let text = format!("{icon} {w_s}{h_s}");
        let class = if scx_active {
            "wattdog-active"
        } else if hw.epp == "power" && hw.boost_enabled == Some(false) {
            "wattdog-endurance"
        } else {
            "wattdog-idle"
        };
        let mut tip = Vec::new();
        if let Some(sw) = hw.system_watts {
            tip.push(format!("Whole System (BAT0): {sw:.2} W"));
        }
        if let Some(cw) = hw.rapl.package_w.or(hw.hwmon.soc_power_w) {
            tip.push(format!("CPU / SoC: {cw:.2} W"));
        }
        if let Some(h) = hw.projected_hours {
            tip.push(format!("Est. Runtime: {h:.1} hrs"));
        }
        if let Some(t) = hw.hwmon.cpu_temp_c {
            let fan = hw
                .hwmon
                .fan_rpm
                .map(|r| format!(" · Fan {r} RPM"))
                .unwrap_or_default();
            tip.push(format!("CPU Temp: {t:.1}°C{fan}"));
        }
        tip.push(format!(
            "Deep-C: {:.1}% · Avg Freq: {:.0} MHz",
            hw.deepest_cstate_pct, hw.avg_freq_mhz
        ));
        tip.push(format!(
            "Gov: {} · EPP: {} · Boost: {}",
            hw.governor,
            hw.epp,
            hw.boost_enabled
                .map(|b| if b { "on" } else { "off" })
                .unwrap_or("n/a")
        ));
        tip.push(format!(
            "sched_ext: {}",
            if scx_active {
                if scx_ops.is_empty() {
                    "enabled".into()
                } else {
                    format!("enabled ({scx_ops})")
                }
            } else {
                "off".into()
            }
        ));
        let payload = serde_json::json!({
            "text": text,
            "tooltip": tip.join("\n"),
            "class": class,
            "alt": if hw.on_battery { "battery" } else { "ac" }
        });
        println!("{payload}");
        return Ok(());
    }

    if json {
        let payload = serde_json::json!({
            "watts": display_w,
            "sys_watts": hw.system_watts,
            "cpu_watts": hw.rapl.package_w.or(hw.hwmon.soc_power_w),
            "platform_watts": hw.platform_watts,
            "hours_left": hw.projected_hours,
            "battery_pct": hw.battery.as_ref().map(|b| b.capacity_pct),
            "on_battery": hw.on_battery,
            "temp_c": hw.hwmon.cpu_temp_c,
            "fan_rpm": hw.hwmon.fan_rpm,
            "deep_c_pct": hw.deepest_cstate_pct,
            "avg_freq_mhz": hw.avg_freq_mhz,
            "governor": hw.governor,
            "epp": hw.epp,
            "boost": hw.boost_enabled,
            "abm_level": hw.abm_level,
            "sched_ext_active": scx_active,
            "sched_ext_ops": scx_ops,
        });
        println!("{payload}");
        return Ok(());
    }

    let w_s = display_w
        .map(|w| format!("{w:.2}W"))
        .unwrap_or_else(|| "n/a".into());
    let h_s = hw
        .projected_hours
        .map(|h| format!(" ({h:.1}h)"))
        .unwrap_or_default();
    let t_s = hw
        .hwmon
        .cpu_temp_c
        .map(|t| format!("{t:.0}°C"))
        .unwrap_or_else(|| "—".into());
    let f_s = hw
        .hwmon
        .fan_rpm
        .map(|r| format!("{r}rpm"))
        .unwrap_or_else(|| "—".into());
    println!(
        "{w_s}{h_s} | {t_s} | {f_s} | DeepC {:.0}% | {}/{} | scx:{}",
        hw.deepest_cstate_pct,
        hw.governor,
        hw.epp,
        if scx_active {
            if scx_ops.is_empty() { "on" } else { &scx_ops }
        } else {
            "off"
        }
    );
    Ok(())
}

fn ascii_bar(pct: f64, width: usize) -> String {
    let filled = ((pct / 100.0) * width as f64)
        .round()
        .clamp(0.0, width as f64) as usize;
    format!("{}{}", "█".repeat(filled), "░".repeat(width - filled))
}

fn is_system_critical_comm(comm: &str) -> bool {
    let lower = comm.to_lowercase();
    lower.starts_with("kworker")
        || lower.starts_with("ksoftirqd")
        || lower.starts_with("rcu_")
        || lower.starts_with("migration")
        || lower.starts_with("irq/")
        || lower.starts_with("kswapd")
        || lower.starts_with("watchdog")
        || matches!(
            lower.as_str(),
            "systemd"
                | "hyprland"
                | "sway"
                | "gnome-shell"
                | "kwin_wayland"
                | "kwin_x11"
                | "mutter"
                | "wayfire"
                | "river"
                | "niri"
                | "xorg"
                | "xwayland"
                | "pipewire"
                | "pipewire-pulse"
                | "wireplumber"
                | "pulseaudio"
                | "wattdog"
        )
}

fn truncate_str(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max_chars.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}
