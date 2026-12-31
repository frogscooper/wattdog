//! Reproducible interleaved A/B benchmark harness comparing Stock Linux vs Wattdog's
//! in-kernel `sched_ext` neural network across Idle, Interactive Burst, IPC Ping-Pong,
//! Fixed Compute Throughput, and Mixed BG+UI workloads.
//!
//! Measures real hardware Watts (RAPL/Battery/hwmon), Total Joules, Wall Time,
//! Energy-Delay Product (EDP = Joules * Wall Time), Deep-C %, and p99 Latency.

use anyhow::{Context, Result, bail};
use libbpf_rs::OpenObject;
use serde::Serialize;
use std::fmt::Write as _;
use std::hint::black_box;
use std::io::Read;
use std::mem::MaybeUninit;
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use crate::config::ThermalPolicy;
use crate::dvfs::DynamicDvfsController;
use crate::nn::{EvalMetrics, NnWeights, OnlineCmaEs, PowerProfile, WorkloadRegime};
use crate::scheduler::{SchedulerConfig, WattdogScheduler};
use crate::telemetry::{
    TelemetryReader, read_abm_level, read_boost_enabled, read_cpu_model, read_cpu_temp_c,
    read_kernel_release, read_trimmed, read_u64,
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SysfsState {
    pub scaling_driver: String,
    pub governor: String,
    pub epp: String,
    pub boost_enabled: Option<bool>,
    pub scaling_min_khz: Option<u64>,
    pub scaling_max_khz_range: Option<(u64, u64)>,
    pub cpuidle_governor: String,
    pub platform_profile: Option<String>,
    pub abm_level: Option<u8>,
}

impl SysfsState {
    pub fn capture_live(nr_cpus: usize) -> Self {
        let mut min_khz: Option<u64> = None;
        let mut max_lo: Option<u64> = None;
        let mut max_hi: Option<u64> = None;
        for cpu in 0..nr_cpus {
            let min_path = format!("/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_min_freq");
            if let Some(v) = read_u64(Path::new(&min_path)) {
                min_khz = Some(min_khz.map_or(v, |cur| cur.min(v)));
            }
            let max_path = format!("/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_max_freq");
            if let Some(v) = read_u64(Path::new(&max_path)) {
                max_lo = Some(max_lo.map_or(v, |cur| cur.min(v)));
                max_hi = Some(max_hi.map_or(v, |cur| cur.max(v)));
            }
        }
        Self {
            scaling_driver: read_trimmed("/sys/devices/system/cpu/cpu0/cpufreq/scaling_driver")
                .unwrap_or_else(|| "unknown".into()),
            governor: read_trimmed("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
                .unwrap_or_else(|| "unknown".into()),
            epp: read_trimmed("/sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference")
                .unwrap_or_else(|| "n/a".into()),
            boost_enabled: read_boost_enabled(),
            scaling_min_khz: min_khz,
            scaling_max_khz_range: max_lo.zip(max_hi),
            cpuidle_governor: read_trimmed("/sys/devices/system/cpu/cpuidle/current_governor")
                .unwrap_or_else(|| "unknown".into()),
            platform_profile: read_trimmed("/sys/firmware/acpi/platform_profile"),
            abm_level: read_abm_level(),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct SysfsDiff {
    pub knob: String,
    pub before: String,
    pub during: String,
    pub after: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct SysfsAudit {
    pub nn_only: bool,
    pub baseline: SysfsState,
    pub during_wattdog: SysfsState,
    pub after_wattdog: SysfsState,
    pub diffs: Vec<SysfsDiff>,
    pub unchanged_during_run: bool,
    pub restored_cleanly: bool,
}

fn fmt_opt_bool(v: Option<bool>) -> String {
    match v {
        Some(true) => "on".into(),
        Some(false) => "off".into(),
        None => "n/a".into(),
    }
}

fn fmt_opt_khz(v: Option<u64>) -> String {
    v.map(|k| format!("{} MHz", k / 1000))
        .unwrap_or_else(|| "n/a".into())
}

fn fmt_opt_khz_range(v: Option<(u64, u64)>) -> String {
    match v {
        Some((lo, hi)) if lo == hi => format!("{} MHz", lo / 1000),
        Some((lo, hi)) => format!("{}–{} MHz", lo / 1000, hi / 1000),
        None => "n/a".into(),
    }
}

fn fmt_opt_str(v: &Option<String>) -> String {
    v.clone().unwrap_or_else(|| "n/a".into())
}

fn fmt_opt_u8(v: Option<u8>) -> String {
    v.map(|n| n.to_string()).unwrap_or_else(|| "n/a".into())
}

pub fn audit_sysfs(
    nn_only: bool,
    baseline: SysfsState,
    during_wattdog: SysfsState,
    after_wattdog: SysfsState,
) -> SysfsAudit {
    let mut diffs = Vec::new();
    let mut check = |knob: &str, before: String, during: String, after: String| {
        if before != during || before != after {
            diffs.push(SysfsDiff {
                knob: knob.to_string(),
                before,
                during,
                after,
            });
        }
    };
    check(
        "scaling_driver",
        baseline.scaling_driver.clone(),
        during_wattdog.scaling_driver.clone(),
        after_wattdog.scaling_driver.clone(),
    );
    check(
        "governor",
        baseline.governor.clone(),
        during_wattdog.governor.clone(),
        after_wattdog.governor.clone(),
    );
    check(
        "epp",
        baseline.epp.clone(),
        during_wattdog.epp.clone(),
        after_wattdog.epp.clone(),
    );
    check(
        "boost",
        fmt_opt_bool(baseline.boost_enabled),
        fmt_opt_bool(during_wattdog.boost_enabled),
        fmt_opt_bool(after_wattdog.boost_enabled),
    );
    check(
        "scaling_min_freq",
        fmt_opt_khz(baseline.scaling_min_khz),
        fmt_opt_khz(during_wattdog.scaling_min_khz),
        fmt_opt_khz(after_wattdog.scaling_min_khz),
    );
    check(
        "scaling_max_freq",
        fmt_opt_khz_range(baseline.scaling_max_khz_range),
        fmt_opt_khz_range(during_wattdog.scaling_max_khz_range),
        fmt_opt_khz_range(after_wattdog.scaling_max_khz_range),
    );
    check(
        "cpuidle_governor",
        baseline.cpuidle_governor.clone(),
        during_wattdog.cpuidle_governor.clone(),
        after_wattdog.cpuidle_governor.clone(),
    );
    check(
        "platform_profile",
        fmt_opt_str(&baseline.platform_profile),
        fmt_opt_str(&during_wattdog.platform_profile),
        fmt_opt_str(&after_wattdog.platform_profile),
    );
    check(
        "abm_level",
        fmt_opt_u8(baseline.abm_level),
        fmt_opt_u8(during_wattdog.abm_level),
        fmt_opt_u8(after_wattdog.abm_level),
    );
    let unchanged_during_run = baseline == during_wattdog;
    let restored_cleanly = baseline == after_wattdog;
    SysfsAudit {
        nn_only,
        baseline,
        during_wattdog,
        after_wattdog,
        diffs,
        unchanged_during_run,
        restored_cleanly,
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct BenchEnv {
    pub cpu_model: String,
    pub kernel_release: String,
    pub nr_cpus: usize,
    pub power_state: String,
    pub power_source: String,
    pub start_temp_c: Option<f64>,
    pub end_temp_c: Option<f64>,
    pub backlight_pct: Option<f64>,
    pub wifi_power_save: Option<bool>,
    pub baseline_label: String,
    pub nn_only: bool,
    pub guided_dvfs: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct WorkloadSpread {
    pub watts_std: f64,
    pub watts_min: f64,
    pub watts_max: f64,
    pub joules_std: f64,
    pub wall_secs_std: f64,
    pub p99_lat_us_std: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct WorkloadResult {
    pub name: String,
    pub wall_secs: f64,
    pub avg_watts: f64,
    pub sys_watts: Option<f64>,
    pub joules: f64,
    pub edp: f64,
    pub c3_pct: f64,
    pub p99_lat_us: f64,
    pub peak_temp_c: Option<f64>,
    pub batt_wh_delta: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct BenchComparison {
    pub workload: String,
    pub stock: WorkloadResult,
    pub wattdog: WorkloadResult,
    pub stock_spread: Option<WorkloadSpread>,
    pub wattdog_spread: Option<WorkloadSpread>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct KernelBenchSummary {
    pub nn_inferences: u64,
    pub dispatches: u64,
    pub avg_perf: f64,
    pub avg_slice_ms: f64,
    pub avg_cluster_cap: f64,
    pub pack_ratio_pct: f64,
    pub ipc_colocated: u64,
    pub tick_skips: u64,
    pub cache_hits: u64,
    pub parked_saves: u64,
    pub quarantined: u64,
    pub guard_trips: u64,
    pub preempt_kicks: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct BenchReport {
    pub nr_cpus: usize,
    pub power_source: String,
    pub profile: PowerProfile,
    pub rounds: usize,
    pub duration_secs: u64,
    pub env: BenchEnv,
    pub sysfs_audit: SysfsAudit,
    pub comparisons: Vec<BenchComparison>,
    pub kernel: KernelBenchSummary,
}

pub struct BenchOptions<'a> {
    pub duration_secs: u64,
    pub warmup_secs: u64,
    pub rounds: usize,
    pub cooldown_secs: u64,
    pub lat_budget_us: u64,
    pub profile: PowerProfile,
    pub guided_dvfs: bool,
    pub nn_only: bool,
    pub initial_bank: [NnWeights; 3],
    pub calibrated_knee_pct: Option<f64>,
    pub save_weights_path: Option<&'a Path>,
    pub markdown: bool,
    pub json: bool,
    pub custom_cmd: Option<&'a str>,
    pub prepare_cmd: Option<&'a str>,
    pub baseline_label: Option<&'a str>,
    pub baseline_scx_cmd: Option<&'a str>,
}

struct BaselineScxGuard {
    child: Child,
    ops_name: String,
    exited: bool,
}

impl BaselineScxGuard {
    fn start(cmd: &str) -> Result<Self> {
        let child = Command::new("sh")
            .arg("-c")
            .arg(cmd)
            .process_group(0)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .with_context(|| format!("failed to launch baseline sched_ext command: {cmd}"))?;

        let mut guard = Self {
            child,
            ops_name: String::new(),
            exited: false,
        };

        let deadline = Instant::now() + Duration::from_secs(4);
        while Instant::now() < deadline {
            if let Some(status) = guard.child.try_wait()? {
                guard.exited = true;
                let mut err_buf = String::new();
                if let Some(mut se) = guard.child.stderr.take() {
                    let _ = se.read_to_string(&mut err_buf);
                }
                let detail = err_buf.trim();
                if detail.is_empty() {
                    bail!("baseline sched_ext command `{cmd}` exited early with {status}");
                }
                bail!("baseline sched_ext command `{cmd}` exited early with {status}: {detail}");
            }
            if read_trimmed("/sys/kernel/sched_ext/state").as_deref() == Some("enabled") {
                guard.ops_name = read_trimmed("/sys/kernel/sched_ext/root/ops").unwrap_or_default();
                thread::sleep(Duration::from_millis(150));
                return Ok(guard);
            }
            thread::sleep(Duration::from_millis(50));
        }

        bail!("timed out waiting 4s for baseline sched_ext command `{cmd}` to attach")
    }
}

impl Drop for BaselineScxGuard {
    fn drop(&mut self) {
        let pgid = self.child.id() as libc::pid_t;
        if !self.exited && pgid > 0 {
            unsafe {
                libc::kill(-pgid, libc::SIGTERM);
            }
        }
        let deadline = Instant::now() + Duration::from_millis(2500);
        while Instant::now() < deadline {
            if !self.exited {
                match self.child.try_wait() {
                    Ok(Some(_)) | Err(_) => self.exited = true,
                    Ok(None) => {}
                }
            }
            let scx_disabled =
                read_trimmed("/sys/kernel/sched_ext/state").as_deref() != Some("enabled");
            if self.exited && scx_disabled {
                return;
            }
            thread::sleep(Duration::from_millis(50));
        }
        if !self.exited && pgid > 0 {
            unsafe {
                libc::kill(-pgid, libc::SIGKILL);
            }
            let _ = self.child.wait();
            self.exited = true;
        }
        let wait_disable = Instant::now() + Duration::from_millis(500);
        while Instant::now() < wait_disable {
            if read_trimmed("/sys/kernel/sched_ext/state").as_deref() != Some("enabled") {
                return;
            }
            thread::sleep(Duration::from_millis(50));
        }
    }
}

fn format_baseline_ops_label(ops_name: &str) -> String {
    let ops = ops_name.trim();
    if ops.is_empty() {
        "baseline scx".to_string()
    } else if ops.starts_with("scx_") {
        ops.to_string()
    } else {
        format!("scx_{ops}")
    }
}

fn format_cmd_label(cmd: &str) -> String {
    let trimmed = cmd.trim();
    if trimmed.chars().count() <= 24 {
        trimmed.to_string()
    } else {
        let prefix: String = trimmed.chars().take(23).collect();
        format!("{prefix}…")
    }
}

pub fn run_benchmark(opts: BenchOptions<'_>) -> Result<()> {
    if read_trimmed("/sys/kernel/sched_ext/state").as_deref() == Some("enabled") {
        let ops = read_trimmed("/sys/kernel/sched_ext/root/ops")
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "unknown".into());
        bail!(
            "another sched_ext scheduler (`{ops}`) is already active; stop it first or pass `--baseline-scx <cmd>` to compare against it"
        );
    }

    let mut tel = TelemetryReader::new();
    let nr_cpus = tel.nr_cpus();
    let rounds = opts.rounds.max(1);
    let _ = tel.sample();
    thread::sleep(Duration::from_millis(250));
    let probe_hw = tel.sample();
    let power_source = if tel.has_rapl() {
        "RAPL".to_string()
    } else {
        probe_hw.primary_source.clone()
    };
    let cpu_model = read_cpu_model();
    let kernel_release = read_kernel_release();
    let power_state = if probe_hw.on_battery {
        "Battery".to_string()
    } else {
        "AC".to_string()
    };
    let baseline_sysfs = SysfsState::capture_live(nr_cpus);
    let initial_baseline_label =
        opts.baseline_label
            .map(ToString::to_string)
            .unwrap_or_else(|| {
                if opts.baseline_scx_cmd.is_some() {
                    "baseline scx".to_string()
                } else {
                    "Stock EEVDF".to_string()
                }
            });

    if !opts.json {
        println!(
            "wattdog bench — {initial_baseline_label} vs In-Kernel Recurrent SwiGLU NN (20->12×2->5+skip Q10, 669×3 params | profile={} | nn_only={} | guided_dvfs={})",
            opts.profile.label(),
            opts.nn_only,
            opts.guided_dvfs && !opts.nn_only
        );
        if let Some(cmd) = opts.custom_cmd {
            println!(
                "CPUs: {nr_cpus} ({cpu_model}) | Kernel: {kernel_release} | Power: {power_state} ({power_source}) | Workload: `{cmd}` | Rounds: {rounds}\n"
            );
        } else {
            println!(
                "CPUs: {nr_cpus} ({cpu_model}) | Kernel: {kernel_release} | Power: {power_state} ({power_source}) | Window: {}s/workload | Rounds: {rounds}\n",
                opts.duration_secs
            );
        }
    }

    let (pmin, pmax, lg, smin, smax) = opts.profile.bounds(opts.lat_budget_us);
    let pwr_press = opts
        .profile
        .power_pressure(probe_hw.on_battery, probe_hw.hwmon.cpu_temp_c);
    let cpu_cap = opts.profile.active_cpu_cap(nr_cpus, probe_hw.on_battery);

    // Optional one-time online CMA-ES warmup before interleaved A/B rounds
    let mut trained_bank = opts.initial_bank.clone();
    if opts.warmup_secs > 0 {
        if !opts.json {
            println!(
                "[warmup] Attaching Wattdog for {}s online Antithetic CMA-ES calibration...",
                opts.warmup_secs
            );
        }
        let mut open_obj = MaybeUninit::<OpenObject>::uninit();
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
        let mut sched = WattdogScheduler::attach(&mut open_obj, nr_cpus, &trained_bank[1], &cfg)?;
        let mut dvfs = DynamicDvfsController::with_options(
            !opts.nn_only,
            true,
            opts.guided_dvfs && !opts.nn_only,
            false,
        );
        dvfs.set_calibrated_knee_pct(opts.calibrated_knee_pct);
        dvfs.update(
            opts.profile,
            ThermalPolicy::Balanced,
            None,
            probe_hw.hwmon.cpu_temp_c,
            probe_hw.on_battery,
            probe_hw.battery.as_ref().map(|b| b.capacity_pct),
            320.0,
            probe_hw.c0_active_pct,
            0,
        );
        let mut cma = OnlineCmaEs::new(trained_bank[1].clone(), lg as f64, 0x5741_5454);
        let _ = sched.hot_swap_weights(&cma.current_candidate(), 0);
        let _ = sched.read_stats_delta();
        let _ = tel.sample_fast();

        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(opts.warmup_secs) {
            let _ = run_interactive_probe(Duration::from_millis(900), 2);
            let hw = tel.sample_fast();
            let ks = sched.read_stats_delta();
            let watts = hw.primary_watts.unwrap_or(10.0);
            let (next_w, _, rejected) = cma.report_and_next(EvalMetrics {
                avg_watts: watts,
                p99_lat_us: ks.p99_lat_us,
                guard_trips: ks.lat_guard_trips,
                c3_pct: hw.deepest_cstate_pct,
                active_util_frac: hw.c0_active_pct / 100.0,
                edp_score: None,
            });
            let target = if rejected { &cma.best_weights } else { &next_w };
            let _ = sched.hot_swap_weights(target, cma.generation);
            dvfs.update(
                opts.profile,
                ThermalPolicy::Balanced,
                None,
                hw.hwmon.cpu_temp_c,
                hw.on_battery,
                hw.battery.as_ref().map(|b| b.capacity_pct),
                ks.avg_perf,
                hw.c0_active_pct,
                ks.lat_guard_trips,
            );
        }
        drop(dvfs);
        trained_bank[1] = cma.best_weights.clone();
        if let Some(save_path) = opts.save_weights_path {
            let _ = trained_bank[1].save_profile_with_regimes(
                save_path,
                cma.generation,
                cma.best_loss,
                Some(trained_bank.clone()),
            );
        }
        if !opts.json {
            println!(
                "         Warmup complete (gen {}, best loss {:.2}). Detaching for clean A/B...\n",
                cma.generation, cma.best_loss
            );
        }
        drop(sched);
        if opts.cooldown_secs > 0 {
            thread::sleep(Duration::from_secs(opts.cooldown_secs));
        }
    }

    let mut stock_rounds: Vec<Vec<WorkloadResult>> = Vec::with_capacity(rounds);
    let mut wattdog_rounds: Vec<Vec<WorkloadResult>> = Vec::with_capacity(rounds);
    let mut ksummary = KernelBenchSummary::default();
    let mut perf_acc = 0.0;
    let mut slice_acc = 0.0;
    let mut cluster_acc = 0.0;
    let mut pack_acc = 0.0;
    let mut audit_during: Option<SysfsState> = None;
    let mut detected_ops_label: Option<String> = None;

    for r in 0..rounds {
        // Alternate baseline-first vs Wattdog-first across rounds to cancel thermal drift!
        let stock_first = r % 2 == 0;
        let mut run_stock = |tel: &mut TelemetryReader| -> Result<Vec<WorkloadResult>> {
            let guard = if let Some(cmd) = opts.baseline_scx_cmd {
                let g = BaselineScxGuard::start(cmd)?;
                if detected_ops_label.is_none() {
                    detected_ops_label = Some(format_baseline_ops_label(&g.ops_name));
                }
                Some(g)
            } else {
                None
            };
            let round_label = opts
                .baseline_label
                .or(detected_ops_label.as_deref())
                .unwrap_or("Stock EEVDF");
            if !opts.json {
                println!("[round {}/{}] Measuring {round_label}...", r + 1, rounds);
            }
            let res = if let Some(cmd) = opts.custom_cmd {
                Ok(vec![run_custom_cmd(
                    tel,
                    cmd,
                    opts.prepare_cmd,
                    !opts.json,
                    opts.json,
                    None,
                )?])
            } else {
                Ok(run_suite(
                    tel,
                    opts.duration_secs,
                    nr_cpus,
                    !opts.json,
                    None,
                ))
            };
            drop(guard);
            res
        };

        let mut run_wattdog = |tel: &mut TelemetryReader| -> Result<Vec<WorkloadResult>> {
            if !opts.json {
                println!(
                    "[round {}/{}] Measuring Wattdog In-Kernel NN...",
                    r + 1,
                    rounds
                );
            }
            let mut open_obj = MaybeUninit::<OpenObject>::uninit();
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
            let mut sched =
                WattdogScheduler::attach(&mut open_obj, nr_cpus, &trained_bank[0], &cfg)?;
            let mut dvfs = DynamicDvfsController::with_options(
                !opts.nn_only,
                true,
                opts.guided_dvfs && !opts.nn_only,
                false,
            );
            dvfs.set_calibrated_knee_pct(opts.calibrated_knee_pct);
            dvfs.update(
                opts.profile,
                ThermalPolicy::Balanced,
                None,
                probe_hw.hwmon.cpu_temp_c,
                probe_hw.on_battery,
                probe_hw.battery.as_ref().map(|b| b.capacity_pct),
                160.0,
                5.0,
                0,
            );
            let _ = sched.read_stats_delta();
            let mut live_ctx = LiveBenchCtx {
                sched: &mut sched,
                dvfs: &mut dvfs,
                regime_bank: &trained_bank,
                profile: opts.profile,
                on_battery: probe_hw.on_battery,
                batt_pct: probe_hw.battery.as_ref().map(|b| b.capacity_pct),
                temp_c: probe_hw.hwmon.cpu_temp_c,
                active_regime: 0,
                auto_regime: opts.custom_cmd.is_some(),
                acc_inferences: 0,
                acc_dispatches: 0,
                acc_ipc: 0,
                acc_tick_skips: 0,
                acc_cache_hits: 0,
                acc_parked: 0,
                acc_quar: 0,
                acc_guard: 0,
                acc_preempt: 0,
                perf_sum: 0.0,
                slice_sum: 0.0,
                cluster_sum: 0.0,
                pack_sum: 0.0,
                samples: 0,
            };
            let res = if let Some(cmd) = opts.custom_cmd {
                vec![run_custom_cmd(
                    tel,
                    cmd,
                    opts.prepare_cmd,
                    !opts.json,
                    opts.json,
                    Some(&mut live_ctx),
                )?]
            } else {
                run_suite(
                    tel,
                    opts.duration_secs,
                    nr_cpus,
                    !opts.json,
                    Some(&mut live_ctx),
                )
            };
            let ks = live_ctx.sched.read_stats_delta();
            live_ctx.absorb(&ks);
            let during_sysfs = SysfsState::capture_live(nr_cpus);
            if audit_during.is_none()
                || (audit_during.as_ref() == Some(&baseline_sysfs)
                    && during_sysfs != baseline_sysfs)
            {
                audit_during = Some(during_sysfs);
            }
            ksummary.nn_inferences += live_ctx.acc_inferences;
            ksummary.dispatches += live_ctx.acc_dispatches;
            ksummary.ipc_colocated += live_ctx.acc_ipc;
            ksummary.tick_skips += live_ctx.acc_tick_skips;
            ksummary.cache_hits += live_ctx.acc_cache_hits;
            ksummary.parked_saves += live_ctx.acc_parked;
            ksummary.quarantined += live_ctx.acc_quar;
            ksummary.guard_trips += live_ctx.acc_guard;
            ksummary.preempt_kicks += live_ctx.acc_preempt;
            let n = live_ctx.samples.max(1) as f64;
            perf_acc += live_ctx.perf_sum / n;
            slice_acc += live_ctx.slice_sum / n;
            cluster_acc += live_ctx.cluster_sum / n;
            pack_acc += live_ctx.pack_sum / n;
            drop(dvfs);
            drop(sched);
            Ok(res)
        };

        if stock_first {
            stock_rounds.push(run_stock(&mut tel)?);
            if opts.cooldown_secs > 0 {
                thread::sleep(Duration::from_secs(opts.cooldown_secs));
            }
            wattdog_rounds.push(run_wattdog(&mut tel)?);
        } else {
            wattdog_rounds.push(run_wattdog(&mut tel)?);
            if opts.cooldown_secs > 0 {
                thread::sleep(Duration::from_secs(opts.cooldown_secs));
            }
            stock_rounds.push(run_stock(&mut tel)?);
        }

        if r + 1 < rounds && opts.cooldown_secs > 0 {
            thread::sleep(Duration::from_secs(opts.cooldown_secs));
        }
    }

    let end_temp_c = read_cpu_temp_c();
    let after_sysfs = SysfsState::capture_live(nr_cpus);
    let sysfs_audit = audit_sysfs(
        opts.nn_only,
        baseline_sysfs.clone(),
        audit_during.unwrap_or(baseline_sysfs),
        after_sysfs,
    );
    let baseline_label = opts
        .baseline_label
        .map(ToString::to_string)
        .or(detected_ops_label)
        .unwrap_or_else(|| "Stock EEVDF".to_string());

    ksummary.avg_perf = perf_acc / rounds as f64;
    ksummary.avg_slice_ms = slice_acc / rounds as f64;
    ksummary.avg_cluster_cap = cluster_acc / rounds as f64;
    ksummary.pack_ratio_pct = pack_acc / rounds as f64;

    let stock_avg = average_rounds(&stock_rounds);
    let wattdog_avg = average_rounds(&wattdog_rounds);
    let stock_spreads = compute_spread(&stock_rounds);
    let wattdog_spreads = compute_spread(&wattdog_rounds);

    let comparisons: Vec<BenchComparison> = stock_avg
        .into_iter()
        .zip(wattdog_avg)
        .zip(stock_spreads.into_iter().zip(wattdog_spreads))
        .map(
            |((stock, wattdog), (stock_spread, wattdog_spread))| BenchComparison {
                workload: stock.name.clone(),
                stock,
                wattdog,
                stock_spread,
                wattdog_spread,
            },
        )
        .collect();

    let env = BenchEnv {
        cpu_model,
        kernel_release,
        nr_cpus,
        power_state,
        power_source: power_source.clone(),
        start_temp_c: probe_hw.hwmon.cpu_temp_c,
        end_temp_c,
        backlight_pct: probe_hw.backlight_pct,
        wifi_power_save: probe_hw.wifi_power_save,
        baseline_label,
        nn_only: opts.nn_only,
        guided_dvfs: opts.guided_dvfs && !opts.nn_only,
    };

    let report = BenchReport {
        nr_cpus,
        power_source,
        profile: opts.profile,
        rounds,
        duration_secs: opts.duration_secs,
        env,
        sysfs_audit,
        comparisons,
        kernel: ksummary,
    };

    if opts.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else if opts.markdown {
        println!();
        print_markdown(&report);
    } else {
        println!();
        print_table(&report);
    }

    Ok(())
}

fn sample_std_dev(vals: &[f64]) -> f64 {
    if vals.len() < 2 {
        return 0.0;
    }
    let n = vals.len() as f64;
    let mean = vals.iter().sum::<f64>() / n;
    let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
    var.sqrt()
}

fn average_rounds(rounds: &[Vec<WorkloadResult>]) -> Vec<WorkloadResult> {
    let n = rounds.len().max(1) as f64;
    let count = rounds.first().map(|v| v.len()).unwrap_or(0);
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let name = rounds[0][i].name.clone();
        let wall_secs = rounds.iter().map(|r| r[i].wall_secs).sum::<f64>() / n;
        let avg_watts = rounds.iter().map(|r| r[i].avg_watts).sum::<f64>() / n;
        let sys_vals: Vec<f64> = rounds.iter().filter_map(|r| r[i].sys_watts).collect();
        let sys_watts = if sys_vals.is_empty() {
            None
        } else {
            Some(sys_vals.iter().sum::<f64>() / sys_vals.len() as f64)
        };
        let joules = rounds.iter().map(|r| r[i].joules).sum::<f64>() / n;
        let edp = rounds.iter().map(|r| r[i].edp).sum::<f64>() / n;
        let c3_pct = rounds.iter().map(|r| r[i].c3_pct).sum::<f64>() / n;
        let p99_lat_us = rounds.iter().map(|r| r[i].p99_lat_us).sum::<f64>() / n;
        let peak_temp_c = rounds
            .iter()
            .filter_map(|r| r[i].peak_temp_c)
            .reduce(f64::max);
        let wh_vals: Vec<f64> = rounds.iter().filter_map(|r| r[i].batt_wh_delta).collect();
        let batt_wh_delta = if wh_vals.is_empty() {
            None
        } else {
            Some(wh_vals.iter().sum::<f64>() / wh_vals.len() as f64)
        };
        out.push(WorkloadResult {
            name,
            wall_secs,
            avg_watts,
            sys_watts,
            joules,
            edp,
            c3_pct,
            p99_lat_us,
            peak_temp_c,
            batt_wh_delta,
        });
    }
    out
}

fn compute_spread(rounds: &[Vec<WorkloadResult>]) -> Vec<Option<WorkloadSpread>> {
    let count = rounds.first().map(|v| v.len()).unwrap_or(0);
    if rounds.len() < 2 {
        return vec![None; count];
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let watts: Vec<f64> = rounds.iter().map(|r| r[i].avg_watts).collect();
        let joules: Vec<f64> = rounds.iter().map(|r| r[i].joules).collect();
        let walls: Vec<f64> = rounds.iter().map(|r| r[i].wall_secs).collect();
        let p99s: Vec<f64> = rounds.iter().map(|r| r[i].p99_lat_us).collect();
        let watts_min = watts.iter().copied().reduce(f64::min).unwrap_or(0.0);
        let watts_max = watts.iter().copied().reduce(f64::max).unwrap_or(0.0);
        out.push(Some(WorkloadSpread {
            watts_std: sample_std_dev(&watts),
            watts_min,
            watts_max,
            joules_std: sample_std_dev(&joules),
            wall_secs_std: sample_std_dev(&walls),
            p99_lat_us_std: sample_std_dev(&p99s),
        }));
    }
    out
}

struct LiveBenchCtx<'a, 'obj> {
    sched: &'a mut WattdogScheduler<'obj>,
    dvfs: &'a mut DynamicDvfsController,
    regime_bank: &'a [NnWeights; 3],
    profile: PowerProfile,
    on_battery: bool,
    batt_pct: Option<u32>,
    temp_c: Option<f64>,
    active_regime: usize,
    auto_regime: bool,
    acc_inferences: u64,
    acc_dispatches: u64,
    acc_ipc: u64,
    acc_tick_skips: u64,
    acc_cache_hits: u64,
    acc_parked: u64,
    acc_quar: u64,
    acc_guard: u64,
    acc_preempt: u64,
    perf_sum: f64,
    slice_sum: f64,
    cluster_sum: f64,
    pack_sum: f64,
    samples: u64,
}

impl<'a, 'obj> LiveBenchCtx<'a, 'obj> {
    fn activate_regime(&mut self, regime_idx: usize) {
        let idx = regime_idx.min(2);
        let w = &self.regime_bank[idx];
        let _ = self.sched.hot_swap_weights(w, idx as u32);
        self.active_regime = idx;
    }

    fn absorb(&mut self, ks: &crate::scheduler::KernelStatsDelta) {
        self.acc_inferences += ks.nn_inferences;
        self.acc_dispatches += ks.dispatches;
        self.acc_ipc += ks.ipc_colocated;
        self.acc_tick_skips += ks.tick_skips;
        self.acc_cache_hits += ks.cache_hits;
        self.acc_parked += ks.parked_saves;
        self.acc_quar += ks.quarantined;
        self.acc_guard += ks.lat_guard_trips;
        self.acc_preempt += ks.preempt_kicks;
        if ks.nn_inferences > 0 {
            self.perf_sum += ks.avg_perf;
            self.slice_sum += ks.avg_slice_ms;
            self.cluster_sum += ks.avg_cluster_cap;
            self.pack_sum += ks.pack_ratio_pct;
            self.samples += 1;
        }
    }

    fn poll_closed_loop(&mut self) {
        let ks = self.sched.read_stats_delta();
        self.absorb(&ks);
        self.temp_c = read_cpu_temp_c().or(self.temp_c);
        let active_pct = if ks.per_cpu.is_empty() {
            10.0
        } else {
            ks.per_cpu.iter().map(|c| c.util_pct).sum::<f64>() / ks.per_cpu.len() as f64
        };
        if self.auto_regime {
            let idx = WorkloadRegime::classify(active_pct).index();
            if idx != self.active_regime {
                self.activate_regime(idx);
            }
        }
        if !self.dvfs.status.active {
            return;
        }
        let eff_perf = if ks.nn_inferences > 0 {
            ks.avg_perf
        } else {
            160.0
        };
        self.dvfs.update(
            self.profile,
            ThermalPolicy::Balanced,
            None,
            self.temp_c,
            self.on_battery,
            self.batt_pct,
            eff_perf,
            active_pct,
            ks.lat_guard_trips,
        );
    }
}

struct MeasureOpts {
    verbose: bool,
    track_temp: bool,
}

fn update_peak_temp(peak_mc: &AtomicU32, temp_c: Option<f64>) {
    if let Some(t) = temp_c
        && t > 0.0
    {
        let mc = (t * 1000.0).round() as u32;
        peak_mc.fetch_max(mc, Ordering::Relaxed);
    }
}

fn run_custom_cmd(
    tel: &mut TelemetryReader,
    cmd: &str,
    prepare_cmd: Option<&str>,
    verbose: bool,
    suppress_stdout: bool,
    live: Option<&mut LiveBenchCtx<'_, '_>>,
) -> Result<WorkloadResult> {
    if let Some(prep) = prepare_cmd {
        if verbose {
            println!("  [prepare] {prep}");
        }
        let status = Command::new("sh")
            .arg("-c")
            .arg(prep)
            .stdin(Stdio::null())
            .stdout(if suppress_stdout {
                Stdio::null()
            } else {
                Stdio::inherit()
            })
            .status()
            .with_context(|| format!("failed to run --prepare-cmd: {prep}"))?;
        if !status.success() {
            bail!("--prepare-cmd `{prep}` failed with status {status}");
        }
    }

    let label = format_cmd_label(cmd);
    let opts = MeasureOpts {
        verbose,
        track_temp: true,
    };
    measure_workload_fallible(tel, &label, opts, live, || {
        let status = Command::new("sh")
            .arg("-c")
            .arg(cmd)
            .stdin(Stdio::null())
            .stdout(if suppress_stdout {
                Stdio::null()
            } else {
                Stdio::inherit()
            })
            .status()
            .with_context(|| format!("failed to run --cmd: {cmd}"))?;
        if !status.success() {
            bail!("--cmd `{cmd}` failed with status {status}");
        }
        Ok(0.0)
    })
}

fn run_suite(
    tel: &mut TelemetryReader,
    secs: u64,
    nr_cpus: usize,
    verbose: bool,
    mut live: Option<&mut LiveBenchCtx<'_, '_>>,
) -> Vec<WorkloadResult> {
    let dur = Duration::from_secs(secs.max(2));
    let mut out = Vec::new();

    // 1. Idle sit (Regime 0: IdleLight)
    if let Some(ctx) = live.as_deref_mut() {
        ctx.activate_regime(0);
    }
    out.push(measure_workload(
        tel,
        "idle",
        verbose,
        live.as_deref_mut(),
        || {
            thread::sleep(dur);
            0.0
        },
    ));

    // 2. Interactive periodic bursts (Regime 1: InteractiveMixed)
    if let Some(ctx) = live.as_deref_mut() {
        ctx.activate_regime(1);
    }
    out.push(measure_workload(
        tel,
        "interactive-burst",
        verbose,
        live.as_deref_mut(),
        || run_interactive_probe(dur, 4),
    ));

    // 3. IPC ping-pong (Regime 0: IdleLight)
    if let Some(ctx) = live.as_deref_mut() {
        ctx.activate_regime(0);
    }
    out.push(measure_workload(
        tel,
        "ipc-pingpong",
        verbose,
        live.as_deref_mut(),
        || run_ipc_pingpong(dur),
    ));

    // 4. Parallel compute throughput (Regime 2: ComputeHeavy)
    if let Some(ctx) = live.as_deref_mut() {
        ctx.activate_regime(2);
    }
    let threads = (nr_cpus / 2).clamp(2, 8);
    out.push(measure_workload(
        tel,
        "compute-fixed",
        verbose,
        live.as_deref_mut(),
        || {
            run_fixed_compute(threads, 450_000_000);
            0.0
        },
    ));

    // 5. Mixed background batch + foreground interactive latency probe (Regime 1: InteractiveMixed)
    if let Some(ctx) = live.as_deref_mut() {
        ctx.activate_regime(1);
    }
    out.push(measure_workload(tel, "mixed-bg+ui", verbose, live, || {
        let stop = Arc::new(AtomicBool::new(false));
        let mut bg = Vec::new();
        for t in 0..threads.min(4) {
            let s = stop.clone();
            bg.push(thread::spawn(move || {
                let mut acc = 0x1234_5678u64.wrapping_add(t as u64);
                while !s.load(Ordering::Relaxed) {
                    for _ in 0..50_000 {
                        acc = acc.wrapping_mul(6364136223846793005).wrapping_add(1);
                    }
                    black_box(acc);
                    thread::sleep(Duration::from_millis(2));
                }
            }));
        }
        let p99 = run_interactive_probe(dur, 2);
        stop.store(true, Ordering::Relaxed);
        for h in bg {
            let _ = h.join();
        }
        p99
    }));

    out
}

fn measure_workload<F: FnOnce() -> f64 + Send>(
    tel: &mut TelemetryReader,
    name: &str,
    verbose: bool,
    live: Option<&mut LiveBenchCtx<'_, '_>>,
    f: F,
) -> WorkloadResult {
    let opts = MeasureOpts {
        verbose,
        track_temp: false,
    };
    measure_workload_fallible(tel, name, opts, live, || Ok(f()))
        .expect("infallible workload closure failed")
}

fn measure_workload_fallible<F: FnOnce() -> Result<f64> + Send>(
    tel: &mut TelemetryReader,
    name: &str,
    opts: MeasureOpts,
    live: Option<&mut LiveBenchCtx<'_, '_>>,
    f: F,
) -> Result<WorkloadResult> {
    let start_hw = tel.sample_fast();
    let start_wh = start_hw.battery.as_ref().and_then(|b| b.energy_now_wh);
    let peak_mc = AtomicU32::new(0);
    update_peak_temp(&peak_mc, start_hw.hwmon.cpu_temp_c);

    let (p99_us, wall_secs) =
        if let Some(ctx) = live.filter(|c| c.dvfs.status.active || c.auto_regime) {
            let done = AtomicBool::new(false);
            let res: Result<(f64, f64)> = thread::scope(|s| {
                let handle = s.spawn(|| {
                    let wt0 = Instant::now();
                    let v = f();
                    let w = wt0.elapsed().as_secs_f64().max(0.05);
                    done.store(true, Ordering::Release);
                    v.map(|lat| (lat, w))
                });
                while !done.load(Ordering::Acquire) {
                    thread::sleep(Duration::from_millis(50));
                    if !done.load(Ordering::Acquire) {
                        ctx.poll_closed_loop();
                        update_peak_temp(&peak_mc, ctx.temp_c);
                    }
                }
                handle
                    .join()
                    .map_err(|_| anyhow::anyhow!("workload thread panicked"))?
            });
            res?
        } else if opts.track_temp {
            let done = AtomicBool::new(false);
            let res: Result<(f64, f64)> = thread::scope(|s| {
                let handle = s.spawn(|| {
                    let wt0 = Instant::now();
                    let v = f();
                    let w = wt0.elapsed().as_secs_f64().max(0.05);
                    done.store(true, Ordering::Release);
                    v.map(|lat| (lat, w))
                });
                while !done.load(Ordering::Acquire) {
                    thread::sleep(Duration::from_millis(250));
                    if !done.load(Ordering::Acquire) {
                        update_peak_temp(&peak_mc, read_cpu_temp_c());
                    }
                }
                handle
                    .join()
                    .map_err(|_| anyhow::anyhow!("workload thread panicked"))?
            });
            res?
        } else {
            let wt0 = Instant::now();
            let v = f()?;
            (v, wt0.elapsed().as_secs_f64().max(0.05))
        };

    // Never call tel.sample_fast() during the polling loop; take a single end sample here.
    let hw = tel.sample_fast();
    update_peak_temp(&peak_mc, hw.hwmon.cpu_temp_c);
    let peak_temp_c = match peak_mc.load(Ordering::Relaxed) {
        0 => None,
        mc => Some(mc as f64 / 1000.0),
    };
    let end_wh = hw.battery.as_ref().and_then(|b| b.energy_now_wh);
    let batt_wh_delta = match (start_wh, end_wh) {
        (Some(s), Some(e)) if s >= e => Some(s - e),
        _ => None,
    };

    let avg_watts = hw.primary_watts.unwrap_or(0.0);
    let sys_watts = hw.system_watts;
    let joules = avg_watts * wall_secs;
    let edp = joules * wall_secs;
    if opts.verbose {
        let sys_s = sys_watts
            .map(|sw| format!(" sys={sw:5.2}W"))
            .unwrap_or_default();
        let temp_s = peak_temp_c
            .map(|t| format!("  peak={t:4.1}C"))
            .unwrap_or_default();
        println!(
            "  - {:18} wall={:5.2}s  avg={:5.2}W{sys_s}  energy={:6.2}J  EDP={:6.1}  deep-C={:5.1}%  p99={:6.0}us{temp_s}",
            name, wall_secs, avg_watts, joules, edp, hw.deepest_cstate_pct, p99_us
        );
    }
    Ok(WorkloadResult {
        name: name.to_string(),
        wall_secs,
        avg_watts,
        sys_watts,
        joules,
        edp,
        c3_pct: hw.deepest_cstate_pct,
        p99_lat_us: p99_us,
        peak_temp_c,
        batt_wh_delta,
    })
}

/// Spawns `threads` interactive workers that sleep 4ms and wake up for a ~180us burst,
/// recording exact wakeup overshoot latency (us) and returning the combined p99.
fn run_interactive_probe(duration: Duration, threads: usize) -> f64 {
    let target_sleep = Duration::from_millis(4);
    let mut handles = Vec::with_capacity(threads);

    for _ in 0..threads {
        handles.push(thread::spawn(move || {
            let start = Instant::now();
            let mut overshoots_us = Vec::with_capacity(1024);
            let mut acc = 1u64;
            while start.elapsed() < duration {
                let s0 = Instant::now();
                thread::sleep(target_sleep);
                let elapsed = s0.elapsed();
                let overshoot = elapsed.saturating_sub(target_sleep).as_secs_f64() * 1_000_000.0;
                overshoots_us.push(overshoot);

                let b0 = Instant::now();
                while b0.elapsed() < Duration::from_micros(180) {
                    acc = acc
                        .wrapping_mul(2862933555777941757)
                        .wrapping_add(3037000493);
                }
                black_box(acc);
            }
            overshoots_us
        }));
    }

    let mut all = Vec::new();
    for h in handles {
        if let Ok(mut v) = h.join() {
            all.append(&mut v);
        }
    }
    percentile_f64(&mut all, 0.99)
}

/// Synchronous IPC ping-pong between two threads (mimicking compositor <-> client / PipeWire),
/// returning p99 round-trip latency in microseconds.
fn run_ipc_pingpong(duration: Duration) -> f64 {
    let (tx_a, rx_b) = mpsc::sync_channel::<Instant>(1);
    let (tx_b, rx_a) = mpsc::sync_channel::<Instant>(1);
    let stop = Arc::new(AtomicBool::new(false));
    let s2 = stop.clone();

    let pong = thread::spawn(move || {
        while !s2.load(Ordering::Relaxed) {
            match rx_b.recv_timeout(Duration::from_millis(20)) {
                Ok(ts) => {
                    let _ = tx_b.send(ts);
                }
                Err(_) => continue,
            }
        }
    });

    let start = Instant::now();
    let mut rtts_us = Vec::with_capacity(4096);
    while start.elapsed() < duration {
        let t0 = Instant::now();
        if tx_a.send(t0).is_ok()
            && let Ok(ts) = rx_a.recv_timeout(Duration::from_millis(50))
        {
            rtts_us.push(ts.elapsed().as_secs_f64() * 1_000_000.0);
        }
        thread::sleep(Duration::from_micros(400));
    }

    stop.store(true, Ordering::Relaxed);
    let _ = pong.join();
    percentile_f64(&mut rtts_us, 0.99)
}

fn percentile_f64(vals: &mut [f64], q: f64) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let idx = ((vals.len() as f64) * q).ceil() as usize;
    vals[idx.saturating_sub(1).min(vals.len() - 1)]
}

fn run_fixed_compute(threads: usize, iters_per_thread: u64) {
    let mut handles = Vec::with_capacity(threads);
    for t in 0..threads {
        handles.push(thread::spawn(move || {
            let mut x = 0x9E37_79B9_7F4A_7C15u64.wrapping_add(t as u64);
            for _ in 0..iters_per_thread {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
            }
            black_box(x);
        }));
    }
    for h in handles {
        let _ = h.join();
    }
}

fn pct_delta(base: f64, cur: f64) -> String {
    if base.abs() < 1e-6 {
        return "n/a".into();
    }
    let d = ((cur - base) / base) * 100.0;
    format!("{d:+.1}%")
}

fn format_sysfs_audit_line(audit: &SysfsAudit) -> String {
    if audit.nn_only && audit.unchanged_during_run && audit.restored_cleanly {
        return "Sysfs audit (`--nn-only`): 0 changes across governor, EPP, boost, scaling_min/max_freq, cpuidle, platform_profile, ABM (verified before & during run)".to_string();
    }
    if audit.diffs.is_empty() {
        return "Sysfs audit: 0 sysfs changes detected; restored cleanly: yes".to_string();
    }
    let changed: Vec<String> = audit
        .diffs
        .iter()
        .map(|d| format!("{}: {} → {}", d.knob, d.before, d.during))
        .collect();
    let restored = if audit.restored_cleanly { "yes" } else { "no" };
    format!(
        "Sysfs audit: {} (restored cleanly on exit: {restored})",
        changed.join(", ")
    )
}

fn format_env_summary(report: &BenchReport) -> String {
    let e = &report.env;
    let mut parts = vec![
        format!("{} ({} CPUs)", e.cpu_model, e.nr_cpus),
        format!("Linux {}", e.kernel_release),
        format!("{} ({})", e.power_state, e.power_source),
        format!("profile={}", report.profile.label()),
        format!("{} round(s) interleaved", report.rounds),
    ];
    match (e.start_temp_c, e.end_temp_c) {
        (Some(s), Some(t)) => parts.push(format!("temp {s:.0}→{t:.0}°C")),
        (Some(s), None) => parts.push(format!("start temp {s:.0}°C")),
        (None, Some(t)) => parts.push(format!("end temp {t:.0}°C")),
        (None, None) => {}
    }
    if let Some(bl) = e.backlight_pct {
        parts.push(format!("backlight {bl:.0}%"));
    }
    if let Some(wifi) = e.wifi_power_save {
        parts.push(format!("Wi-Fi PS {}", if wifi { "on" } else { "off" }));
    }
    parts.join(" · ")
}

fn format_thermal_battery_line(comparisons: &[BenchComparison]) -> Option<String> {
    let mut items = Vec::new();
    for r in comparisons {
        let mut details = Vec::new();
        if let (Some(st), Some(wt)) = (r.stock.peak_temp_c, r.wattdog.peak_temp_c) {
            details.push(format!("peak {st:.1}→{wt:.1} °C"));
        } else if let Some(wt) = r.wattdog.peak_temp_c {
            details.push(format!("peak {wt:.1} °C"));
        }
        if let (Some(sw), Some(ww)) = (r.stock.batt_wh_delta, r.wattdog.batt_wh_delta) {
            details.push(format!("{sw:.3}→{ww:.3} Wh"));
        } else if let Some(ww) = r.wattdog.batt_wh_delta {
            details.push(format!("{ww:.3} Wh"));
        }
        if !details.is_empty() {
            items.push(format!("`{}` {}", r.workload, details.join(", ")));
        }
    }
    if items.is_empty() {
        None
    } else {
        Some(items.join(" · "))
    }
}

fn print_table(report: &BenchReport) {
    println!("System: {}", format_env_summary(report));
    println!(
        "Baseline: {}  vs  Wattdog ({})\n",
        report.env.baseline_label,
        if report.env.nn_only {
            "pure NN --nn-only"
        } else {
            "closed-loop"
        }
    );
    println!(
        "{:<18} | {:>13} | {:>13} | {:>13} | {:>11} | {:>11} | {:>11}",
        "Workload", "Avg Watts", "Total Joules", "Wall Time", "EDP Δ", "Deep C %", "p99 Lat"
    );
    println!("{}", "-".repeat(108));
    for r in &report.comparisons {
        println!(
            "{:<18} | {:5.2}->{:5.2}W | {:5.1}->{:5.1}J | {:4.2}->{:4.2}s | {:>11} | {:4.1}->{:4.1}% | {:4.0}->{:4.0}us",
            r.workload,
            r.stock.avg_watts,
            r.wattdog.avg_watts,
            r.stock.joules,
            r.wattdog.joules,
            r.stock.wall_secs,
            r.wattdog.wall_secs,
            pct_delta(r.stock.edp, r.wattdog.edp),
            r.stock.c3_pct,
            r.wattdog.c3_pct,
            r.stock.p99_lat_us,
            r.wattdog.p99_lat_us,
        );
        println!(
            "{:<18} | {:>13} | {:>13} | {:>13} | {:>11} | {:>11} | {:>11}",
            "  delta",
            pct_delta(r.stock.avg_watts, r.wattdog.avg_watts),
            pct_delta(r.stock.joules, r.wattdog.joules),
            pct_delta(r.stock.wall_secs, r.wattdog.wall_secs),
            "",
            format!("{:+.1}pp", r.wattdog.c3_pct - r.stock.c3_pct),
            pct_delta(r.stock.p99_lat_us, r.wattdog.p99_lat_us),
        );
        if report.rounds >= 2
            && let (Some(ss), Some(ws)) = (&r.stock_spread, &r.wattdog_spread)
        {
            println!(
                "{:<18} | ±{:.2}/±{:.2}W  | ±{:.1}/±{:.1}J  | ±{:.2}/±{:.2}s  | {:>11} | {:>11} | ±{:.0}/±{:.0}us",
                "  spread (σ)",
                ss.watts_std,
                ws.watts_std,
                ss.joules_std,
                ws.joules_std,
                ss.wall_secs_std,
                ws.wall_secs_std,
                "",
                "",
                ss.p99_lat_us_std,
                ws.p99_lat_us_std,
            );
        }
    }
    if let Some(tb) = format_thermal_battery_line(&report.comparisons) {
        println!("\nThermals / Battery: {tb}");
    }
    println!("\n{}", format_sysfs_audit_line(&report.sysfs_audit));
    let k = &report.kernel;
    println!(
        "Kernel NN Summary: inferences={}  cache_hits={}  tick_skips={}  dispatches={}  avg_perf={:.0}/1024  avg_slice={:.2}ms  avg_cluster={:.1}CPUs  pack={:.1}%  ipc_coloc={}  parked={}  quar={}  guard={}",
        k.nn_inferences,
        k.cache_hits,
        k.tick_skips,
        k.dispatches,
        k.avg_perf,
        k.avg_slice_ms,
        k.avg_cluster_cap,
        k.pack_ratio_pct,
        k.ipc_colocated,
        k.parked_saves,
        k.quarantined,
        k.guard_trips,
    );
}

/// Dedicated live silicon auto-calibrator (`wattdog train`): evolves all 3 regimes
/// (`IdleLight`, `InteractiveMixed`, `ComputeHeavy`) directly on your exact CPU's RAPL
/// microjoules, true Compute EDP (`Joules * wall_secs`), and in-kernel latency histograms,
/// saving the winning 3-regime Residual NN weights to `weights_path`.
pub fn run_silicon_trainer(
    profile: PowerProfile,
    lat_budget_us: u64,
    guided_dvfs: bool,
    gens_per_regime: u32,
    initial_bank: [NnWeights; 3],
    weights_path: &Path,
) -> Result<()> {
    let mut tel = TelemetryReader::new();
    let nr_cpus = tel.nr_cpus();
    let probe = tel.sample_fast();
    let (pmin, pmax, lg, smin, smax) = profile.bounds(lat_budget_us);
    let pwr_press = profile.power_pressure(probe.on_battery, probe.hwmon.cpu_temp_c);
    let cpu_cap = profile.active_cpu_cap(nr_cpus, probe.on_battery);

    println!(
        "=== wattdog live silicon trainer (20->12×2 SwiGLU->5+skip Q10, 669×3 params | profile={} | guided_dvfs={guided_dvfs}) ===",
        profile.label()
    );
    println!(
        "Stage 1: fast 165-param output+skip adaptation -> Stage 2: full 669-param SwiGLU refinement (Paired-Antithetic Noise Cancellation)"
    );
    println!(
        "Calibrating 3 regimes × {gens_per_regime} gen(s) (7 candidates/gen) on RAPL + true Compute EDP + p99...\n"
    );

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
    let mut dvfs = DynamicDvfsController::with_options(false, true, guided_dvfs, false);
    if guided_dvfs {
        dvfs = DynamicDvfsController::with_options(true, true, true, false);
        dvfs.update(
            profile,
            ThermalPolicy::Balanced,
            None,
            probe.hwmon.cpu_temp_c,
            probe.on_battery,
            probe.battery.as_ref().map(|b| b.capacity_pct),
            256.0,
            10.0,
            0,
        );
    }

    let mut bank = crate::nn::RegimeCmaBank::new(initial_bank, lg as f64, 0x5452_4149);
    let eval_dur = Duration::from_millis(750);
    let threads = (nr_cpus / 2).clamp(2, 8);

    // Phase 0: ~3s Silicon V²·f Minimum-EDP Frequency Knee Sweep (auto-discovers peak
    // speed-per-Joule ceiling for this exact CPU, restored cleanly on drop).
    let mut best_knee_pct: Option<f64> = None;
    {
        let mut sweep_dvfs = DynamicDvfsController::with_options(true, true, false, false);
        let sweep_pts = [0.60f64, 0.68, 0.74, 0.82, 1.00];
        let mut results: Vec<(f64, u64, f64, f64, f64, f64)> = Vec::new();
        let mut best_edp = f64::INFINITY;
        let mut best_idx = 0usize;

        // Short warmup burst so first frequency point starts thermally/cache-consistent
        let _ = sweep_dvfs.set_calibration_freq_pct(0.70);
        run_fixed_compute(threads, 40_000_000);

        println!(
            "Silicon V²·f Knee Sweep (finding minimum-EDP speed-per-Joule ceiling on live RAPL):"
        );
        for (idx, &pct) in sweep_pts.iter().enumerate() {
            let khz = sweep_dvfs.set_calibration_freq_pct(pct);
            thread::sleep(Duration::from_millis(40));
            let _ = tel.sample_fast();
            let wt0 = Instant::now();
            run_fixed_compute(threads, 160_000_000);
            let wall = wt0.elapsed().as_secs_f64().max(0.05);
            let hw = tel.sample_fast();
            let watts = hw.primary_watts.unwrap_or(10.0);
            let joules = watts * wall;
            let edp = joules * wall;
            // Minimize true EDP (Joules * Wall Time) across sub-100% V²·f knee points
            if pct < 0.99 && edp < best_edp {
                best_edp = edp;
                best_idx = idx;
                best_knee_pct = Some(pct);
            }
            results.push((pct, khz / 1000, wall, watts, joules, edp));
        }
        for (idx, (pct, mhz, wall, watts, joules, edp)) in results.iter().enumerate() {
            let mark = if best_knee_pct.is_some() && idx == best_idx {
                "  <-- OPTIMAL KNEE"
            } else {
                ""
            };
            println!(
                "  {:3.0}% ({:4} MHz)  wall={:4.2}s  avg={:5.2}W  energy={:5.2}J  EDP={:4.2}{mark}",
                pct * 100.0,
                mhz,
                wall,
                watts,
                joules,
                edp
            );
        }
        println!();
    }

    for (r_idx, r_name) in [
        (0usize, "IDLE/LIGHT"),
        (1usize, "MIXED/UI  "),
        (2usize, "COMPUTE   "),
    ] {
        let trainer = &mut bank.trainers[r_idx];
        let total_evals = (gens_per_regime.max(1) as usize) * trainer.lambda();
        let mut init_loss = f64::INFINITY;
        let mut best_w_rep = 0.0;
        let mut best_c3_rep = 0.0;
        let mut best_cl_rep = 0.0;
        let mut best_p99_rep = 0.0;
        let mut best_edp_rep: Option<f64> = None;

        for step in 0..total_evals {
            let cand = trainer.current_candidate();
            sched.hot_swap_weights(&cand, trainer.generation)?;
            let _ = tel.sample_fast();
            let _ = sched.read_stats_delta();

            let wt0 = Instant::now();
            // Run representative silicon probe for this exact regime
            let user_p99 = match r_idx {
                0 => {
                    // Composite Idle + Sync IPC probe so Regime 0 optimizes BOTH deep-C3 idle AND fast IPC!
                    thread::sleep(Duration::from_millis(350));
                    run_ipc_pingpong(Duration::from_millis(450))
                }
                1 => {
                    let stop = Arc::new(AtomicBool::new(false));
                    let mut bg = Vec::new();
                    for t in 0..threads.min(4) {
                        let s = stop.clone();
                        bg.push(thread::spawn(move || {
                            let mut acc = 0x1234_5678u64.wrapping_add(t as u64);
                            while !s.load(Ordering::Relaxed) {
                                for _ in 0..50_000 {
                                    acc = acc.wrapping_mul(6364136223846793005).wrapping_add(1);
                                }
                                black_box(acc);
                                thread::sleep(Duration::from_millis(2));
                            }
                        }));
                    }
                    let p99 = run_interactive_probe(eval_dur, 2);
                    stop.store(true, Ordering::Relaxed);
                    for h in bg {
                        let _ = h.join();
                    }
                    p99
                }
                _ => {
                    run_fixed_compute(threads, 160_000_000);
                    0.0
                }
            };
            let wall_secs = wt0.elapsed().as_secs_f64().max(0.05);

            let hw = tel.sample_fast();
            let ks = sched.read_stats_delta();
            let watts = hw.primary_watts.unwrap_or(5.0);
            let joules = watts * wall_secs;
            let edp = if r_idx == 2 {
                Some(joules * wall_secs)
            } else {
                None
            };
            let eff_p99 = if user_p99 > 0.0 {
                user_p99.max(ks.p99_lat_us)
            } else {
                ks.p99_lat_us
            };
            let m = EvalMetrics {
                avg_watts: watts,
                p99_lat_us: eff_p99,
                guard_trips: ks.lat_guard_trips,
                c3_pct: hw.deepest_cstate_pct,
                active_util_frac: hw.c0_active_pct / 100.0,
                edp_score: edp,
            };
            let (loss, _) = trainer.compute_loss(m);
            if step == 0 {
                init_loss = loss;
            }
            if loss <= trainer.best_loss || step == 0 {
                best_w_rep = watts;
                best_c3_rep = hw.deepest_cstate_pct;
                best_cl_rep = ks.avg_cluster_cap;
                best_p99_rep = eff_p99;
                best_edp_rep = edp;
            }
            let (_, gen_done, _) = trainer.report_and_next(m);
            if gen_done || step + 1 == total_evals {
                let extra = best_edp_rep
                    .map(|e| format!("  EDP={e:5.2}"))
                    .unwrap_or_default();
                println!(
                    "  [{r_name}] gen={:<2}  W={:5.2}W  deepC={:4.1}%  cluster={:4.1}CPUs  p99={:4.0}µs{extra}  (prior {:.2} -> best {:.2})",
                    trainer.generation,
                    best_w_rep,
                    best_c3_rep,
                    best_cl_rep,
                    best_p99_rep,
                    init_loss,
                    trainer.best_loss,
                );
            }
        }
    }

    drop(dvfs);
    drop(sched);

    bank.save_to_with_knee(weights_path, best_knee_pct)?;
    let knee_note = best_knee_pct
        .map(|k| format!(" + calibrated V²·f knee {:.0}%", k * 100.0))
        .unwrap_or_default();
    println!(
        "\nSaved silicon-calibrated 3-regime Recurrent SwiGLU NN weights (20->12×2->5+skip Q10{knee_note}) -> {}",
        weights_path.display()
    );
    Ok(())
}

fn format_watts_cell(avg_watts: f64, rounds: usize, spread: Option<&WorkloadSpread>) -> String {
    if rounds >= 2
        && let Some(s) = spread
    {
        format!("{avg_watts:.2} ± {:.2} W", s.watts_std)
    } else {
        format!("{avg_watts:.2} W")
    }
}

pub fn format_markdown(report: &BenchReport) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "> **System:** {}\n", format_env_summary(report));
    let _ = writeln!(
        out,
        "| Workload | {} W | Wattdog W | Energy Δ | Wall Time Δ | EDP Δ | Deep-C Δ | p99 Latency |",
        report.env.baseline_label
    );
    let _ = writeln!(out, "|---|---:|---:|---:|---:|---:|---:|---:|");
    for r in &report.comparisons {
        let base_w = format_watts_cell(r.stock.avg_watts, report.rounds, r.stock_spread.as_ref());
        let wd_w = format_watts_cell(
            r.wattdog.avg_watts,
            report.rounds,
            r.wattdog_spread.as_ref(),
        );
        let _ = writeln!(
            out,
            "| `{}` | {} | {} | {} | {} | {} | {:+.1} pp | {:.0} → {:.0} µs |",
            r.workload,
            base_w,
            wd_w,
            pct_delta(r.stock.joules, r.wattdog.joules),
            pct_delta(r.stock.wall_secs, r.wattdog.wall_secs),
            pct_delta(r.stock.edp, r.wattdog.edp),
            r.wattdog.c3_pct - r.stock.c3_pct,
            r.stock.p99_lat_us,
            r.wattdog.p99_lat_us,
        );
    }
    let _ = writeln!(out);
    if let Some(tb) = format_thermal_battery_line(&report.comparisons) {
        let _ = writeln!(out, "> **Thermals / Battery:** {tb}");
    }
    let audit_line = format_sysfs_audit_line(&report.sysfs_audit);
    let audit_md = if let Some(rest) = audit_line.strip_prefix("Sysfs audit (`--nn-only`): ") {
        format!("**Sysfs audit (`--nn-only`):** {rest}")
    } else if let Some(rest) = audit_line.strip_prefix("Sysfs audit: ") {
        format!("**Sysfs audit:** {rest}")
    } else {
        audit_line
    };
    let _ = writeln!(out, "> {audit_md}");
    let k = &report.kernel;
    let _ = write!(
        out,
        "> Kernel NN: `inferences={}` · `cache_hits={}` · `tick_skips={}` · `ipc_coloc={}` · `parked={}` · `quar={}` · `guard={}` · `avg_cluster={:.1} CPUs`",
        k.nn_inferences,
        k.cache_hits,
        k.tick_skips,
        k.ipc_colocated,
        k.parked_saves,
        k.quarantined,
        k.guard_trips,
        k.avg_cluster_cap,
    );
    out
}

fn print_markdown(report: &BenchReport) {
    println!("{}", format_markdown(report));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_result(
        name: &str,
        wall_secs: f64,
        avg_watts: f64,
        p99_lat_us: f64,
        peak_temp_c: Option<f64>,
    ) -> WorkloadResult {
        let joules = avg_watts * wall_secs;
        WorkloadResult {
            name: name.to_string(),
            wall_secs,
            avg_watts,
            sys_watts: None,
            joules,
            edp: joules * wall_secs,
            c3_pct: 50.0,
            p99_lat_us,
            peak_temp_c,
            batt_wh_delta: None,
        }
    }

    fn mk_sysfs() -> SysfsState {
        SysfsState {
            scaling_driver: "amd-pstate-epp".into(),
            governor: "powersave".into(),
            epp: "balance_performance".into(),
            boost_enabled: Some(true),
            scaling_min_khz: Some(400_000),
            scaling_max_khz_range: Some((4_500_000, 4_500_000)),
            cpuidle_governor: "teo".into(),
            platform_profile: Some("balanced".into()),
            abm_level: Some(0),
        }
    }

    #[test]
    fn average_rounds_and_spread_stats() {
        let one = vec![vec![mk_result("idle", 4.0, 5.0, 100.0, Some(52.0))]];
        assert!(compute_spread(&one)[0].is_none());

        let two = vec![
            vec![mk_result("idle", 4.0, 4.0, 100.0, Some(51.0))],
            vec![mk_result("idle", 4.0, 6.0, 140.0, Some(55.5))],
        ];
        let avg2 = average_rounds(&two);
        let spreads2 = compute_spread(&two);
        let spread2 = spreads2[0].as_ref().unwrap();
        assert!((avg2[0].avg_watts - 5.0).abs() < 1e-9);
        assert!((avg2[0].peak_temp_c.unwrap() - 55.5).abs() < 1e-9);
        assert!((spread2.watts_std - 2.0_f64.sqrt()).abs() < 1e-9);
        assert!((spread2.watts_min - 4.0).abs() < 1e-9);
        assert!((spread2.watts_max - 6.0).abs() < 1e-9);

        let three = vec![
            vec![mk_result("compute", 1.0, 10.0, 50.0, Some(60.0))],
            vec![mk_result("compute", 2.0, 12.0, 70.0, Some(67.0))],
            vec![mk_result("compute", 3.0, 14.0, 90.0, Some(64.0))],
        ];
        let avg3 = average_rounds(&three);
        let spreads3 = compute_spread(&three);
        let spread3 = spreads3[0].as_ref().unwrap();
        assert!((avg3[0].avg_watts - 12.0).abs() < 1e-9);
        assert!((avg3[0].wall_secs - 2.0).abs() < 1e-9);
        assert!((avg3[0].peak_temp_c.unwrap() - 67.0).abs() < 1e-9);
        assert!((spread3.watts_std - 2.0).abs() < 1e-9);
        assert!((spread3.wall_secs_std - 1.0).abs() < 1e-9);
        assert!((spread3.p99_lat_us_std - 20.0).abs() < 1e-9);
        assert!((spread3.watts_min - 10.0).abs() < 1e-9);
        assert!((spread3.watts_max - 14.0).abs() < 1e-9);
    }

    #[test]
    fn sysfs_audit_nn_only_and_closed_loop() {
        let base = mk_sysfs();
        let clean = audit_sysfs(true, base.clone(), base.clone(), base.clone());
        assert!(clean.unchanged_during_run);
        assert!(clean.restored_cleanly);
        assert!(clean.diffs.is_empty());

        let mut during = base.clone();
        during.epp = "power".into();
        during.scaling_max_khz_range = Some((3_600_000, 4_500_000));
        let restored = audit_sysfs(false, base.clone(), during.clone(), base.clone());
        assert!(!restored.unchanged_during_run);
        assert!(restored.restored_cleanly);
        assert_eq!(restored.diffs.len(), 2);
        assert_eq!(restored.diffs[0].knob, "epp");
        assert_eq!(restored.diffs[1].knob, "scaling_max_freq");
        assert_eq!(restored.diffs[1].during, "3600–4500 MHz");

        let un_restored = audit_sysfs(false, base, during.clone(), during);
        assert!(!un_restored.unchanged_during_run);
        assert!(!un_restored.restored_cleanly);
        assert_eq!(un_restored.diffs.len(), 2);
    }

    #[test]
    fn markdown_report_renders_variance_baseline_and_sysfs_audit() {
        let base_sysfs = mk_sysfs();
        let report = BenchReport {
            nr_cpus: 16,
            power_source: "RAPL".into(),
            profile: PowerProfile::Endurance,
            rounds: 2,
            duration_secs: 4,
            env: BenchEnv {
                cpu_model: "AMD Ryzen 7 PRO 5850U".into(),
                kernel_release: "7.2.0".into(),
                nr_cpus: 16,
                power_state: "Battery".into(),
                power_source: "RAPL".into(),
                start_temp_c: Some(44.0),
                end_temp_c: Some(48.0),
                backlight_pct: Some(50.0),
                wifi_power_save: Some(true),
                baseline_label: "scx_lavd".into(),
                nn_only: true,
                guided_dvfs: false,
            },
            sysfs_audit: audit_sysfs(true, base_sysfs.clone(), base_sysfs.clone(), base_sysfs),
            comparisons: vec![BenchComparison {
                workload: "ipc-pingpong".into(),
                stock: mk_result("ipc-pingpong", 4.0, 3.50, 160.0, Some(49.0)),
                wattdog: mk_result("ipc-pingpong", 4.0, 3.10, 96.0, Some(46.0)),
                stock_spread: Some(WorkloadSpread {
                    watts_std: 0.12,
                    watts_min: 3.41,
                    watts_max: 3.59,
                    joules_std: 0.48,
                    wall_secs_std: 0.01,
                    p99_lat_us_std: 5.0,
                }),
                wattdog_spread: Some(WorkloadSpread {
                    watts_std: 0.08,
                    watts_min: 3.04,
                    watts_max: 3.16,
                    joules_std: 0.32,
                    wall_secs_std: 0.01,
                    p99_lat_us_std: 3.0,
                }),
            }],
            kernel: KernelBenchSummary::default(),
        };

        let md = format_markdown(&report);
        assert!(md.contains("scx_lavd W"), "missing baseline label: {md}");
        assert!(md.contains("±"), "missing variance spread: {md}");
        assert!(
            md.contains("Sysfs audit (`--nn-only`):"),
            "missing nn-only audit header: {md}"
        );
        assert!(
            md.contains("0 changes"),
            "missing zero-change audit claim: {md}"
        );
        assert!(
            md.contains("AMD Ryzen 7 PRO 5850U (16 CPUs) · Linux 7.2.0"),
            "missing system metadata line: {md}"
        );
    }
}
