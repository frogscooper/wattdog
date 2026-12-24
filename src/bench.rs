//! Reproducible interleaved A/B benchmark harness comparing Stock Linux vs Wattdog's
//! in-kernel `sched_ext` neural network across Idle, Interactive Burst, IPC Ping-Pong,
//! Fixed Compute Throughput, and Mixed BG+UI workloads.
//!
//! Measures real hardware Watts (RAPL/Battery/hwmon), Total Joules, Wall Time,
//! Energy-Delay Product (EDP = Joules * Wall Time), Deep-C %, and p99 Latency.

use anyhow::Result;
use libbpf_rs::OpenObject;
use serde::Serialize;
use std::hint::black_box;
use std::mem::MaybeUninit;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use crate::config::ThermalPolicy;
use crate::dvfs::DynamicDvfsController;
use crate::nn::{EvalMetrics, NnWeights, OnlineCmaEs, PowerProfile};
use crate::scheduler::{SchedulerConfig, WattdogScheduler};
use crate::telemetry::TelemetryReader;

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
}

#[derive(Debug, Clone, Serialize)]
pub struct BenchComparison {
    pub workload: String,
    pub stock: WorkloadResult,
    pub wattdog: WorkloadResult,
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
}

pub fn run_benchmark(opts: BenchOptions<'_>) -> Result<()> {
    let mut tel = TelemetryReader::new();
    let nr_cpus = tel.nr_cpus();
    let rounds = opts.rounds.max(1);
    let _ = tel.sample_fast();
    thread::sleep(Duration::from_millis(250));
    let probe_hw = tel.sample_fast();
    let power_source = if tel.has_rapl() {
        "RAPL".to_string()
    } else {
        probe_hw.primary_source.clone()
    };

    if !opts.json {
        println!(
            "wattdog bench — Stock Linux vs In-Kernel Recurrent SwiGLU NN (20->12×2->5+skip Q10, 669×3 params | profile={} | nn_only={} | guided_dvfs={})",
            opts.profile.label(),
            opts.nn_only,
            opts.guided_dvfs && !opts.nn_only
        );
        println!(
            "CPUs: {nr_cpus} | Power: {power_source} | Window: {}s/workload | Rounds: {rounds}\n",
            opts.duration_secs
        );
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

    for r in 0..rounds {
        // Alternate Stock-first vs Wattdog-first across rounds to cancel thermal drift!
        let stock_first = r % 2 == 0;
        let run_stock = |tel: &mut TelemetryReader| -> Vec<WorkloadResult> {
            if !opts.json {
                println!(
                    "[round {}/{}] Measuring Stock Linux (EEVDF)...",
                    r + 1,
                    rounds
                );
            }
            run_suite(tel, opts.duration_secs, nr_cpus, !opts.json, None)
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
            let res = run_suite(
                tel,
                opts.duration_secs,
                nr_cpus,
                !opts.json,
                Some(&mut live_ctx),
            );
            let ks = live_ctx.sched.read_stats_delta();
            live_ctx.absorb(&ks);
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
            stock_rounds.push(run_stock(&mut tel));
            if opts.cooldown_secs > 0 {
                thread::sleep(Duration::from_secs(opts.cooldown_secs));
            }
            wattdog_rounds.push(run_wattdog(&mut tel)?);
        } else {
            wattdog_rounds.push(run_wattdog(&mut tel)?);
            if opts.cooldown_secs > 0 {
                thread::sleep(Duration::from_secs(opts.cooldown_secs));
            }
            stock_rounds.push(run_stock(&mut tel));
        }

        if r + 1 < rounds && opts.cooldown_secs > 0 {
            thread::sleep(Duration::from_secs(opts.cooldown_secs));
        }
    }

    ksummary.avg_perf = perf_acc / rounds as f64;
    ksummary.avg_slice_ms = slice_acc / rounds as f64;
    ksummary.avg_cluster_cap = cluster_acc / rounds as f64;
    ksummary.pack_ratio_pct = pack_acc / rounds as f64;

    let stock_avg = average_rounds(&stock_rounds);
    let wattdog_avg = average_rounds(&wattdog_rounds);

    let comparisons: Vec<BenchComparison> = stock_avg
        .into_iter()
        .zip(wattdog_avg)
        .map(|(stock, wattdog)| BenchComparison {
            workload: stock.name.clone(),
            stock,
            wattdog,
        })
        .collect();

    let report = BenchReport {
        nr_cpus,
        power_source,
        profile: opts.profile,
        rounds,
        duration_secs: opts.duration_secs,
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
        out.push(WorkloadResult {
            name,
            wall_secs,
            avg_watts,
            sys_watts,
            joules,
            edp,
            c3_pct,
            p99_lat_us,
        });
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
        let w = &self.regime_bank[regime_idx.min(2)];
        let _ = self.sched.hot_swap_weights(w, regime_idx as u32);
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
        let active_pct = if ks.per_cpu.is_empty() {
            10.0
        } else {
            ks.per_cpu.iter().map(|c| c.util_pct).sum::<f64>() / ks.per_cpu.len() as f64
        };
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
    name: &'static str,
    verbose: bool,
    live: Option<&mut LiveBenchCtx<'_, '_>>,
    f: F,
) -> WorkloadResult {
    let _ = tel.sample_fast();
    let (p99_us, wall_secs) = if let Some(ctx) = live.filter(|c| c.dvfs.status.active) {
        let done = AtomicBool::new(false);
        thread::scope(|s| {
            let handle = s.spawn(|| {
                let wt0 = Instant::now();
                let v = f();
                let w = wt0.elapsed().as_secs_f64().max(0.05);
                done.store(true, Ordering::Release);
                (v, w)
            });
            while !done.load(Ordering::Acquire) {
                thread::sleep(Duration::from_millis(50));
                if !done.load(Ordering::Acquire) {
                    ctx.poll_closed_loop();
                }
            }
            handle.join().unwrap_or((0.0, 0.05))
        })
    } else {
        let wt0 = Instant::now();
        let v = f();
        (v, wt0.elapsed().as_secs_f64().max(0.05))
    };
    let hw = tel.sample_fast();
    let avg_watts = hw.primary_watts.unwrap_or(0.0);
    let sys_watts = hw.system_watts;
    let joules = avg_watts * wall_secs;
    let edp = joules * wall_secs;
    if verbose {
        let sys_s = sys_watts
            .map(|sw| format!(" sys={sw:5.2}W"))
            .unwrap_or_default();
        println!(
            "  - {:18} wall={:5.2}s  avg={:5.2}W{sys_s}  energy={:6.2}J  EDP={:6.1}  deep-C={:5.1}%  p99={:6.0}us",
            name, wall_secs, avg_watts, joules, edp, hw.deepest_cstate_pct, p99_us
        );
    }
    WorkloadResult {
        name: name.to_string(),
        wall_secs,
        avg_watts,
        sys_watts,
        joules,
        edp,
        c3_pct: hw.deepest_cstate_pct,
        p99_lat_us: p99_us,
    }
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

fn print_table(report: &BenchReport) {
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
    }
    let k = &report.kernel;
    println!(
        "\nKernel NN Summary: inferences={}  cache_hits={}  tick_skips={}  dispatches={}  avg_perf={:.0}/1024  avg_slice={:.2}ms  avg_cluster={:.1}CPUs  pack={:.1}%  ipc_coloc={}  parked={}  quar={}  guard={}",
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

fn print_markdown(report: &BenchReport) {
    println!(
        "| Workload | Stock W | Wattdog W | Energy Δ | Wall Time Δ | EDP Δ | Deep-C Δ | p99 Latency |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|");
    for r in &report.comparisons {
        println!(
            "| `{}` | {:.2} W | {:.2} W | {} | {} | {} | {:+.1} pp | {:.0} → {:.0} µs |",
            r.workload,
            r.stock.avg_watts,
            r.wattdog.avg_watts,
            pct_delta(r.stock.joules, r.wattdog.joules),
            pct_delta(r.stock.wall_secs, r.wattdog.wall_secs),
            pct_delta(r.stock.edp, r.wattdog.edp),
            r.wattdog.c3_pct - r.stock.c3_pct,
            r.stock.p99_lat_us,
            r.wattdog.p99_lat_us,
        );
    }
    let k = &report.kernel;
    println!(
        "\n> Kernel NN: `inferences={}` · `cache_hits={}` · `tick_skips={}` · `ipc_coloc={}` · `parked={}` · `quar={}` · `guard={}` · `avg_cluster={:.1} CPUs`",
        k.nn_inferences,
        k.cache_hits,
        k.tick_skips,
        k.ipc_colocated,
        k.parked_saves,
        k.quarantined,
        k.guard_trips,
        k.avg_cluster_cap,
    );
}
