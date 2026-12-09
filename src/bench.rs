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
use std::sync::{mpsc, Arc};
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
    pub pack_ratio_pct: f64,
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
    pub initial_weights: NnWeights,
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
            "wattdog bench — Stock Linux vs In-Kernel sched_ext NN (10->16->3 Q10 | profile={})",
            opts.profile.label()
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
    let mut trained_weights = opts.initial_weights.clone();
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
        let mut sched =
            WattdogScheduler::attach(&mut open_obj, nr_cpus, &trained_weights, &cfg)?;
        let mut dvfs = DynamicDvfsController::new(true, true);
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
        let mut cma = OnlineCmaEs::new(trained_weights.clone(), lg as f64, 0x5741_5454);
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
        trained_weights = cma.best_weights.clone();
        if let Some(save_path) = opts.save_weights_path {
            let _ = trained_weights.save_profile(save_path, cma.generation, cma.best_loss);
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
    let mut pack_acc = 0.0;

    for r in 0..rounds {
        // Alternate Stock-first vs Wattdog-first across rounds to cancel thermal drift!
        let stock_first = r % 2 == 0;
        let run_stock = |tel: &mut TelemetryReader| -> Vec<WorkloadResult> {
            if !opts.json {
                println!("[round {}/{}] Measuring Stock Linux (EEVDF)...", r + 1, rounds);
            }
            run_suite(tel, opts.duration_secs, nr_cpus, !opts.json)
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
                WattdogScheduler::attach(&mut open_obj, nr_cpus, &trained_weights, &cfg)?;
            let mut dvfs = DynamicDvfsController::new(true, true);
            dvfs.update(
                opts.profile,
                ThermalPolicy::Balanced,
                None,
                probe_hw.hwmon.cpu_temp_c,
                probe_hw.on_battery,
                probe_hw.battery.as_ref().map(|b| b.capacity_pct),
                256.0,
                10.0,
                0,
            );
            let _ = sched.read_stats_delta();
            let res = run_suite(tel, opts.duration_secs, nr_cpus, !opts.json);
            let ks = sched.read_stats_delta();
            ksummary.nn_inferences += ks.nn_inferences;
            ksummary.dispatches += ks.dispatches;
            ksummary.guard_trips += ks.lat_guard_trips;
            ksummary.preempt_kicks += ks.preempt_kicks;
            perf_acc += ks.avg_perf;
            slice_acc += ks.avg_slice_ms;
            pack_acc += ks.pack_ratio_pct;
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

fn run_suite(
    tel: &mut TelemetryReader,
    secs: u64,
    nr_cpus: usize,
    verbose: bool,
) -> Vec<WorkloadResult> {
    let dur = Duration::from_secs(secs.max(2));
    let mut out = Vec::new();

    // 1. Idle sit
    out.push(measure_workload(tel, "idle", verbose, || {
        thread::sleep(dur);
        0.0
    }));

    // 2. Interactive periodic bursts (timer/wakeup scheduling jitter p99)
    out.push(measure_workload(tel, "interactive-burst", verbose, || {
        run_interactive_probe(dur, 4)
    }));

    // 3. IPC ping-pong (synchronous wakeup chain under light background load)
    out.push(measure_workload(tel, "ipc-pingpong", verbose, || {
        run_ipc_pingpong(dur)
    }));

    // 4. Parallel compute throughput (fixed work -> real wall time, Joules & EDP!)
    let threads = (nr_cpus / 2).clamp(2, 8);
    out.push(measure_workload(tel, "compute-fixed", verbose, || {
        run_fixed_compute(threads, 450_000_000);
        0.0
    }));

    // 5. Mixed background batch + foreground interactive latency probe
    out.push(measure_workload(tel, "mixed-bg+ui", verbose, || {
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

fn measure_workload<F: FnOnce() -> f64>(
    tel: &mut TelemetryReader,
    name: &'static str,
    verbose: bool,
    f: F,
) -> WorkloadResult {
    let _ = tel.sample_fast();
    let t0 = Instant::now();
    let p99_us = f();
    let wall_secs = t0.elapsed().as_secs_f64().max(0.05);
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
                    acc = acc.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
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
        if tx_a.send(t0).is_ok() {
            if let Ok(ts) = rx_a.recv_timeout(Duration::from_millis(50)) {
                rtts_us.push(ts.elapsed().as_secs_f64() * 1_000_000.0);
            }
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
        "\nKernel NN Summary: inferences={}  dispatches={}  avg_perf={:.0}/1024  avg_slice={:.2}ms  pack={:.1}%  guard_trips={}  kicks={}",
        k.nn_inferences,
        k.dispatches,
        k.avg_perf,
        k.avg_slice_ms,
        k.pack_ratio_pct,
        k.guard_trips,
        k.preempt_kicks
    );
}

fn print_markdown(report: &BenchReport) {
    println!("| Workload | Stock W | Wattdog W | Energy Δ | Wall Time Δ | EDP Δ | Deep-C Δ | p99 Latency |");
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
}
