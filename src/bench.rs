//! Reproducible benchmark harness comparing Stock Linux vs Wattdog's in-kernel NN
//! across Idle, Interactive Burst, Compute Throughput, and Mixed workloads.
//! Measures real hardware Watts (RAPL/Battery), Total Joules, Wall Time, C3 %, and p99 Latency.

use anyhow::Result;
use libbpf_rs::OpenObject;
use std::hint::black_box;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use crate::nn::{EvalMetrics, NnWeights, OnlineCmaEs};
use crate::scheduler::{SchedulerConfig, WattdogScheduler};
use crate::telemetry::TelemetryReader;

#[derive(Debug, Clone)]
pub struct WorkloadResult {
    pub name: &'static str,
    pub wall_secs: f64,
    pub avg_watts: f64,
    pub joules: f64,
    pub c3_pct: f64,
    pub p99_lat_us: f64,
}

#[derive(Debug, Clone)]
pub struct BenchComparison {
    pub workload: &'static str,
    pub stock: WorkloadResult,
    pub wattdog: WorkloadResult,
}

pub fn run_benchmark(
    duration_secs: u64,
    warmup_secs: u64,
    lat_budget_us: u64,
    initial_weights: NnWeights,
    markdown: bool,
) -> Result<()> {
    let mut tel = TelemetryReader::new();
    let nr_cpus = tel.nr_cpus();
    let _ = tel.sample(); // prime deltas
    thread::sleep(Duration::from_millis(250));

    println!("wattdog bench — comparing Stock Linux vs In-Kernel sched_ext NN");
    println!(
        "CPUs: {nr_cpus} | Power source: {} | Window: {duration_secs}s per workload\n",
        if tel.has_rapl() { "RAPL" } else { "Battery/fallback" }
    );

    println!("[1/2] Measuring Stock Linux scheduler (baseline)...");
    let stock_results = run_suite(&mut tel, duration_secs, nr_cpus);

    println!("\n[2/2] Attaching Wattdog in-kernel NN (sched_ext)...");
    let mut open_obj = MaybeUninit::<OpenObject>::uninit();
    let cfg = SchedulerConfig {
        lat_guard_us: lat_budget_us,
        ..Default::default()
    };
    let mut sched = WattdogScheduler::attach(&mut open_obj, nr_cpus, &initial_weights, &cfg)?;

    if warmup_secs > 0 {
        println!("      Online CMA-ES warmup ({warmup_secs}s)...");
        let mut cma = OnlineCmaEs::new(initial_weights, lat_budget_us as f64, 0x5741_5454);
        let start = Instant::now();
        let _ = sched.hot_swap_weights(&cma.current_candidate(), 0);
        let _ = sched.read_stats_delta();
        let _ = tel.sample();

        while start.elapsed() < Duration::from_secs(warmup_secs) {
            // Generate light mixed traffic during warmup so CMA-ES sees realistic dynamics
            let _ = run_interactive_probe(Duration::from_millis(900), 2);
            let hw = tel.sample();
            let ks = sched.read_stats_delta();
            let watts = hw.primary_watts.unwrap_or(10.0);
            let (next_w, _, _) = cma.report_and_next(EvalMetrics {
                avg_watts: watts,
                p99_lat_us: ks.p99_lat_us,
                guard_trips: ks.lat_guard_trips,
                c3_pct: hw.deepest_cstate_pct,
            });
            let _ = sched.hot_swap_weights(&next_w, cma.generation);
        }
        // Lock in best discovered weights for clean apples-to-apples benchmark
        let _ = sched.hot_swap_weights(&cma.best_weights, cma.generation);
        println!(
            "      Warmup complete (gen {}, best loss {:.2}). Running workloads...",
            cma.generation, cma.best_loss
        );
    }

    let wattdog_results = run_suite(&mut tel, duration_secs, nr_cpus);
    drop(sched);

    let comparisons: Vec<BenchComparison> = stock_results
        .into_iter()
        .zip(wattdog_results)
        .map(|(stock, wattdog)| BenchComparison {
            workload: stock.name,
            stock,
            wattdog,
        })
        .collect();

    println!();
    if markdown {
        print_markdown(&comparisons);
    } else {
        print_table(&comparisons);
    }

    Ok(())
}

fn run_suite(tel: &mut TelemetryReader, secs: u64, nr_cpus: usize) -> Vec<WorkloadResult> {
    let dur = Duration::from_secs(secs.max(2));
    let mut out = Vec::new();

    // 1. Idle sit
    out.push(measure_workload(tel, "idle", || {
        thread::sleep(dur);
        0.0
    }));

    // 2. Interactive periodic bursts (measures timer/wakeup scheduling jitter p99)
    out.push(measure_workload(tel, "interactive-burst", || {
        run_interactive_probe(dur, 4)
    }));

    // 3. Parallel compute throughput (fixed work -> compares real wall time + Joules!)
    let threads = (nr_cpus / 2).clamp(2, 8);
    out.push(measure_workload(tel, "compute-fixed", || {
        run_fixed_compute(threads, 450_000_000);
        0.0
    }));

    // 4. Mixed background batch + foreground interactive latency probe
    out.push(measure_workload(tel, "mixed-bg+ui", || {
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
    f: F,
) -> WorkloadResult {
    // Prime counters cleanly
    let _ = tel.sample();
    let t0 = Instant::now();
    let p99_us = f();
    let wall_secs = t0.elapsed().as_secs_f64().max(0.05);
    let hw = tel.sample();
    let avg_watts = hw.primary_watts.unwrap_or(0.0);
    let joules = avg_watts * wall_secs;
    println!(
        "  - {:18} wall={:5.2}s  avg={:5.2}W  energy={:6.2}J  deep-C={:5.1}%  p99={:6.0}us",
        name, wall_secs, avg_watts, joules, hw.deepest_cstate_pct, p99_us
    );
    WorkloadResult {
        name,
        wall_secs,
        avg_watts,
        joules,
        c3_pct: hw.deepest_cstate_pct,
        p99_lat_us: p99_us,
    }
}

/// Spawns `threads` interactive workers that sleep 4ms and wake up for a ~200us burst,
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

                // Short interactive compute burst (~150-200us)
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
    if all.is_empty() {
        return 0.0;
    }
    all.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let idx = ((all.len() as f64) * 0.99).ceil() as usize;
    all[idx.saturating_sub(1).min(all.len() - 1)]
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

fn print_table(rows: &[BenchComparison]) {
    println!(
        "{:<18} | {:>13} | {:>13} | {:>13} | {:>11} | {:>11}",
        "Workload", "Avg Watts", "Total Joules", "Wall Time", "Deep C %", "p99 Lat"
    );
    println!("{}", "-".repeat(94));
    for r in rows {
        println!(
            "{:<18} | {:5.2}->{:5.2}W | {:5.1}->{:5.1}J | {:4.2}->{:4.2}s | {:4.1}->{:4.1}% | {:4.0}->{:4.0}us",
            r.workload,
            r.stock.avg_watts,
            r.wattdog.avg_watts,
            r.stock.joules,
            r.wattdog.joules,
            r.stock.wall_secs,
            r.wattdog.wall_secs,
            r.stock.c3_pct,
            r.wattdog.c3_pct,
            r.stock.p99_lat_us,
            r.wattdog.p99_lat_us,
        );
        println!(
            "{:<18} | {:>13} | {:>13} | {:>13} | {:>11} | {:>11}",
            "  delta",
            pct_delta(r.stock.avg_watts, r.wattdog.avg_watts),
            pct_delta(r.stock.joules, r.wattdog.joules),
            pct_delta(r.stock.wall_secs, r.wattdog.wall_secs),
            format!("{:+.1}pp", r.wattdog.c3_pct - r.stock.c3_pct),
            pct_delta(r.stock.p99_lat_us, r.wattdog.p99_lat_us),
        );
    }
}

fn print_markdown(rows: &[BenchComparison]) {
    println!("| Workload | Stock W | Wattdog W | Energy Δ | Wall Time Δ | Deep-C Δ | p99 Latency |");
    println!("|---|---:|---:|---:|---:|---:|---:|");
    for r in rows {
        println!(
            "| `{}` | {:.2} W | {:.2} W | {} | {} | {:+.1} pp | {:.0} → {:.0} µs |",
            r.workload,
            r.stock.avg_watts,
            r.wattdog.avg_watts,
            pct_delta(r.stock.joules, r.wattdog.joules),
            pct_delta(r.stock.wall_secs, r.wattdog.wall_secs),
            r.wattdog.c3_pct - r.stock.c3_pct,
            r.stock.p99_lat_us,
            r.wattdog.p99_lat_us,
        );
    }
}
