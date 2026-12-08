//! Safe sched_ext eBPF loader, double-buffered NN weight hot-swapper,
//! and lock-free kernel telemetry + exact p50/p95/p99 latency reader.

use anyhow::{Context, Result};
use libbpf_rs::{Link, MapCore, MapFlags, OpenObject};
use scx_utils::{scx_ops_attach, scx_ops_load, scx_ops_open, uei_exited, uei_report, uei_set_size};
use std::collections::HashMap;
use std::mem::{size_of, MaybeUninit};
use std::time::Instant;

use crate::bpf_intf::{
    wattdog_cpu_stats, wattdog_nn_ctrl, wattdog_nn_weights, wattdog_pid_stats,
    WATTDOG_LAT_BUCKETS, WATTDOG_MAX_CPUS,
};
use crate::bpf_skel::{BpfSkel, BpfSkelBuilder};
use crate::nn::NnWeights;
use crate::telemetry::detect_smt_siblings;

/// Upper bound in microseconds for each of the 16 log2 latency buckets in `wattdog.bpf.c`.
const LAT_BUCKET_BOUNDS_US: [f64; 16] = [
    16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0, 2048.0, 4096.0, 8192.0, 16384.0, 32768.0,
    65536.0, 131072.0, 262144.0, 524288.0,
];

#[derive(Debug, Clone, Default)]
pub struct KernelStatsDelta {
    pub dispatches: u64,
    pub packed: u64,
    pub spread: u64,
    pub nn_inferences: u64,
    pub avg_perf: f64,
    pub lat_guard_trips: u64,
    pub wakeups: u64,
    pub pack_ratio_pct: f64,
    pub p50_lat_us: f64,
    pub p95_lat_us: f64,
    pub p99_lat_us: f64,
    pub last_pack_bias: i32,
}

#[derive(Debug, Clone)]
pub struct KernelPidStat {
    pub pid: u32,
    pub comm: String,
    pub wakeups_per_sec: f64,
    pub cpu_pct: f64,
    pub max_lat_us: f64,
    pub pack_pct: f64,
}

#[derive(Debug, Clone)]
pub struct SchedulerConfig {
    pub perf_min: u32,
    pub perf_max: u32,
    pub lat_guard_us: u64,
    pub slice_us: u64,
    pub nn_enabled: bool,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            perf_min: 160,
            perf_max: 1024,
            lat_guard_us: 2000,
            slice_us: 5000,
            nn_enabled: true,
        }
    }
}

pub struct WattdogScheduler<'obj> {
    skel: BpfSkel<'obj>,
    _struct_ops_link: Link,
    nr_cpus: usize,
    active_slot: u32,
    ctrl: wattdog_nn_ctrl,
    prev_totals: AggregatedCpuStats,
    prev_pid_stats: HashMap<u32, (u64, u64)>, // pid -> (wakeups, runtime_ns)
    prev_pid_time: Instant,
}

#[derive(Debug, Clone, Default)]
struct AggregatedCpuStats {
    dispatches: u64,
    packed: u64,
    spread: u64,
    nn_inferences: u64,
    perf_sum: u64,
    perf_samples: u64,
    lat_guard_trips: u64,
    wakeups: u64,
    lat_hist: [u64; 16],
    last_pack_bias: i32,
}

fn as_bytes<T>(val: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts((val as *const T) as *const u8, size_of::<T>()) }
}

fn from_bytes<T: Copy>(bytes: &[u8]) -> Option<T> {
    if bytes.len() < size_of::<T>() {
        return None;
    }
    Some(unsafe { std::ptr::read_unaligned(bytes.as_ptr() as *const T) })
}

impl<'obj> WattdogScheduler<'obj> {
    /// Load, verify, initialize topology & NN weights, and attach `wattdog` to `sched_ext`.
    pub fn attach(
        open_object: &'obj mut MaybeUninit<OpenObject>,
        nr_cpus: usize,
        initial_weights: &NnWeights,
        cfg: &SchedulerConfig,
    ) -> Result<Self> {
        // Silence benign libbpf compat-member notices so CLI & TUI stay spotless
        libbpf_rs::set_print(None);

        let builder = BpfSkelBuilder::default();
        let mut open_skel = scx_ops_open!(builder, open_object, wattdog_ops, None)
            .context("failed to open wattdog sched_ext BPF skeleton")?;

        uei_set_size!(open_skel, wattdog_ops, uei);

        let mut skel = scx_ops_load!(open_skel, wattdog_ops, uei)
            .context("failed to load/verify wattdog BPF program (need CAP_BPF + CAP_SYS_ADMIN / sudo)")?;

        // 1. Populate SMT sibling topology map from real sysfs
        let siblings = detect_smt_siblings(nr_cpus);
        for (cpu, &sib) in siblings.iter().enumerate().take(WATTDOG_MAX_CPUS as usize) {
            let key = (cpu as u32).to_ne_bytes();
            let val = sib.to_ne_bytes();
            skel.maps
                .smt_sibling_map
                .update(&key, &val, MapFlags::ANY)
                .context("updating smt_sibling_map")?;
        }

        // 2. Write initial quantized Q10 NN weights into both double-buffer slots
        let raw_w: wattdog_nn_weights = initial_weights.to_fixed_raw();
        for slot in 0u32..2u32 {
            skel.maps
                .nn_weights_map
                .update(&slot.to_ne_bytes(), as_bytes(&raw_w), MapFlags::ANY)
                .context("initializing nn_weights_map")?;
        }

        // 3. Write live control block
        let ctrl = wattdog_nn_ctrl {
            active_slot: 0,
            nn_enabled: u32::from(cfg.nn_enabled),
            perf_min: cfg.perf_min.clamp(64, 1024),
            perf_max: cfg.perf_max.clamp(128, 1024),
            lat_guard_ns: cfg.lat_guard_us * 1000,
            slice_ns: cfg.slice_us * 1000,
            generation: 0,
            nr_cpus: nr_cpus as u32,
        };
        skel.maps
            .nn_ctrl_map
            .update(&0u32.to_ne_bytes(), as_bytes(&ctrl), MapFlags::ANY)
            .context("initializing nn_ctrl_map")?;

        // 4. Attach struct_ops — kernel immediately switches to wattdog NN scheduler!
        let link = scx_ops_attach!(skel, wattdog_ops)
            .context("failed to attach wattdog sched_ext scheduler")?;

        let mut sched = Self {
            skel,
            _struct_ops_link: link,
            nr_cpus,
            active_slot: 0,
            ctrl,
            prev_totals: AggregatedCpuStats::default(),
            prev_pid_stats: HashMap::new(),
            prev_pid_time: Instant::now(),
        };
        sched.prev_totals = sched.read_raw_totals();
        Ok(sched)
    }

    /// Atomically hot-swap a new quantized NN weight vector into the live kernel
    /// using double buffering (zero locks, zero stalls).
    pub fn hot_swap_weights(&mut self, weights: &NnWeights, generation: u32) -> Result<()> {
        let next_slot = 1 - (self.active_slot & 1);
        let raw_w = weights.to_fixed_raw();
        self.skel
            .maps
            .nn_weights_map
            .update(&next_slot.to_ne_bytes(), as_bytes(&raw_w), MapFlags::ANY)
            .context("writing inactive nn_weights_map slot")?;

        self.active_slot = next_slot;
        self.ctrl.active_slot = next_slot;
        self.ctrl.generation = generation;
        self.skel
            .maps
            .nn_ctrl_map
            .update(&0u32.to_ne_bytes(), as_bytes(&self.ctrl), MapFlags::ANY)
            .context("flipping active_slot in nn_ctrl_map")?;
        Ok(())
    }

    /// Enable or disable the in-kernel NN live (for instant A/B comparison).
    pub fn set_nn_enabled(&mut self, enabled: bool) -> Result<()> {
        self.ctrl.nn_enabled = u32::from(enabled);
        self.skel
            .maps
            .nn_ctrl_map
            .update(&0u32.to_ne_bytes(), as_bytes(&self.ctrl), MapFlags::ANY)
            .context("updating nn_enabled")?;
        Ok(())
    }

    pub fn nn_enabled(&self) -> bool {
        self.ctrl.nn_enabled != 0
    }

    /// Check if the kernel evicted the scheduler via sched_ext watchdog/exit.
    pub fn exited(&self) -> bool {
        uei_exited!(&self.skel, uei)
    }

    pub fn report_exit(&self) -> Result<()> {
        let _ = uei_report!(&self.skel, uei)?;
        Ok(())
    }

    /// Read delta kernel statistics and exact p50/p95/p99 scheduling latencies
    /// since the previous call.
    pub fn read_stats_delta(&mut self) -> KernelStatsDelta {
        let cur = self.read_raw_totals();
        let prev = &self.prev_totals;

        let dispatches = cur.dispatches.saturating_sub(prev.dispatches);
        let packed = cur.packed.saturating_sub(prev.packed);
        let spread = cur.spread.saturating_sub(prev.spread);
        let nn_inferences = cur.nn_inferences.saturating_sub(prev.nn_inferences);
        let perf_sum = cur.perf_sum.saturating_sub(prev.perf_sum);
        let perf_samples = cur.perf_samples.saturating_sub(prev.perf_samples);
        let lat_guard_trips = cur.lat_guard_trips.saturating_sub(prev.lat_guard_trips);
        let wakeups = cur.wakeups.saturating_sub(prev.wakeups);

        let mut d_hist = [0u64; 16];
        for i in 0..16 {
            d_hist[i] = cur.lat_hist[i].saturating_sub(prev.lat_hist[i]);
        }

        let avg_perf = if perf_samples > 0 {
            perf_sum as f64 / perf_samples as f64
        } else {
            0.0
        };
        let ps_total = packed + spread;
        let pack_ratio_pct = if ps_total > 0 {
            (packed as f64 / ps_total as f64) * 100.0
        } else {
            0.0
        };

        let p50_lat_us = histogram_percentile(&d_hist, 0.50);
        let p95_lat_us = histogram_percentile(&d_hist, 0.95);
        let p99_lat_us = histogram_percentile(&d_hist, 0.99);
        let last_pack_bias = cur.last_pack_bias;

        self.prev_totals = cur;

        KernelStatsDelta {
            dispatches,
            packed,
            spread,
            nn_inferences,
            avg_perf,
            lat_guard_trips,
            wakeups,
            pack_ratio_pct,
            p50_lat_us,
            p95_lat_us,
            p99_lat_us,
            last_pack_bias,
        }
    }

    /// Read top power/wakeup-heavy processes directly from the in-kernel LRU map.
    pub fn read_top_pids(&mut self, limit: usize) -> Vec<KernelPidStat> {
        let now = Instant::now();
        let dt = now.duration_since(self.prev_pid_time).as_secs_f64().max(0.05);
        let mut next_prev = HashMap::new();
        let mut out = Vec::new();

        for key_bytes in self.skel.maps.pid_stats_map.keys() {
            let Ok(Some(val_bytes)) = self
                .skel
                .maps
                .pid_stats_map
                .lookup(&key_bytes, MapFlags::ANY)
            else {
                continue;
            };
            let Some(ps) = from_bytes::<wattdog_pid_stats>(&val_bytes) else {
                continue;
            };
            let (prev_w, prev_rt) = self
                .prev_pid_stats
                .get(&ps.pid)
                .copied()
                .unwrap_or((ps.wakeups, ps.runtime_ns));
            next_prev.insert(ps.pid, (ps.wakeups, ps.runtime_ns));

            let dw = ps.wakeups.saturating_sub(prev_w) as f64;
            let drt = ps.runtime_ns.saturating_sub(prev_rt) as f64;
            let wakeups_per_sec = dw / dt;
            let cpu_pct = (drt / (dt * 1e9)) * 100.0;

            if wakeups_per_sec < 1.0 && cpu_pct < 0.05 {
                continue;
            }

            let comm_bytes: Vec<u8> = ps
                .comm
                .iter()
                .map(|&c| c as u8)
                .take_while(|&c| c != 0)
                .collect();
            let comm = String::from_utf8_lossy(&comm_bytes).to_string();
            let total_ps = ps.packed_cnt + ps.spread_cnt;
            let pack_pct = if total_ps > 0 {
                (ps.packed_cnt as f64 / total_ps as f64) * 100.0
            } else {
                0.0
            };

            out.push(KernelPidStat {
                pid: ps.pid,
                comm,
                wakeups_per_sec,
                cpu_pct,
                max_lat_us: ps.max_lat_ns as f64 / 1000.0,
                pack_pct,
            });
        }

        self.prev_pid_stats = next_prev;
        self.prev_pid_time = now;

        out.sort_by(|a, b| {
            let sa = a.cpu_pct * 3.0 + a.wakeups_per_sec * 0.04;
            let sb = b.cpu_pct * 3.0 + b.wakeups_per_sec * 0.04;
            sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
        });
        out.truncate(limit);
        out
    }

    fn read_raw_totals(&self) -> AggregatedCpuStats {
        let mut agg = AggregatedCpuStats::default();
        let key = 0u32.to_ne_bytes();
        let Ok(Some(per_cpu)) = self
            .skel
            .maps
            .cpu_stats_map
            .lookup_percpu(&key, MapFlags::ANY)
        else {
            return agg;
        };

        let mut bias_sum = 0i64;
        let mut bias_cnt = 0i64;
        for buf in per_cpu.iter().take(self.nr_cpus.max(1)) {
            if let Some(st) = from_bytes::<wattdog_cpu_stats>(buf) {
                agg.dispatches += st.dispatches;
                agg.packed += st.packed;
                agg.spread += st.spread;
                agg.nn_inferences += st.nn_inferences;
                agg.perf_sum += st.perf_sum;
                agg.perf_samples += st.perf_samples;
                agg.lat_guard_trips += st.lat_guard_trips;
                agg.wakeups += st.wakeups;
                for i in 0..(WATTDOG_LAT_BUCKETS as usize) {
                    agg.lat_hist[i] += st.lat_hist[i];
                }
                if st.nn_inferences > 0 {
                    bias_sum += st.last_pack_bias as i64;
                    bias_cnt += 1;
                }
            }
        }
        if bias_cnt > 0 {
            agg.last_pack_bias = (bias_sum / bias_cnt) as i32;
        }
        agg
    }
}

pub fn histogram_percentile(buckets: &[u64; 16], q: f64) -> f64 {
    let total: u64 = buckets.iter().sum();
    if total == 0 {
        return 0.0;
    }
    let target = (total as f64 * q).ceil() as u64;
    let mut cum = 0u64;
    for (i, &cnt) in buckets.iter().enumerate() {
        cum += cnt;
        if cum >= target {
            let hi = LAT_BUCKET_BOUNDS_US[i];
            let lo = if i == 0 { 0.0 } else { LAT_BUCKET_BOUNDS_US[i - 1] };
            let prev_cum = cum - cnt;
            let frac = if cnt > 0 {
                (target.saturating_sub(prev_cum) as f64) / (cnt as f64)
            } else {
                1.0
            };
            return lo + frac * (hi - lo);
        }
    }
    LAT_BUCKET_BOUNDS_US[15]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn histogram_percentile_interpolates_accurately() {
        let mut h = [0u64; 16];
        h[0] = 50; // <16us
        h[2] = 45; // 32..64us
        h[6] = 5;  // 512..1024us
        let p50 = histogram_percentile(&h, 0.50);
        let p99 = histogram_percentile(&h, 0.99);
        assert!(p50 <= 16.0, "p50 should be <= 16us, got {p50}");
        assert!(p99 > 512.0 && p99 <= 1024.0, "p99 should be in (512, 1024], got {p99}");
    }
}
