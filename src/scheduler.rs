//! Safe sched_ext eBPF loader, LLC/SMT/capacity topology mapper,
//! double-buffered NN weight hot-swapper, live control updater,
//! and lock-free kernel telemetry + exact p50/p95/p99 latency + NN X-ray reader.

use anyhow::{Context, Result};
use libbpf_rs::{Link, MapCore, MapFlags, OpenObject};
use scx_utils::{scx_ops_attach, scx_ops_load, scx_ops_open, uei_exited, uei_report, uei_set_size};
use std::collections::HashMap;
use std::mem::{MaybeUninit, size_of};
use std::time::Instant;

use crate::bpf_intf::{
    WATTDOG_LAT_BUCKETS, WATTDOG_MAX_CPUS, WATTDOG_MAX_LLCS, WATTDOG_PID_POLICY_EXEMPT,
    WATTDOG_PID_POLICY_NORMAL, WATTDOG_PID_POLICY_QUARANTINE, wattdog_cpu_stats, wattdog_cpu_topo,
    wattdog_nn_ctrl, wattdog_nn_weights, wattdog_pid_stats,
};
use crate::bpf_skel::{BpfSkel, BpfSkelBuilder};
use crate::nn::{NN_IN, NN_OUT, NnWeights};
use crate::telemetry::detect_cpu_topology;

/// Upper bound in microseconds for each of the 16 log2 latency buckets in `wattdog.bpf.c`.
pub const LAT_BUCKET_BOUNDS_US: [f64; 16] = [
    16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0, 2048.0, 4096.0, 8192.0, 16384.0, 32768.0,
    65536.0, 131072.0, 262144.0, 524288.0,
];

pub const LAT_BUCKET_LABELS: [&str; 16] = [
    "<16", "32", "64", "128", "256", "512", "1m", "2m", "4m", "8m", "16m", "32m", "64m", "128m",
    "256m", "512m",
];

#[derive(Debug, Clone, Default)]
#[allow(dead_code)]
pub struct KernelCpuSnapshot {
    pub cpu: usize,
    pub is_busy: bool,
    pub util_pct: f64,
    pub last_perf: u32,
    pub last_pack_bias: i32,
    pub last_lat_us: u32,
    pub last_slice_us: u32,
    pub dispatches_delta: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub enum PidPolicy {
    Normal,
    Quarantine,
    Exempt,
}

#[derive(Debug, Clone, Default)]
#[allow(dead_code)]
pub struct KernelStatsDelta {
    pub dispatches: u64,
    pub packed: u64,
    pub spread: u64,
    pub parked_saves: u64,
    pub quarantined: u64,
    pub ipc_colocated: u64,
    pub tick_skips: u64,
    pub cache_hits: u64,
    pub nn_inferences: u64,
    pub avg_perf: f64,
    pub avg_slice_ms: f64,
    pub avg_cluster_cap: f64,
    pub lat_guard_trips: u64,
    pub preempt_kicks: u64,
    pub wakeups: u64,
    pub pack_ratio_pct: f64,
    pub p50_lat_us: f64,
    pub p95_lat_us: f64,
    pub p99_lat_us: f64,
    pub last_pack_bias: i32,
    pub lat_hist: [u64; 16],
    pub avg_feat: [i32; NN_IN],
    pub avg_out: [i32; NN_OUT],
    pub per_cpu: Vec<KernelCpuSnapshot>,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct KernelPidStat {
    pub pid: u32,
    pub comm: String,
    pub wakeups_per_sec: f64,
    pub cpu_pct: f64,
    pub max_lat_us: f64,
    pub pack_pct: f64,
    pub quarantine_pct: f64,
}

#[derive(Debug, Clone)]
pub struct SchedulerConfig {
    pub perf_min: u32,
    pub perf_max: u32,
    pub lat_guard_us: u64,
    pub slice_min_us: u64,
    pub slice_max_us: u64,
    pub power_pressure: u32,
    pub active_cpu_cap: u32,
    pub quarantine_enabled: bool,
    pub nn_enabled: bool,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            perf_min: 160,
            perf_max: 1024,
            lat_guard_us: 2000,
            slice_min_us: 1500,
            slice_max_us: 10_000,
            power_pressure: 256,
            active_cpu_cap: 0,
            quarantine_enabled: true,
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
    prev_per_cpu_disp: Vec<u64>,
    prev_pid_stats: HashMap<u32, (u64, u64)>,
    prev_pid_time: Instant,
}

#[derive(Debug, Clone, Default)]
struct AggregatedCpuStats {
    dispatches: u64,
    packed: u64,
    spread: u64,
    parked_saves: u64,
    quarantined: u64,
    ipc_colocated: u64,
    tick_skips: u64,
    cache_hits: u64,
    nn_inferences: u64,
    perf_sum: u64,
    perf_samples: u64,
    slice_sum_ns: u64,
    slice_samples: u64,
    cluster_sum: u64,
    cluster_samples: u64,
    lat_guard_trips: u64,
    preempt_kicks: u64,
    wakeups: u64,
    lat_hist: [u64; 16],
    last_pack_bias: i32,
    avg_feat: [i32; NN_IN],
    avg_out: [i32; NN_OUT],
    per_cpu_raw: Vec<(bool, u32, u32, i32, u32, u32, u64)>,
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
    /// Load, verify, initialize LLC/SMT/capacity topology & NN weights, and attach `wattdog` to `sched_ext`.
    pub fn attach(
        open_object: &'obj mut MaybeUninit<OpenObject>,
        nr_cpus: usize,
        initial_weights: &NnWeights,
        cfg: &SchedulerConfig,
    ) -> Result<Self> {
        if std::env::var_os("WATTDOG_BPF_DEBUG").is_some() {
            libbpf_rs::set_print(Some((libbpf_rs::PrintLevel::Debug, |_lvl, msg| {
                eprint!("{msg}");
            })));
        } else {
            libbpf_rs::set_print(None);
        }

        let builder = BpfSkelBuilder::default();
        let mut open_skel = scx_ops_open!(builder, open_object, wattdog_ops, None)
            .context("failed to open wattdog sched_ext BPF skeleton")?;

        uei_set_size!(open_skel, wattdog_ops, uei);

        let mut skel = scx_ops_load!(open_skel, wattdog_ops, uei).context(
            "failed to load/verify wattdog BPF program (need CAP_BPF + CAP_SYS_ADMIN / sudo)",
        )?;

        // 1. Populate full LLC / SMT / physical core / capacity topology map + efficiency-first
        //    `pack_order_map` (E-cores & CCD0 first, SMT siblings paired -> P-cores last!),
        //    normalizing raw sysfs LLC IDs into contiguous [0..nr_llcs-1] for per-LLC SPREAD_DSQs.
        let topo = detect_cpu_topology(nr_cpus);
        let limited: Vec<_> = topo.iter().take(WATTDOG_MAX_CPUS as usize).collect();
        let min_cap = limited.iter().map(|e| e.capacity).min().unwrap_or(1024);
        let max_cap = limited.iter().map(|e| e.capacity).max().unwrap_or(1024);
        let has_hybrid_cores = u32::from(min_cap + 128 < max_cap);

        let mut distinct_llcs: Vec<i32> = limited.iter().map(|e| e.llc_id).collect();
        distinct_llcs.sort_unstable();
        distinct_llcs.dedup();
        let max_llcs = WATTDOG_MAX_LLCS as usize;
        let nr_llcs = distinct_llcs.len().clamp(1, max_llcs) as u32;
        let llc_remap: HashMap<i32, i32> = distinct_llcs
            .iter()
            .enumerate()
            .map(|(i, &raw)| (raw, (i % max_llcs) as i32))
            .collect();

        let mut order: Vec<usize> = (0..limited.len()).collect();
        order.sort_by_key(|&idx| {
            let e = limited[idx];
            let norm_llc = *llc_remap.get(&e.llc_id).unwrap_or(&0);
            // Put best silicon-binned golden core at rank 0 on homogeneous/E-cores (warm anchor),
            // and best P-core at the very end on hybrid CPUs so reverse P-core scan hits it first!
            let pref_key = if has_hybrid_cores != 0 && e.capacity >= 896 {
                e.prefcore_rank as i64
            } else {
                -(e.prefcore_rank as i64)
            };
            (e.capacity, norm_llc, pref_key, e.core_id, e.cpu)
        });
        let mut pack_ranks = vec![0u32; limited.len()];
        for (rank, &idx) in order.iter().enumerate() {
            let cpu_id = limited[idx].cpu as i32;
            pack_ranks[idx] = rank as u32;
            skel.maps
                .pack_order_map
                .update(
                    &(rank as u32).to_ne_bytes(),
                    &cpu_id.to_ne_bytes(),
                    MapFlags::ANY,
                )
                .context("updating pack_order_map")?;
        }

        for (idx, entry) in limited.iter().enumerate() {
            let key = (entry.cpu as u32).to_ne_bytes();
            let norm_llc = *llc_remap.get(&entry.llc_id).unwrap_or(&0);
            let val = wattdog_cpu_topo {
                smt_sibling: entry.smt_sibling,
                llc_id: norm_llc,
                core_id: entry.core_id,
                capacity: entry.capacity,
                pack_rank: pack_ranks[idx],
                pad: 0,
            };
            skel.maps
                .cpu_topo_map
                .update(&key, as_bytes(&val), MapFlags::ANY)
                .context("updating cpu_topo_map")?;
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
        let pmin = cfg.perf_min.clamp(64, 1024);
        let pmax = cfg.perf_max.clamp(pmin, 1024);
        let smin = cfg.slice_min_us.clamp(500, 20_000) * 1000;
        let smax = cfg.slice_max_us.clamp(cfg.slice_min_us, 40_000) * 1000;
        let ctrl = wattdog_nn_ctrl {
            active_slot: 0,
            nn_enabled: u32::from(cfg.nn_enabled),
            perf_min: pmin,
            perf_max: pmax,
            lat_guard_ns: cfg.lat_guard_us * 1000,
            slice_min_ns: smin,
            slice_max_ns: smax,
            power_pressure: cfg.power_pressure.min(1024),
            active_cpu_cap: cfg.active_cpu_cap,
            quarantine_enabled: u32::from(cfg.quarantine_enabled),
            generation: 0,
            nr_cpus: nr_cpus as u32,
            has_hybrid_cores,
            nr_llcs,
            pad: 0,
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
            prev_per_cpu_disp: vec![0; nr_cpus],
            prev_pid_stats: HashMap::new(),
            prev_pid_time: Instant::now(),
        };
        let initial = sched.read_raw_totals();
        for (i, row) in initial.per_cpu_raw.iter().enumerate() {
            if i < sched.prev_per_cpu_disp.len() {
                sched.prev_per_cpu_disp[i] = row.6;
            }
        }
        sched.prev_totals = initial;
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
        self.push_ctrl()
    }

    /// Atomically update live bounds, latency guardrail, AC/Battery/thermal pressure,
    /// and soft core-parking ceiling in the kernel control map without restarting.
    #[allow(clippy::too_many_arguments)]
    pub fn update_ctrl_live(
        &mut self,
        perf_min: u32,
        perf_max: u32,
        lat_guard_us: u64,
        slice_min_us: u64,
        slice_max_us: u64,
        power_pressure: u32,
        active_cpu_cap: u32,
    ) -> Result<()> {
        let pmin = perf_min.clamp(64, 1024);
        let pmax = perf_max.clamp(pmin, 1024);
        let smin = slice_min_us.clamp(500, 20_000) * 1000;
        let smax = slice_max_us.clamp(slice_min_us, 40_000) * 1000;
        let lg = lat_guard_us * 1000;
        let pp = power_pressure.min(1024);

        if self.ctrl.perf_min == pmin
            && self.ctrl.perf_max == pmax
            && self.ctrl.lat_guard_ns == lg
            && self.ctrl.slice_min_ns == smin
            && self.ctrl.slice_max_ns == smax
            && self.ctrl.power_pressure == pp
            && self.ctrl.active_cpu_cap == active_cpu_cap
        {
            return Ok(());
        }

        self.ctrl.perf_min = pmin;
        self.ctrl.perf_max = pmax;
        self.ctrl.lat_guard_ns = lg;
        self.ctrl.slice_min_ns = smin;
        self.ctrl.slice_max_ns = smax;
        self.ctrl.power_pressure = pp;
        self.ctrl.active_cpu_cap = active_cpu_cap;
        self.push_ctrl()
    }

    pub fn set_nn_enabled(&mut self, enabled: bool) -> Result<()> {
        self.ctrl.nn_enabled = u32::from(enabled);
        self.push_ctrl()
    }

    /// Set an explicit per-PID scheduling policy inside the live kernel (`Quarantine` -> Core 0,
    /// `Exempt` -> always spread/boost, `Normal` -> remove override).
    pub fn set_pid_policy(&mut self, pid: u32, policy: PidPolicy) -> Result<()> {
        let key = pid.to_ne_bytes();
        match policy {
            PidPolicy::Normal => {
                let _ = self.skel.maps.pid_policy_map.delete(&key);
            }
            PidPolicy::Quarantine => {
                let val = WATTDOG_PID_POLICY_QUARANTINE.to_ne_bytes();
                self.skel
                    .maps
                    .pid_policy_map
                    .update(&key, &val, MapFlags::ANY)
                    .context("updating pid_policy_map (quarantine)")?;
            }
            PidPolicy::Exempt => {
                let val = WATTDOG_PID_POLICY_EXEMPT.to_ne_bytes();
                self.skel
                    .maps
                    .pid_policy_map
                    .update(&key, &val, MapFlags::ANY)
                    .context("updating pid_policy_map (exempt)")?;
            }
        }
        let _ = WATTDOG_PID_POLICY_NORMAL;
        Ok(())
    }

    pub fn nn_enabled(&self) -> bool {
        self.ctrl.nn_enabled != 0
    }

    fn push_ctrl(&mut self) -> Result<()> {
        self.skel
            .maps
            .nn_ctrl_map
            .update(&0u32.to_ne_bytes(), as_bytes(&self.ctrl), MapFlags::ANY)
            .context("updating nn_ctrl_map")
    }

    /// Check if the kernel evicted the scheduler via sched_ext watchdog/exit.
    pub fn exited(&self) -> bool {
        uei_exited!(&self.skel, uei)
    }

    pub fn report_exit(&self) -> Result<()> {
        let _ = uei_report!(&self.skel, uei)?;
        Ok(())
    }

    /// Read delta kernel statistics, exact p50/p95/p99 scheduling latencies,
    /// full 16-bucket histogram, per-CPU live telemetry, and live NN X-ray features/outputs.
    pub fn read_stats_delta(&mut self) -> KernelStatsDelta {
        let cur = self.read_raw_totals();
        let prev = &self.prev_totals;

        let dispatches = cur.dispatches.saturating_sub(prev.dispatches);
        let packed = cur.packed.saturating_sub(prev.packed);
        let spread = cur.spread.saturating_sub(prev.spread);
        let parked_saves = cur.parked_saves.saturating_sub(prev.parked_saves);
        let quarantined = cur.quarantined.saturating_sub(prev.quarantined);
        let ipc_colocated = cur.ipc_colocated.saturating_sub(prev.ipc_colocated);
        let tick_skips = cur.tick_skips.saturating_sub(prev.tick_skips);
        let cache_hits = cur.cache_hits.saturating_sub(prev.cache_hits);
        let nn_inferences = cur.nn_inferences.saturating_sub(prev.nn_inferences);
        let perf_sum = cur.perf_sum.saturating_sub(prev.perf_sum);
        let perf_samples = cur.perf_samples.saturating_sub(prev.perf_samples);
        let slice_sum_ns = cur.slice_sum_ns.saturating_sub(prev.slice_sum_ns);
        let slice_samples = cur.slice_samples.saturating_sub(prev.slice_samples);
        let cluster_sum = cur.cluster_sum.saturating_sub(prev.cluster_sum);
        let cluster_samples = cur.cluster_samples.saturating_sub(prev.cluster_samples);
        let lat_guard_trips = cur.lat_guard_trips.saturating_sub(prev.lat_guard_trips);
        let preempt_kicks = cur.preempt_kicks.saturating_sub(prev.preempt_kicks);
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
        let avg_slice_ms = if slice_samples > 0 {
            (slice_sum_ns as f64 / slice_samples as f64) / 1_000_000.0
        } else {
            0.0
        };
        let avg_cluster_cap = if cluster_samples > 0 {
            cluster_sum as f64 / cluster_samples as f64
        } else {
            self.nr_cpus as f64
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
        let avg_feat = cur.avg_feat;
        let avg_out = cur.avg_out;

        let mut per_cpu = Vec::with_capacity(cur.per_cpu_raw.len());
        for (
            cpu,
            &(is_busy, last_util, last_perf, last_pack_bias, last_lat_us, last_slice_us, disp),
        ) in cur.per_cpu_raw.iter().enumerate()
        {
            let prev_d = self.prev_per_cpu_disp.get(cpu).copied().unwrap_or(0);
            let dispatches_delta = disp.saturating_sub(prev_d);
            if cpu < self.prev_per_cpu_disp.len() {
                self.prev_per_cpu_disp[cpu] = disp;
            }
            per_cpu.push(KernelCpuSnapshot {
                cpu,
                is_busy,
                util_pct: ((last_util as f64) / 1024.0 * 100.0).clamp(0.0, 100.0),
                last_perf,
                last_pack_bias,
                last_lat_us,
                last_slice_us,
                dispatches_delta,
            });
        }

        self.prev_totals = cur;

        KernelStatsDelta {
            dispatches,
            packed,
            spread,
            parked_saves,
            quarantined,
            ipc_colocated,
            tick_skips,
            cache_hits,
            nn_inferences,
            avg_perf,
            avg_slice_ms,
            avg_cluster_cap,
            lat_guard_trips,
            preempt_kicks,
            wakeups,
            pack_ratio_pct,
            p50_lat_us,
            p95_lat_us,
            p99_lat_us,
            last_pack_bias,
            lat_hist: d_hist,
            avg_feat,
            avg_out,
            per_cpu,
        }
    }

    /// Read top power/wakeup-heavy processes directly from the in-kernel LRU map.
    pub fn read_top_pids(&mut self, limit: usize) -> Vec<KernelPidStat> {
        let now = Instant::now();
        let dt = now
            .duration_since(self.prev_pid_time)
            .as_secs_f64()
            .max(0.05);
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
            let quarantine_pct = if total_ps > 0 {
                (ps.quarantined_cnt as f64 / total_ps as f64) * 100.0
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
                quarantine_pct,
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
        let mut feat_sum = [0i64; NN_IN];
        let mut out_sum = [0i64; NN_OUT];

        for buf in per_cpu.iter().take(self.nr_cpus.max(1)) {
            if let Some(st) = from_bytes::<wattdog_cpu_stats>(buf) {
                agg.dispatches += st.dispatches;
                agg.packed += st.packed;
                agg.spread += st.spread;
                agg.parked_saves += st.parked_saves;
                agg.quarantined += st.quarantined;
                agg.ipc_colocated += st.ipc_colocated;
                agg.tick_skips += st.tick_skips;
                agg.cache_hits += st.cache_hits;
                agg.nn_inferences += st.nn_inferences;
                agg.perf_sum += st.perf_sum;
                agg.perf_samples += st.perf_samples;
                agg.slice_sum_ns += st.slice_sum_ns;
                agg.slice_samples += st.slice_samples;
                agg.cluster_sum += st.cluster_sum;
                agg.cluster_samples += st.cluster_samples;
                agg.lat_guard_trips += st.lat_guard_trips;
                agg.preempt_kicks += st.preempt_kicks;
                agg.wakeups += st.wakeups;
                for i in 0..(WATTDOG_LAT_BUCKETS as usize) {
                    agg.lat_hist[i] += st.lat_hist[i];
                }
                if st.nn_inferences > 0 {
                    bias_sum += st.last_pack_bias as i64;
                    for i in 0..NN_IN {
                        feat_sum[i] += st.last_feat[i] as i64;
                    }
                    for k in 0..NN_OUT {
                        out_sum[k] += st.last_out[k] as i64;
                    }
                    bias_cnt += 1;
                }
                agg.per_cpu_raw.push((
                    st.is_busy != 0,
                    st.last_util,
                    st.last_perf,
                    st.last_pack_bias,
                    st.last_lat_us,
                    st.last_slice_us,
                    st.dispatches,
                ));
            }
        }
        if bias_cnt > 0 {
            agg.last_pack_bias = (bias_sum / bias_cnt) as i32;
            for i in 0..NN_IN {
                agg.avg_feat[i] = (feat_sum[i] / bias_cnt) as i32;
            }
            for k in 0..NN_OUT {
                agg.avg_out[k] = (out_sum[k] / bias_cnt) as i32;
            }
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
            let lo = if i == 0 {
                0.0
            } else {
                LAT_BUCKET_BOUNDS_US[i - 1]
            };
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
        h[6] = 5; // 512..1024us
        let p50 = histogram_percentile(&h, 0.50);
        let p99 = histogram_percentile(&h, 0.99);
        assert!(p50 <= 16.0, "p50 should be <= 16us, got {p50}");
        assert!(
            p99 > 512.0 && p99 <= 1024.0,
            "p99 should be in (512, 1024], got {p99}"
        );
    }
}
