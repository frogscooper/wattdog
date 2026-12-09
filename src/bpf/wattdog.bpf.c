/*
 * wattdog.bpf.c — In-kernel sched_ext (eBPF) fixed-point Q10 neural network
 * (12 -> 20 ReLU -> 4, 344 params) for energy-optimal, latency-guarded CPU
 * scheduling with Dual-Tier DSQs (PACK_DSQ / SPREAD_DSQ), neural dynamic
 * core-cluster scaling, IPC waker-core colocation, chatty-background
 * quarantine, dynamic timeslicing, and microsecond direct DVFS (cpuperf).
 *
 * SPDX-License-Identifier: GPL-2.0
 */

#include <scx/common.bpf.h>
#include "intf.h"

char _license[] SEC("license") = "GPL";

UEI_DEFINE(uei);

#define PACK_DSQ      0
#define SPREAD_DSQ    1
#define MAX_PACK_SCAN 64

/* Double-buffered NN weights: userspace writes inactive slot, then flips active_slot */
struct {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, 2);
    __type(key, u32);
    __type(value, struct wattdog_nn_weights);
} nn_weights_map SEC(".maps");

/* Live scheduler / NN control block */
struct {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, 1);
    __type(key, u32);
    __type(value, struct wattdog_nn_ctrl);
} nn_ctrl_map SEC(".maps");

/* Topology & capacity map: cpu_id -> { smt_sibling, llc_id, core_id, capacity } */
struct {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, WATTDOG_MAX_CPUS);
    __type(key, u32);
    __type(value, struct wattdog_cpu_topo);
} cpu_topo_map SEC(".maps");

/* Per-CPU runtime state readable across CPUs for LLC/SMT core-packing decisions */
struct cpu_rt_state {
    u64 run_start_ns;
    u64 last_stop_ns;
    u64 last_wake_ns;
    u32 ewma_util;      /* 0..1024 */
    u32 ewma_lat_us;    /* 0..65535 us */
    u32 ewma_wake_rate; /* 0..1024 */
    u32 is_busy;        /* 0 or 1 */
    u32 last_perf;      /* 0..1024 */
    u32 cur_task_duty;  /* 0..1024: duty ratio of currently running task */
};

struct {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, WATTDOG_MAX_CPUS);
    __type(key, u32);
    __type(value, struct cpu_rt_state);
} cpu_state_map SEC(".maps");

/* Lock-free per-CPU telemetry + exact scheduling latency histograms + NN X-ray */
struct {
    __uint(type, BPF_MAP_TYPE_PERCPU_ARRAY);
    __uint(max_entries, 1);
    __type(key, u32);
    __type(value, struct wattdog_cpu_stats);
} cpu_stats_map SEC(".maps");

/* Per-task scheduling context stored directly on task_struct */
struct task_ctx {
    u64 enqueued_ns;
    u64 last_run_ns;
    u64 last_stop_ns;
    u64 ewma_run_ns;
    u64 ewma_sleep_ns;
    u64 last_slice_ns;
    u32 last_packed;
    u32 last_quarantined;
    u32 sync_wake;
    u32 pad;
};

struct {
    __uint(type, BPF_MAP_TYPE_TASK_STORAGE);
    __uint(map_flags, BPF_F_NO_PREALLOC);
    __type(key, int);
    __type(value, struct task_ctx);
} task_ctx_map SEC(".maps");

/* Top-offender per-PID wakeup/runtime/latency tracker */
struct {
    __uint(type, BPF_MAP_TYPE_LRU_HASH);
    __uint(max_entries, WATTDOG_PID_MAX);
    __type(key, u32);
    __type(value, struct wattdog_pid_stats);
} pid_stats_map SEC(".maps");

/* Explicit per-PID user policy overrides (0=normal, 1=force_quarantine, 2=exempt) */
struct {
    __uint(type, BPF_MAP_TYPE_HASH);
    __uint(max_entries, 256);
    __type(key, u32);
    __type(value, u32);
} pid_policy_map SEC(".maps");

/* Global vtime tracker, active CPU counter, NN cluster ceiling, and Core-0 quarantine heartbeat */
static u64 vtime_now;
static volatile s64 active_cpus_approx;
static volatile u32 live_cluster_cap = 4;
static volatile u64 last_quarantine_ns;

static __always_inline s32 clamp_s32(s32 v, s32 lo, s32 hi)
{
    if (v < lo)
        return lo;
    if (v > hi)
        return hi;
    return v;
}

static __always_inline u32 clamp_u32(u32 v, u32 lo, u32 hi)
{
    if (v < lo)
        return lo;
    if (v > hi)
        return hi;
    return v;
}

static __always_inline s32 relu_branchless(s32 x)
{
    /* Force arithmetic shift + mask without Clang synthesizing `if (x > 0)` inside bpf_for,
     * which otherwise explodes BPF verifier branch states by 2^NN_HIDDEN! */
    barrier_var(x);
    s32 mask = ~(x >> 31);
    barrier_var(mask);
    s32 res = x & mask;
    barrier_var(res);
    return res;
}

static __always_inline u32 lat_ns_to_bucket(u64 lat_ns)
{
    u64 us = lat_ns >> 10;
    if (us < 16) return 0;
    if (us < 32) return 1;
    if (us < 64) return 2;
    if (us < 128) return 3;
    if (us < 256) return 4;
    if (us < 512) return 5;
    if (us < 1024) return 6;
    if (us < 2048) return 7;
    if (us < 4096) return 8;
    if (us < 8192) return 9;
    if (us < 16384) return 10;
    if (us < 32768) return 11;
    if (us < 65536) return 12;
    if (us < 131072) return 13;
    if (us < 262144) return 14;
    return 15;
}

static __always_inline struct wattdog_nn_ctrl *get_ctrl(void)
{
    u32 zero = 0;
    return bpf_map_lookup_elem(&nn_ctrl_map, &zero);
}

static __always_inline struct wattdog_cpu_stats *get_cpu_stats(void)
{
    u32 zero = 0;
    return bpf_map_lookup_elem(&cpu_stats_map, &zero);
}

static __always_inline struct cpu_rt_state *get_cpu_state(s32 cpu)
{
    if (cpu < 0 || cpu >= WATTDOG_MAX_CPUS)
        return NULL;
    u32 key = (u32)cpu;
    return bpf_map_lookup_elem(&cpu_state_map, &key);
}

static __always_inline struct wattdog_cpu_topo *get_cpu_topo(s32 cpu)
{
    if (cpu < 0 || cpu >= WATTDOG_MAX_CPUS)
        return NULL;
    u32 key = (u32)cpu;
    return bpf_map_lookup_elem(&cpu_topo_map, &key);
}

static __always_inline s32 get_smt_sibling(s32 cpu)
{
    struct wattdog_cpu_topo *topo = get_cpu_topo(cpu);
    return topo ? topo->smt_sibling : -1;
}

static __always_inline s32 get_llc_id(s32 cpu)
{
    struct wattdog_cpu_topo *topo = get_cpu_topo(cpu);
    return topo ? topo->llc_id : 0;
}

/*
 * Fixed-point Q10 MLP forward pass (12 -> 20 branchless ReLU -> 4) inside the kernel.
 * Declared as a global (__hidden) BPF subprogram so the Linux verifier validates it
 * ONCE in complete isolation (~400 insns) instead of re-verifying per caller branch path.
 */
struct nn_io {
    s32 feat[WATTDOG_NN_IN];
    s32 out[WATTDOG_NN_OUT];
};

__noinline int wattdog_nn_infer(u32 slot, struct nn_io *io)
{
    if (!io)
        return -1;
    slot &= 1;
    const struct wattdog_nn_weights *w = bpf_map_lookup_elem(&nn_weights_map, &slot);
    if (!w)
        return -1;

    s64 out0 = (s64)w->b2[0] << WATTDOG_NN_SHIFT;
    s64 out1 = (s64)w->b2[1] << WATTDOG_NN_SHIFT;
    s64 out2 = (s64)w->b2[2] << WATTDOG_NN_SHIFT;
    s64 out3 = (s64)w->b2[3] << WATTDOG_NN_SHIFT;
    u32 j;

    bpf_for(j, 0, WATTDOG_NN_HIDDEN) {
        s64 acc = (s64)w->b1[j] << WATTDOG_NN_SHIFT;
        #pragma unroll
        for (int i = 0; i < WATTDOG_NN_IN; i++) {
            acc += (s64)w->w1[j][i] * (s64)io->feat[i];
        }
        s32 h = relu_branchless((s32)(acc >> WATTDOG_NN_SHIFT));
        out0 += (s64)w->w2[0][j] * (s64)h;
        out1 += (s64)w->w2[1][j] * (s64)h;
        out2 += (s64)w->w2[2][j] * (s64)h;
        out3 += (s64)w->w2[3][j] * (s64)h;
    }

    io->out[0] = clamp_s32((s32)(out0 >> WATTDOG_NN_SHIFT), -2048, 2048);
    io->out[1] = clamp_s32((s32)(out1 >> WATTDOG_NN_SHIFT), -2048, 2048);
    io->out[2] = clamp_s32((s32)(out2 >> WATTDOG_NN_SHIFT), -2048, 2048);
    io->out[3] = clamp_s32((s32)(out3 >> WATTDOG_NN_SHIFT), -2048, 2048);
    return 0;
}

struct feat_args {
    u64 now;
    u64 wake_flags;
    u64 ewma_run_ns;
    u64 ewma_sleep_ns;
    u64 last_run_ns;
    s32 cpu;
    s32 waker_cpu;
    u32 weight;
    u32 in_tick;
    u32 has_tctx;
};

struct policy_out {
    u32 perf_target;
    s32 pack_bias;
    u64 slice_ns;
    u32 cluster_cap;
    u32 quarantined;
};

/*
 * Build the 12 normalized Q10 [0..1024] input features for the in-kernel NN.
 * Global (__hidden) BPF subprogram -> verified ONCE independently of callers!
 */
__noinline int wattdog_build_features(struct feat_args *a, struct nn_io *io)
{
    if (!a || !io)
        return -1;
    struct wattdog_nn_ctrl *ctrl = get_ctrl();
    if (!ctrl)
        return -1;

    s32 cpu = a->cpu;
    s32 waker_cpu = a->waker_cpu;
    u64 wake_flags = a->wake_flags;
    u64 now = a->now;
    bool in_tick = a->in_tick != 0;

    struct cpu_rt_state *cst = get_cpu_state(cpu);
    s32 sib = get_smt_sibling(cpu);
    struct cpu_rt_state *sib_st = get_cpu_state(sib);

    /* f[0]: CPU utilization EWMA [0..1024] with idle decay & in-flight run boost */
    u32 util = cst ? cst->ewma_util : 256;
    if (cst) {
        if (cst->is_busy && now > cst->run_start_ns) {
            u64 inflight_ns = now - cst->run_start_ns;
            if (inflight_ns > 2000000ULL) {
                u32 ramp = inflight_ns > 8000000ULL ? 1024 : (u32)(inflight_ns >> 13);
                if (ramp > util)
                    util = (util + ramp) >> 1;
            }
        } else if (!cst->is_busy && cst->last_stop_ns > 0 && now > cst->last_stop_ns) {
            u64 idle_ns = now - cst->last_stop_ns;
            if (idle_ns > 64000000ULL)
                util >>= 3;
            else if (idle_ns > 16000000ULL)
                util >>= 2;
            else if (idle_ns > 4000000ULL)
                util >>= 1;
        }
    }
    util = clamp_u32(util, 0, 1024);

    /* f[1]: Combined Dual-DSQ runqueue pressure [0..1024] */
    s32 qlen = scx_bpf_dsq_nr_queued(PACK_DSQ) + scx_bpf_dsq_nr_queued(SPREAD_DSQ);
    u32 runq_pressure = qlen > 0 ? clamp_u32((u32)qlen * 128, 0, 1024) : 0;

    /* f[2]: Per-CPU wakeup frequency EWMA [0..1024] */
    u32 wake_rate = cst ? cst->ewma_wake_rate : 128;

    /* f[3]: Task burst duty ratio & f[11]: sustained multi-ms compute burst stability */
    u32 duty = 512;
    u32 burst_stab = 0;
    if (a->has_tctx) {
        u64 r_ns = a->ewma_run_ns;
        if (in_tick && a->last_run_ns > 0 && now > a->last_run_ns) {
            u64 cur_run = now - a->last_run_ns;
            if (cur_run > r_ns)
                r_ns = cur_run;
        }
        u64 r = r_ns >> 10;                /* ~us */
        u64 s = a->ewma_sleep_ns >> 10;    /* ~us */
        if (r > 0 || s > 0) {
            u64 denom = r + s + 1;
            u64 ratio = (r << 10) / denom;
            duty = clamp_u32((u32)ratio, 0, 1024);
        }
        /* 0 for <500us micro-bursts, ramps linearly to 1024 at >=4.5ms sustained compute */
        if (r > 512)
            burst_stab = clamp_u32((u32)((r - 512) >> 2), 0, 1024);
    }

    /* f[4]: Recent wakeup-to-dispatch latency on this CPU (0..4096us -> 0..1024) */
    u32 lat_us = cst ? cst->ewma_lat_us : 0;
    u32 lat_feat = clamp_u32(lat_us >> 2, 0, 1024);

    /* f[5]: Fraction of system CPUs currently active [0..1024] */
    u32 nr = ctrl->nr_cpus > 0 ? ctrl->nr_cpus : 1;
    s64 act = active_cpus_approx;
    if (act < 0)
        act = 0;
    u32 active_ratio = clamp_u32((u32)(((u64)act << 10) / nr), 0, 1024);

    /* f[6]: SMT sibling already busy? (1024 = packing here avoids waking a C3 core) */
    u32 sib_busy = (sib_st && sib_st->is_busy) ? 1024 : 0;

    /* f[7]: Latency-sensitive / synchronous wakeup hint (genuine SCX_WAKE_SYNC or high-priority burst;
     * do NOT misclassify normal-priority idle timer daemons as sync so they pack onto Core 0!) */
    u32 is_sync = (wake_flags & SCX_WAKE_SYNC) ? 1024 : 0;
    if (!is_sync && !in_tick && a->weight > 100 && a->has_tctx &&
        a->ewma_run_ns < 500000ULL && a->ewma_sleep_ns > 1000000ULL)
        is_sync = 768;

    /* f[8]: Live AC/Battery + Thermal pressure from userspace [0..1024] */
    u32 pwr_pressure = clamp_u32(ctrl->power_pressure, 0, 1024);

    /* f[9]: Normalized Linux task priority weight */
    u32 w = a->weight;
    u32 prio_norm;
    if (w <= 100) {
        prio_norm = (w * 512) / 100;
    } else {
        prio_norm = 512 + clamp_u32(((w - 100) * 512) / 900, 0, 512);
    }
    prio_norm = clamp_u32(prio_norm, 0, 1024);

    /* f[10]: Waker-core / IPC cache affinity (1024 = same physical core, 640 = same LLC sync wake) */
    u32 waker_aff = 0;
    if (!in_tick && waker_cpu >= 0) {
        if (waker_cpu == cpu || waker_cpu == sib)
            waker_aff = 1024;
        else if ((wake_flags & SCX_WAKE_SYNC) && get_llc_id(waker_cpu) == get_llc_id(cpu))
            waker_aff = 640;
    }

    io->feat[0] = (s32)util;
    io->feat[1] = (s32)runq_pressure;
    io->feat[2] = (s32)wake_rate;
    io->feat[3] = (s32)duty;
    io->feat[4] = (s32)lat_feat;
    io->feat[5] = (s32)active_ratio;
    io->feat[6] = (s32)sib_busy;
    io->feat[7] = (s32)is_sync;
    io->feat[8] = (s32)pwr_pressure;
    io->feat[9] = (s32)prio_norm;
    io->feat[10] = (s32)waker_aff;
    io->feat[11] = (s32)burst_stab;
    return 0;
}

static __always_inline u64 map_nn_slice(const struct wattdog_nn_ctrl *ctrl, s32 out_slice)
{
    u64 smin = ctrl->slice_min_ns > 0 ? ctrl->slice_min_ns : 1500000ULL;
    u64 smax = ctrl->slice_max_ns >= smin ? ctrl->slice_max_ns : 14000000ULL;
    s32 raw = clamp_s32(out_slice + 512, 0, 1024);
    u64 span = smax - smin;
    return smin + ((span * (u64)raw) >> 10);
}

/*
 * Map NN out[3] (cluster_width) to a live active CPU cluster ceiling [2 .. nr_cpus].
 * Allows the neural network itself to keep 6-7 cores asleep in deep C3 during idle/mixed
 * work while instantly unlocking all cores for sustained compute bursts!
 */
static __always_inline u32 map_nn_cluster_cap(const struct wattdog_nn_ctrl *ctrl, s32 out_cluster)
{
    u32 nr = ctrl->nr_cpus > 0 ? ctrl->nr_cpus : 1;
    if (nr <= 2)
        return nr;
    s32 raw = clamp_s32(out_cluster + 512, 0, 1024);
    u32 min_cap = 2;
    u32 span = nr - min_cap;
    u32 cap = min_cap + (((u32)raw * span + 512) >> 10);
    /* Round up to even count on SMT systems so both siblings of an awake physical core are used */
    if ((cap & 1) && cap < nr)
        cap++;
    cap = clamp_u32(cap, min_cap, nr);
    /* Respect hard profile cap if set and tighter than NN output (except when NN demands >= 62% wide compute) */
    if (ctrl->active_cpu_cap > 0 && ctrl->active_cpu_cap < cap && raw < 640)
        cap = ctrl->active_cpu_cap;
    return cap;
}

static __always_inline void apply_cpuperf(s32 cpu, u32 perf, struct wattdog_cpu_stats *st)
{
    if (bpf_ksym_exists(scx_bpf_cpuperf_set))
        scx_bpf_cpuperf_set(cpu, perf);

    struct cpu_rt_state *cst = get_cpu_state(cpu);
    if (cst)
        cst->last_perf = perf;

    if (st) {
        st->perf_sum += perf;
        st->perf_samples++;
        st->last_perf = perf;
    }
}

static __always_inline void record_nn_xray(
    struct wattdog_cpu_stats *st,
    const s32 feat[WATTDOG_NN_IN],
    const s32 out[WATTDOG_NN_OUT],
    u64 slice_ns,
    u32 cluster_cap)
{
    if (!st)
        return;

    st->nn_inferences++;
    st->last_pack_bias = clamp_s32(out[1], -1024, 1024);
    st->last_slice_us = (u32)(slice_ns >> 10);
    st->last_cluster_cap = cluster_cap;
    st->slice_sum_ns += slice_ns;
    st->slice_samples++;
    st->cluster_sum += cluster_cap;
    st->cluster_samples++;

    #pragma unroll
    for (int i = 0; i < WATTDOG_NN_IN; i++)
        st->last_feat[i] = feat[i];
    #pragma unroll
    for (int k = 0; k < WATTDOG_NN_OUT; k++)
        st->last_out[k] = out[k];
}

/*
 * Global (__hidden) NN decision pipeline: maps NN outputs to cpuperf, pack_bias,
 * slice, and cluster_cap, applies quarantine/exempt/guardrail overrides, and records X-ray.
 * Verified ONCE in isolation so wattdog_select_cpu stays tiny (<5k verifier insns).
 */
__noinline int wattdog_eval_policy(struct feat_args *a, struct nn_io *io, u32 tgid, struct policy_out *po)
{
    if (!a || !io || !po)
        return -1;
    struct wattdog_nn_ctrl *ctrl = get_ctrl();
    if (!ctrl)
        return -1;

    u32 pmin = clamp_u32(ctrl->perf_min, 64, SCX_CPUPERF_ONE);
    u32 pmax = clamp_u32(ctrl->perf_max, pmin, SCX_CPUPERF_ONE);
    s32 raw_perf = clamp_s32(io->out[0] + 512, 0, 1024);
    u32 perf_target = pmin + (((u32)raw_perf * (pmax - pmin)) >> 10);
    s32 pack_bias = clamp_s32(io->out[1], -1024, 1024);
    u64 slice_ns = map_nn_slice(ctrl, io->out[2]);
    u32 cluster_cap = map_nn_cluster_cap(ctrl, io->out[3]);
    u32 quarantined = 0;

    if (!a->in_tick) {
        u32 *pol_ptr = bpf_map_lookup_elem(&pid_policy_map, &tgid);
        u32 pid_pol = pol_ptr ? *pol_ptr : WATTDOG_PID_POLICY_NORMAL;

        /* Chatty/batch background quarantine: catches nice>0 batch tasks AND high-frequency
         * (>333Hz, sleep<3ms) non-sync background pollers at ANY CPU frequency, while NEVER
         * falsely quarantining crisp foreground UI/audio timers (>=3ms sleep or SCX_WAKE_SYNC). */
        bool low_prio_bg = a->weight < 100 && !(a->wake_flags & SCX_WAKE_SYNC);
        bool fast_poller_bg = !(a->wake_flags & SCX_WAKE_SYNC) &&
            a->weight <= 100 &&
            a->has_tctx &&
            a->ewma_sleep_ns > 0 &&
            a->ewma_sleep_ns < 3000000ULL &&
            a->ewma_run_ns > 0 &&
            a->ewma_run_ns < 2500000ULL &&
            io->feat[3] < 448;
        bool auto_chatty = ctrl->quarantine_enabled &&
            pid_pol == WATTDOG_PID_POLICY_NORMAL &&
            (low_prio_bg || fast_poller_bg);

        if (pid_pol == WATTDOG_PID_POLICY_QUARANTINE || auto_chatty) {
            quarantined = 1;
            pack_bias = 1024;
            perf_target = pmin;
            if (ctrl->slice_max_ns > 0)
                slice_ns = ctrl->slice_max_ns;
        } else if (pid_pol == WATTDOG_PID_POLICY_EXEMPT) {
            pack_bias = -1024;
            cluster_cap = ctrl->nr_cpus;
            if (perf_target < pmax)
                perf_target = pmax;
        }
    }

    struct cpu_rt_state *cst = get_cpu_state(a->cpu);
    struct wattdog_cpu_stats *st = get_cpu_stats();
    u64 guard_us = ctrl->lat_guard_ns >> 10;
    if (cst && guard_us > 0 && cst->ewma_lat_us > guard_us) {
        quarantined = 0;
        perf_target = SCX_CPUPERF_ONE;
        pack_bias = -1024;
        cluster_cap = ctrl->nr_cpus;
        slice_ns = ctrl->slice_min_ns > 0 ? ctrl->slice_min_ns : 1500000ULL;
        if (st)
            st->lat_guard_trips++;
    }

    live_cluster_cap = cluster_cap;
    record_nn_xray(st, io->feat, io->out, slice_ns, cluster_cap);

    po->perf_target = perf_target;
    po->pack_bias = pack_bias;
    po->slice_ns = slice_ns;
    po->cluster_cap = cluster_cap;
    po->quarantined = quarantined;
    return 0;
}

/*
 * C-State-Aware Warm-Core Packing inside the NN's dynamic cluster ceiling.
 * Single-pass scan (works for both adjacent-SMT AMD and strided-SMT Intel) +
 * O(1) bitmask spillover via scx_bpf_pick_idle_cpu().
 * - Prefers an idle SMT sibling on an already-awake C0 core (0us wake latency, 0 C3 exits!)
 * - Otherwise picks the WARMEST idle CPU (most recent last_stop_ns -> still in C1/C2 1-18us
 *   instead of cold C3 350us!) inside [start_cpu .. cap_limit), keeping upper cores in CC6/C3!
 * - `start_cpu = 2` isolates crisp foreground UI onto Core 1 when Core 0 is actively running
 *   quarantined background batch work.
 */
static __always_inline s32 pick_packed_cpu(
    struct task_struct *p,
    s32 prev_cpu,
    u32 nr_cpus,
    u32 start_cpu,
    u32 active_cpu_cap,
    bool prefer_clean_core,
    bool strict_quarantine,
    bool allow_spill_fast,
    bool *is_idle,
    bool *kept_in_cap)
{
    s32 prev_llc = get_llc_id(prev_cpu);
    u32 full_limit = nr_cpus > MAX_PACK_SCAN ? MAX_PACK_SCAN : nr_cpus;
    u32 cap_limit = (active_cpu_cap > 0 && active_cpu_cap < full_limit)
        ? active_cpu_cap
        : full_limit;
    if (start_cpu >= cap_limit)
        start_cpu = 0;

    /* 1. Fast path: prev_cpu within [start_cpu .. cap_limit) & idle -> reuse warm L1/L2 */
    if (prev_cpu >= (s32)start_cpu && (u32)prev_cpu < cap_limit) {
        s32 prev_sib = get_smt_sibling(prev_cpu);
        struct cpu_rt_state *prev_sib_st = get_cpu_state(prev_sib);
        bool sib_busy = prev_sib_st && prev_sib_st->is_busy;
        bool want_prev = prefer_clean_core ? !sib_busy : sib_busy;
        if (want_prev &&
            bpf_cpumask_test_cpu(prev_cpu, p->cpus_ptr) &&
            scx_bpf_test_and_clear_cpu_idle(prev_cpu)) {
            *is_idle = true;
            *kept_in_cap = cap_limit < full_limit;
            return prev_cpu;
        }
    }

    /* 2. Single-pass warm-core scan inside [start_cpu .. cap_limit):
     *    tracks the most recently active idle CPU (largest last_stop_ns -> C1/C2 warm!). */
    s32 warmest_idle = -1;
    u64 warmest_stop_ns = 0;
    u32 c;
    bpf_for(c, start_cpu, cap_limit) {
        struct wattdog_cpu_topo *topo = get_cpu_topo((s32)c);
        if (!topo || topo->llc_id != prev_llc)
            continue;
        struct cpu_rt_state *cst = get_cpu_state((s32)c);
        s32 sib = topo->smt_sibling;

        if (cst && cst->is_busy) {
            if (!prefer_clean_core && sib >= (s32)start_cpu &&
                bpf_cpumask_test_cpu(sib, p->cpus_ptr) &&
                scx_bpf_test_and_clear_cpu_idle(sib)) {
                *is_idle = true;
                *kept_in_cap = cap_limit < full_limit;
                return sib;
            }
            continue;
        }

        struct cpu_rt_state *sst = get_cpu_state(sib);
        bool sib_busy = sst && sst->is_busy;
        if (!prefer_clean_core && sib_busy &&
            bpf_cpumask_test_cpu(c, p->cpus_ptr) &&
            scx_bpf_test_and_clear_cpu_idle((s32)c)) {
            *is_idle = true;
            *kept_in_cap = cap_limit < full_limit;
            return (s32)c;
        }

        if (bpf_cpumask_test_cpu(c, p->cpus_ptr)) {
            u64 stop_ns = cst ? cst->last_stop_ns : 0;
            if (warmest_idle < 0 || stop_ns > warmest_stop_ns) {
                warmest_idle = (s32)c;
                warmest_stop_ns = stop_ns;
            }
        }
    }

    /* 3. Claim warmest idle CPU inside cluster (avoids 350us C3 cold exit!) */
    if (warmest_idle >= 0 && scx_bpf_test_and_clear_cpu_idle(warmest_idle)) {
        *is_idle = true;
        *kept_in_cap = cap_limit < full_limit;
        return warmest_idle;
    }

    /* 4. If all capped CPUs are busy and PACK_DSQ isn't backed up, stay in cluster instead of waking C3 cores
     *    (skipped for crisp UI bursts so interactive latency never queues behind a busy cluster). */
    if (cap_limit < full_limit && !prefer_clean_core && !allow_spill_fast) {
        s32 pack_q = scx_bpf_dsq_nr_queued(PACK_DSQ);
        s32 spill_thresh = strict_quarantine ? 6 : 3;
        if (pack_q < spill_thresh && bpf_cpumask_test_cpu(start_cpu, p->cpus_ptr)) {
            *kept_in_cap = true;
            return (prev_cpu >= (s32)start_cpu && (u32)prev_cpu < cap_limit) ? prev_cpu : (s32)start_cpu;
        }
    }

    /* 5. O(1) Spillover across full system (works on any core count) */
    s32 spill = scx_bpf_pick_idle_cpu(p->cpus_ptr, 0);
    if (spill >= 0) {
        *is_idle = true;
        return spill;
    }

    return prev_cpu;
}

/*
 * Latency-first spread: preserve L2 cache if prev_cpu's physical core is idle,
 * otherwise grab a fully idle physical core via SCX_PICK_IDLE_CORE.
 */
static __always_inline s32 pick_spread_cpu(
    struct task_struct *p,
    s32 prev_cpu,
    u64 wake_flags,
    bool *is_idle)
{
    s32 prev_sib = get_smt_sibling(prev_cpu);
    struct cpu_rt_state *prev_sib_st = get_cpu_state(prev_sib);
    if ((!prev_sib_st || !prev_sib_st->is_busy) &&
        bpf_cpumask_test_cpu(prev_cpu, p->cpus_ptr) &&
        scx_bpf_test_and_clear_cpu_idle(prev_cpu)) {
        *is_idle = true;
        return prev_cpu;
    }

    s32 idle_core = scx_bpf_pick_idle_cpu(p->cpus_ptr, SCX_PICK_IDLE_CORE);
    if (idle_core >= 0) {
        *is_idle = true;
        return idle_core;
    }

    return scx_bpf_select_cpu_dfl(p, prev_cpu, wake_flags, is_idle);
}

s32 BPF_STRUCT_OPS(wattdog_select_cpu, struct task_struct *p, s32 prev_cpu, u64 wake_flags)
{
    struct wattdog_nn_ctrl *ctrl = get_ctrl();
    struct wattdog_cpu_stats *st = get_cpu_stats();
    struct task_ctx *tctx = bpf_task_storage_get(&task_ctx_map, p, 0, BPF_LOCAL_STORAGE_GET_F_CREATE);
    u64 now = bpf_ktime_get_ns();
    s32 waker_cpu = (s32)bpf_get_smp_processor_id();
    bool is_idle = false;
    s32 cpu = prev_cpu;

    /* Update per-CPU wakeup EWMA */
    struct cpu_rt_state *prev_st = get_cpu_state(prev_cpu);
    if (prev_st) {
        u64 dt = now > prev_st->last_wake_ns ? (now - prev_st->last_wake_ns) : 1000000ULL;
        u32 inst_rate = dt < 100000ULL ? 1024 : clamp_u32((u32)(102400000ULL / dt), 0, 1024);
        prev_st->ewma_wake_rate = (prev_st->ewma_wake_rate * 7 + inst_rate) >> 3;
        prev_st->last_wake_ns = now;
    }

    if (tctx) {
        if (tctx->last_stop_ns > 0 && now > tctx->last_stop_ns) {
            u64 sleep_ns = now - tctx->last_stop_ns;
            if (sleep_ns > 1000000000ULL)
                sleep_ns = 1000000000ULL;
            tctx->ewma_sleep_ns = (tctx->ewma_sleep_ns * 3 + sleep_ns) >> 2;
        }
        tctx->sync_wake = (wake_flags & SCX_WAKE_SYNC) ? 1 : 0;
    }

    if (st)
        st->wakeups++;

    u32 perf_target = SCX_CPUPERF_ONE;
    s32 pack_bias = 0;
    u64 slice_ns = SCX_SLICE_DFL;
    u32 cluster_cap = ctrl ? ctrl->nr_cpus : 16;
    bool packed_decision = false;
    bool quarantined_decision = false;

    if (ctrl && ctrl->nn_enabled) {
        struct feat_args fa = {
            .now = now,
            .wake_flags = wake_flags,
            .ewma_run_ns = tctx ? tctx->ewma_run_ns : 0,
            .ewma_sleep_ns = tctx ? tctx->ewma_sleep_ns : 0,
            .last_run_ns = tctx ? tctx->last_run_ns : 0,
            .cpu = prev_cpu,
            .waker_cpu = waker_cpu,
            .weight = p->scx.weight,
            .in_tick = 0,
            .has_tctx = tctx ? 1 : 0,
        };
        struct nn_io io = {};
        struct policy_out po = {};
        if (wattdog_build_features(&fa, &io) == 0 &&
            wattdog_nn_infer(ctrl->active_slot & 1, &io) == 0 &&
            wattdog_eval_policy(&fa, &io, p->tgid, &po) == 0) {
            perf_target = po.perf_target;
            pack_bias = po.pack_bias;
            slice_ns = po.slice_ns;
            cluster_cap = po.cluster_cap;
            quarantined_decision = po.quarantined != 0;
        }

        s32 qlen = scx_bpf_dsq_nr_queued(PACK_DSQ) + scx_bpf_dsq_nr_queued(SPREAD_DSQ);
        bool lat_calm = !prev_st || ctrl->lat_guard_ns == 0 ||
            prev_st->ewma_lat_us < ((ctrl->lat_guard_ns >> 10) >> 1);

        /* Fast-path 1: Zero-IPI Same-CPU Sync IPC Handoff!
         * When a synchronous wake occurs (`SCX_WAKE_SYNC`), the waker is about to sleep
         * immediately (pipe/futex/mpsc/Wayland/PipeWire). If the waker is a short-burst
         * IPC task (not a 100% CPU hog) and queues are empty, hand off directly onto
         * `waker_cpu`'s SCX_DSQ_LOCAL: ZERO IPI, ZERO SMT wake, 100% warm L1 hit, and
         * 15/16 CPUs stay in deep C3! Otherwise fall back to waker's idle SMT sibling. */
        bool ipc_placed = false;
        if (!quarantined_decision && (wake_flags & SCX_WAKE_SYNC) && lat_calm && qlen < 4 &&
            tctx && tctx->ewma_run_ns > 0 && tctx->ewma_run_ns < 500000ULL) {
            struct cpu_rt_state *waker_st = get_cpu_state(waker_cpu);
            s32 w_sib = get_smt_sibling(waker_cpu);
            if (qlen == 0 && waker_st && waker_st->cur_task_duty < 512 &&
                bpf_cpumask_test_cpu(waker_cpu, p->cpus_ptr)) {
                cpu = waker_cpu;
                is_idle = true; /* forces direct SCX_DSQ_LOCAL insert on waker_cpu */
                packed_decision = true;
                ipc_placed = true;
                if (st) {
                    st->ipc_colocated++;
                    st->parked_saves++;
                }
            } else if (w_sib >= 0 &&
                bpf_cpumask_test_cpu(w_sib, p->cpus_ptr) &&
                scx_bpf_test_and_clear_cpu_idle(w_sib)) {
                cpu = w_sib;
                is_idle = true;
                packed_decision = true;
                ipc_placed = true;
                if (st) {
                    st->ipc_colocated++;
                    st->parked_saves++;
                }
            } else if (bpf_cpumask_test_cpu(waker_cpu, p->cpus_ptr) &&
                       scx_bpf_test_and_clear_cpu_idle(waker_cpu)) {
                cpu = waker_cpu;
                is_idle = true;
                packed_decision = true;
                ipc_placed = true;
                if (st) {
                    st->ipc_colocated++;
                    st->parked_saves++;
                }
            }
        }

        if (quarantined_decision)
            last_quarantine_ns = now;

        if (!ipc_placed) {
            bool fresh_parallel = !quarantined_decision &&
                tctx && tctx->ewma_run_ns == 0 && tctx->ewma_sleep_ns == 0 &&
                active_cpus_approx >= 1;
            bool crisp_ui = !quarantined_decision && tctx &&
                tctx->ewma_run_ns > 0 && tctx->ewma_run_ns < 450000ULL &&
                tctx->ewma_sleep_ns >= 2500000ULL;
            if (!fresh_parallel && (quarantined_decision || pack_bias > 0 || crisp_ui) && qlen < 4) {
                bool kept_in_cap = false;
                u32 qcap = ctrl->nr_cpus >= 2 ? 2 : 1;
                bool core0_dirty = last_quarantine_ns > 0 && now > last_quarantine_ns &&
                    (now - last_quarantine_ns) < 50000000ULL;
                u32 start_cpu = 0;
                u32 eff_cap = cluster_cap;
                bool clean_pref = false;
                if (quarantined_decision) {
                    eff_cap = qcap;
                } else if (crisp_ui) {
                    /* Warm-C0 Anchor:
                     * Keep crisp UI bursts tightly on Core 0 (CPUs 0..1) so Core 0 stays
                     * warm in C0/C1/C2 (0-18us wake instead of 350us C3 cold exit!) and
                     * Cores 1..7 (7/8 physical cores!) remain in uninterrupted deep C3!
                     * When Core 0 is busy running a quarantined batch task, preempt-kick it
                     * directly on already-awake C0 Core 0 instead of waking cold Core 1! */
                    start_cpu = 0;
                    eff_cap = qcap;
                    clean_pref = false;
                    if (core0_dirty && bpf_cpumask_test_cpu(0, p->cpus_ptr)) {
                        /* Prefer idle SMT sibling on already-awake Core 0; if both busy, kick CPU 0 */
                        s32 sib0 = get_smt_sibling(0);
                        if (sib0 >= 0 && bpf_cpumask_test_cpu(sib0, p->cpus_ptr) &&
                            scx_bpf_test_and_clear_cpu_idle(sib0)) {
                            cpu = sib0;
                            is_idle = true;
                            packed_decision = true;
                            if (st)
                                st->parked_saves++;
                            goto cpu_picked;
                        } else if (scx_bpf_test_and_clear_cpu_idle(0)) {
                            cpu = 0;
                            is_idle = true;
                            packed_decision = true;
                            if (st)
                                st->parked_saves++;
                            goto cpu_picked;
                        } else {
                            cpu = 0;
                            is_idle = true;
                            packed_decision = true;
                            scx_bpf_kick_cpu(0, SCX_KICK_PREEMPT);
                            if (st) {
                                st->parked_saves++;
                                st->preempt_kicks++;
                            }
                            goto cpu_picked;
                        }
                    }
                }
                cpu = pick_packed_cpu(
                    p, prev_cpu, ctrl->nr_cpus, start_cpu, eff_cap,
                    clean_pref, quarantined_decision, crisp_ui, &is_idle, &kept_in_cap);
                packed_decision = true;
                if (st) {
                    if (quarantined_decision)
                        st->quarantined++;
                    if (kept_in_cap)
                        st->parked_saves++;
                }
            } else {
                cpu = pick_spread_cpu(p, prev_cpu, wake_flags, &is_idle);
                packed_decision = false;
            }
        }
    } else {
        cpu = scx_bpf_select_cpu_dfl(p, prev_cpu, wake_flags, &is_idle);
    }

cpu_picked:

    if (tctx) {
        tctx->last_packed = packed_decision ? 1 : 0;
        tctx->last_quarantined = quarantined_decision ? 1 : 0;
        tctx->last_slice_ns = slice_ns;
    }

    if (st) {
        if (packed_decision)
            st->packed++;
        else
            st->spread++;
    }

    apply_cpuperf(cpu, perf_target, st);

    if (is_idle) {
        if (tctx)
            tctx->enqueued_ns = now;
        scx_bpf_dsq_insert(p, SCX_DSQ_LOCAL, slice_ns, 0);
    }

    return cpu;
}

void BPF_STRUCT_OPS(wattdog_enqueue, struct task_struct *p, u64 enq_flags)
{
    struct wattdog_nn_ctrl *ctrl = get_ctrl();
    struct task_ctx *tctx = bpf_task_storage_get(&task_ctx_map, p, 0, BPF_LOCAL_STORAGE_GET_F_CREATE);
    u64 now = bpf_ktime_get_ns();
    u64 slice_ns = SCX_SLICE_DFL;

    if (tctx && tctx->last_slice_ns > 0) {
        slice_ns = tctx->last_slice_ns;
    } else if (ctrl && ctrl->slice_min_ns > 0 && ctrl->slice_max_ns >= ctrl->slice_min_ns) {
        slice_ns = (ctrl->slice_min_ns + ctrl->slice_max_ns) >> 1;
    }

    if (tctx)
        tctx->enqueued_ns = now;

    /* Zero-Migration Local Compute Continuation:
     * When a non-packed, non-quarantined compute thread simply exhausted its slice on
     * its own clean physical core (`!(enq_flags & SCX_ENQ_WAKEUP)`) and no other tasks
     * are waiting in SPREAD_DSQ, keep it on SCX_DSQ_LOCAL (zero migration, zero global
     * lock, zero cold C3 core wakes, 100% L1/L2 cache hit!). */
    if (!(enq_flags & SCX_ENQ_WAKEUP) && tctx && !tctx->last_packed && !tctx->last_quarantined &&
        scx_bpf_dsq_nr_queued(SPREAD_DSQ) == 0) {
        s32 cur_cpu = scx_bpf_task_cpu(p);
        s32 sib = get_smt_sibling(cur_cpu);
        struct cpu_rt_state *sib_st = get_cpu_state(sib);
        if (!sib_st || !sib_st->is_busy || sib_st->cur_task_duty <= 512) {
            scx_bpf_dsq_insert(p, SCX_DSQ_LOCAL, slice_ns, enq_flags);
            return;
        }
    }

    /* Fair vtime with bounded interactive credit */
    u64 vtime = p->scx.dsq_vtime;
    u64 min_vtime = vtime_now > slice_ns ? (vtime_now - slice_ns) : 0;
    if (vtime < min_vtime)
        vtime = min_vtime;

    bool is_interactive = tctx && (tctx->sync_wake || tctx->ewma_run_ns < 500000ULL);
    if (is_interactive && vtime > (slice_ns >> 2))
        vtime -= (slice_ns >> 2);

    /* Route packed/quarantined tasks into PACK_DSQ so sleeping upper cores never steal them;
     * route spread/compute/latency-critical tasks into SPREAD_DSQ for immediate any-core pickup. */
    u64 target_dsq = (tctx && (tctx->last_packed || tctx->last_quarantined) && !is_interactive)
        ? PACK_DSQ
        : SPREAD_DSQ;
    scx_bpf_dsq_insert_vtime(p, target_dsq, slice_ns, vtime, enq_flags);

    /* If a sustained spread/compute task enters SPREAD_DSQ while a physical core is idle,
     * wake that idle core immediately (never wake sleeping C3 cores for packed/interactive bursts). */
    if (target_dsq == SPREAD_DSQ && !is_interactive && tctx &&
        !tctx->last_packed && !tctx->last_quarantined && ctrl && ctrl->nn_enabled) {
        s32 idle_c = scx_bpf_pick_idle_cpu(p->cpus_ptr, SCX_PICK_IDLE_CORE);
        if (idle_c >= 0)
            scx_bpf_kick_cpu(idle_c, SCX_KICK_IDLE);
    }

    /* Targeted preempt kick when an urgent interactive task waits behind heavy compute */
    if (ctrl && ctrl->nn_enabled && (is_interactive || p->scx.weight > 150)) {
        s32 qlen = scx_bpf_dsq_nr_queued(SPREAD_DSQ);
        s32 prev_cpu = scx_bpf_task_cpu(p);
        struct cpu_rt_state *cst = get_cpu_state(prev_cpu);
        if (qlen >= 1 && qlen <= 4 && cst && cst->is_busy && cst->cur_task_duty > 768) {
            scx_bpf_kick_cpu(prev_cpu, SCX_KICK_PREEMPT);
            struct wattdog_cpu_stats *st = get_cpu_stats();
            if (st)
                st->preempt_kicks++;
        }
    }
}

void BPF_STRUCT_OPS(wattdog_dispatch, s32 cpu, struct task_struct *prev)
{
    /* 1. Any CPU immediately services SPREAD_DSQ (peak parallel compute & crisp UI) */
    if (scx_bpf_dsq_move_to_local(SPREAD_DSQ, 0))
        return;

    /* 2. Only CPUs inside the NN's live active cluster pull from PACK_DSQ,
     *    keeping sleeping upper C3/C6 cores undisturbed (with >=6 spillover safety guard). */
    u32 cap = live_cluster_cap;
    if (cap < 2)
        cap = 2;
    if ((u32)cpu < cap || scx_bpf_dsq_nr_queued(PACK_DSQ) >= 6)
        scx_bpf_dsq_move_to_local(PACK_DSQ, 0);
}

void BPF_STRUCT_OPS(wattdog_running, struct task_struct *p)
{
    s32 cpu = scx_bpf_task_cpu(p);
    u64 now = bpf_ktime_get_ns();
    struct cpu_rt_state *cst = get_cpu_state(cpu);
    struct wattdog_cpu_stats *st = get_cpu_stats();
    struct task_ctx *tctx = bpf_task_storage_get(&task_ctx_map, p, 0, BPF_LOCAL_STORAGE_GET_F_CREATE);

    if (p->scx.dsq_vtime > vtime_now)
        vtime_now = p->scx.dsq_vtime;

    u64 lat_ns = 0;
    u32 task_duty = 512;
    if (tctx) {
        if (tctx->enqueued_ns > 0 && now > tctx->enqueued_ns) {
            lat_ns = now - tctx->enqueued_ns;
            if (lat_ns > 1000000000ULL)
                lat_ns = 1000000000ULL;
        }
        tctx->last_run_ns = now;
        tctx->enqueued_ns = 0;
        u64 r = tctx->ewma_run_ns >> 10;
        u64 s = tctx->ewma_sleep_ns >> 10;
        if (r > 0 || s > 0)
            task_duty = clamp_u32((u32)((r << 10) / (r + s + 1)), 0, 1024);
    }

    if (cst) {
        if (!cst->is_busy) {
            cst->is_busy = 1;
            __sync_fetch_and_add(&active_cpus_approx, 1);
        }
        cst->run_start_ns = now;
        cst->cur_task_duty = task_duty;
        u32 lat_us = (u32)(lat_ns >> 10);
        if (lat_us > 65535)
            lat_us = 65535;
        cst->ewma_lat_us = (cst->ewma_lat_us * 7 + lat_us) >> 3;
    }

    if (st) {
        st->dispatches++;
        st->is_busy = 1;
        u32 b = lat_ns_to_bucket(lat_ns);
        if (b < WATTDOG_LAT_BUCKETS)
            st->lat_hist[b]++;
        st->last_lat_us = (u32)(lat_ns >> 10);
    }

    /* Race-free per-PID wakeup & max-latency diagnostics */
    u32 pid = p->tgid;
    struct wattdog_pid_stats *ps = bpf_map_lookup_elem(&pid_stats_map, &pid);
    if (!ps) {
        struct wattdog_pid_stats init = {};
        init.pid = pid;
        bpf_probe_read_kernel_str(init.comm, sizeof(init.comm), p->comm);
        init.wakeups = 1;
        init.max_lat_ns = lat_ns;
        if (tctx && tctx->last_packed)
            init.packed_cnt = 1;
        else
            init.spread_cnt = 1;
        if (tctx && tctx->last_quarantined)
            init.quarantined_cnt = 1;
        bpf_map_update_elem(&pid_stats_map, &pid, &init, BPF_ANY);
    } else {
        __sync_fetch_and_add(&ps->wakeups, 1);
        if (lat_ns > ps->max_lat_ns)
            ps->max_lat_ns = lat_ns;
        if (tctx && tctx->last_packed)
            __sync_fetch_and_add(&ps->packed_cnt, 1);
        else
            __sync_fetch_and_add(&ps->spread_cnt, 1);
        if (tctx && tctx->last_quarantined)
            __sync_fetch_and_add(&ps->quarantined_cnt, 1);
    }
}

void BPF_STRUCT_OPS(wattdog_stopping, struct task_struct *p, bool runnable)
{
    s32 cpu = scx_bpf_task_cpu(p);
    u64 now = bpf_ktime_get_ns();
    struct wattdog_nn_ctrl *ctrl = get_ctrl();
    struct cpu_rt_state *cst = get_cpu_state(cpu);
    struct wattdog_cpu_stats *st = get_cpu_stats();
    struct task_ctx *tctx = bpf_task_storage_get(&task_ctx_map, p, 0, 0);

    u64 run_ns = 0;
    if (tctx && tctx->last_run_ns > 0 && now > tctx->last_run_ns) {
        run_ns = now - tctx->last_run_ns;
        if (run_ns > 1000000000ULL)
            run_ns = 1000000000ULL;
        tctx->ewma_run_ns = (tctx->ewma_run_ns * 3 + run_ns) >> 2;
        tctx->last_stop_ns = now;
    }

    /* Advance task vtime weighted by task priority weight */
    u64 weight = p->scx.weight > 0 ? p->scx.weight : 100;
    p->scx.dsq_vtime += (run_ns * 100) / weight;

    if (cst) {
        if (cst->is_busy) {
            cst->is_busy = 0;
            __sync_fetch_and_sub(&active_cpus_approx, 1);
        }
        u64 total_ns = (cst->last_stop_ns > 0 && now > cst->last_stop_ns)
            ? (now - cst->last_stop_ns)
            : (run_ns + 1);
        if (total_ns < run_ns)
            total_ns = run_ns + 1;
        u32 inst_util = clamp_u32((u32)((run_ns << 10) / total_ns), 0, 1024);
        cst->ewma_util = (cst->ewma_util * 7 + inst_util) >> 3;
        cst->last_stop_ns = now;
    }

    if (st) {
        st->busy_ns += run_ns;
        st->is_busy = 0;
        if (cst)
            st->last_util = cst->ewma_util;
    }

    /* Idle-Entry Voltage Drop: when this CPU is going idle with no queued work,
     * immediately drop cpuperf to perf_min so voltage falls BEFORE entering C-state
     * (massive win under --guided-dvfs / schedutil!). */
    if (!runnable && ctrl && ctrl->nn_enabled &&
        scx_bpf_dsq_nr_queued(SPREAD_DSQ) == 0 &&
        scx_bpf_dsq_nr_queued(PACK_DSQ) == 0) {
        u32 pmin = clamp_u32(ctrl->perf_min, 64, SCX_CPUPERF_ONE);
        if (bpf_ksym_exists(scx_bpf_cpuperf_set))
            scx_bpf_cpuperf_set(cpu, pmin);
        if (cst)
            cst->last_perf = pmin;
    }

    u32 pid = p->tgid;
    struct wattdog_pid_stats *ps = bpf_map_lookup_elem(&pid_stats_map, &pid);
    if (ps)
        __sync_fetch_and_add(&ps->runtime_ns, run_ns);
}

/*
 * Periodic tick hook: re-runs the 12->20->4 in-kernel NN for sustained CPU-bound tasks
 * so compute phases ramp cpuperf, slice, and cluster_width smoothly on-the-fly.
 */
void BPF_STRUCT_OPS(wattdog_tick, struct task_struct *p)
{
    struct wattdog_nn_ctrl *ctrl = get_ctrl();
    if (!ctrl || !ctrl->nn_enabled)
        return;

    s32 cpu = scx_bpf_task_cpu(p);
    u64 now = bpf_ktime_get_ns();
    struct task_ctx *tctx = bpf_task_storage_get(&task_ctx_map, p, 0, 0);
    struct wattdog_cpu_stats *st = get_cpu_stats();

    struct feat_args fa = {
        .now = now,
        .wake_flags = 0,
        .ewma_run_ns = tctx ? tctx->ewma_run_ns : 0,
        .ewma_sleep_ns = tctx ? tctx->ewma_sleep_ns : 0,
        .last_run_ns = tctx ? tctx->last_run_ns : 0,
        .cpu = cpu,
        .waker_cpu = -1,
        .weight = p->scx.weight,
        .in_tick = 1,
        .has_tctx = tctx ? 1 : 0,
    };
    struct nn_io io = {};
    struct policy_out po = {};
    if (wattdog_build_features(&fa, &io) != 0 ||
        wattdog_nn_infer(ctrl->active_slot & 1, &io) != 0 ||
        wattdog_eval_policy(&fa, &io, p->tgid, &po) != 0)
        return;

    if (tctx) {
        tctx->last_slice_ns = po.slice_ns;
        /* Dynamically update routing flag during sustained compute so tasks immediately
         * migrate from PACK_DSQ -> SPREAD_DSQ across all physical cores! */
        tctx->last_packed = po.pack_bias > 0 ? 1 : 0;
        tctx->last_quarantined = po.quarantined ? 1 : 0;
    }
    struct cpu_rt_state *cur_cst = get_cpu_state(cpu);
    if (cur_cst)
        cur_cst->cur_task_duty = (u32)io.feat[3];

    /* Anti-SMT-contention rebalance: if a sustained compute thread shares a physical
     * core with another heavy compute thread AND a fully idle physical core exists,
     * wake the idle core and reschedule cleanly onto SPREAD_DSQ! */
    if (io.feat[11] >= 512 && po.pack_bias <= 0) {
        s32 sib = get_smt_sibling(cpu);
        struct cpu_rt_state *sib_st = get_cpu_state(sib);
        if (sib_st && sib_st->is_busy && sib_st->cur_task_duty > 640) {
            s32 idle_c = scx_bpf_pick_idle_cpu(p->cpus_ptr, SCX_PICK_IDLE_CORE);
            if (idle_c >= 0) {
                scx_bpf_kick_cpu(idle_c, SCX_KICK_IDLE);
                scx_bpf_kick_cpu(cpu, SCX_KICK_PREEMPT);
            }
        }
    }
    if (st)
        st->last_util = (u32)io.feat[0];

    apply_cpuperf(cpu, po.perf_target, st);
}

void BPF_STRUCT_OPS(wattdog_enable, struct task_struct *p)
{
    p->scx.dsq_vtime = vtime_now;
}

s32 BPF_STRUCT_OPS_SLEEPABLE(wattdog_init)
{
    s32 err = scx_bpf_create_dsq(PACK_DSQ, -1);
    if (err)
        return err;
    return scx_bpf_create_dsq(SPREAD_DSQ, -1);
}

void BPF_STRUCT_OPS(wattdog_exit, struct scx_exit_info *ei)
{
    UEI_RECORD(uei, ei);
}

SCX_OPS_DEFINE(wattdog_ops,
               .select_cpu  = (void *)wattdog_select_cpu,
               .enqueue     = (void *)wattdog_enqueue,
               .dispatch    = (void *)wattdog_dispatch,
               .running     = (void *)wattdog_running,
               .stopping    = (void *)wattdog_stopping,
               .tick        = (void *)wattdog_tick,
               .enable      = (void *)wattdog_enable,
               .init        = (void *)wattdog_init,
               .exit        = (void *)wattdog_exit,
               .name        = "wattdog");
