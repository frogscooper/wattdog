/*
 * wattdog.bpf.c — In-kernel sched_ext (eBPF) fixed-point neural network
 * for energy-efficient, latency-guarded CPU scheduling, LLC/SMT-aware
 * core packing, dynamic timeslicing, and direct DVFS (cpuperf) control.
 *
 * SPDX-License-Identifier: GPL-2.0
 */

#include <scx/common.bpf.h>
#include "intf.h"

char _license[] SEC("license") = "GPL";

UEI_DEFINE(uei);

#define SHARED_DSQ 0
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

/* Global vtime tracker and approximate active CPU counter */
static u64 vtime_now;
static volatile s64 active_cpus_approx;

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
    /* Arithmetic right shift by 31 yields -1 for x < 0 and 0 for x >= 0.
     * Zero branches -> prevents exponential BPF verifier state explosion. */
    return x & ~(x >> 31);
}

static __always_inline u32 lat_ns_to_bucket(u64 lat_ns)
{
    u64 us = lat_ns >> 10; /* approx microseconds */
    /* Bucket 0: <16us, 1: <32us, 2: <64us, ..., 15: >=256ms */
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
 * Fixed-point Q10 MLP forward pass (10 -> 16 ReLU -> 3) executed inside the kernel.
 * Fuses the hidden and output layers into a single bpf_for loop with branchless
 * ReLU: zero hidden[] stack allocation, tiny BPF stack footprint, and minimal
 * verifier complexity.
 */
static __noinline int wattdog_nn_infer(
    const struct wattdog_nn_weights *w,
    const s32 *feat,
    s32 *out)
{
    s64 out0 = (s64)w->b2[0] << WATTDOG_NN_SHIFT;
    s64 out1 = (s64)w->b2[1] << WATTDOG_NN_SHIFT;
    s64 out2 = (s64)w->b2[2] << WATTDOG_NN_SHIFT;
    u32 j;

    bpf_for(j, 0, WATTDOG_NN_HIDDEN) {
        s64 acc = (s64)w->b1[j] << WATTDOG_NN_SHIFT;
        #pragma unroll
        for (int i = 0; i < WATTDOG_NN_IN; i++) {
            acc += (s64)w->w1[j][i] * (s64)feat[i];
        }
        s32 h = relu_branchless((s32)(acc >> WATTDOG_NN_SHIFT));
        out0 += (s64)w->w2[0][j] * (s64)h;
        out1 += (s64)w->w2[1][j] * (s64)h;
        out2 += (s64)w->w2[2][j] * (s64)h;
    }

    out[0] = clamp_s32((s32)(out0 >> WATTDOG_NN_SHIFT), -2048, 2048);
    out[1] = clamp_s32((s32)(out1 >> WATTDOG_NN_SHIFT), -2048, 2048);
    out[2] = clamp_s32((s32)(out2 >> WATTDOG_NN_SHIFT), -2048, 2048);
    return 0;
}

/*
 * Build the 10 normalized Q10 [0..1024] input features for the in-kernel NN.
 */
static __always_inline void build_features(
    struct task_struct *p,
    struct task_ctx *tctx,
    s32 cpu,
    u64 wake_flags,
    u64 now,
    bool in_tick,
    const struct wattdog_nn_ctrl *ctrl,
    s32 feat[WATTDOG_NN_IN])
{
    struct cpu_rt_state *cst = get_cpu_state(cpu);
    s32 sib = get_smt_sibling(cpu);
    struct cpu_rt_state *sib_st = get_cpu_state(sib);

    /* f[0]: CPU utilization EWMA [0..1024] with idle decay & in-flight run boost */
    u32 util = cst ? cst->ewma_util : 256;
    if (cst) {
        if (cst->is_busy && now > cst->run_start_ns) {
            u64 inflight_ns = now - cst->run_start_ns;
            if (inflight_ns > 2000000ULL) {
                /* Sustained in-flight execution: blend rapidly toward 1024 */
                u32 ramp = inflight_ns > 8000000ULL ? 1024 : (u32)(inflight_ns >> 13);
                if (ramp > util)
                    util = (util + ramp) >> 1;
            }
        } else if (!cst->is_busy && cst->last_stop_ns > 0 && now > cst->last_stop_ns) {
            /* Decay stale utilization if the CPU has been sleeping */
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

    /* f[1]: Global shared DSQ pressure [0..1024] (8 queued tasks = saturated) */
    s32 qlen = scx_bpf_dsq_nr_queued(SHARED_DSQ);
    u32 runq_pressure = qlen > 0 ? clamp_u32((u32)qlen * 128, 0, 1024) : 0;

    /* f[2]: Per-CPU wakeup frequency EWMA [0..1024] */
    u32 wake_rate = cst ? cst->ewma_wake_rate : 128;

    /* f[3]: Task burst duty ratio (short burst -> low, sustained compute -> high) */
    u32 duty = 512;
    if (tctx) {
        u64 r_ns = tctx->ewma_run_ns;
        if (in_tick && tctx->last_run_ns > 0 && now > tctx->last_run_ns) {
            u64 cur_run = now - tctx->last_run_ns;
            if (cur_run > r_ns)
                r_ns = cur_run;
        }
        u64 r = r_ns >> 10;                /* ~us */
        u64 s = tctx->ewma_sleep_ns >> 10; /* ~us */
        u64 denom = r + s + 1;
        u64 ratio = (r << 10) / denom;
        duty = clamp_u32((u32)ratio, 0, 1024);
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

    /* f[7]: Latency-sensitive / synchronous wakeup hint */
    u32 is_sync = (wake_flags & SCX_WAKE_SYNC) ? 1024 : 0;
    if (!is_sync && !in_tick && tctx &&
        tctx->ewma_run_ns < 500000ULL && tctx->ewma_sleep_ns > 1000000ULL)
        is_sync = 768; /* Short interactive burst waking from sleep */

    /* f[8]: Live AC/Battery + Thermal pressure from userspace [0..1024] */
    u32 pwr_pressure = clamp_u32(ctrl->power_pressure, 0, 1024);

    /* f[9]: Normalized Linux task priority weight (nice +19 -> ~0, 0 -> 512, -20 -> 1024) */
    u32 w = p->scx.weight;
    u32 prio_norm;
    if (w <= 100) {
        prio_norm = (w * 512) / 100;
    } else {
        prio_norm = 512 + clamp_u32(((w - 100) * 512) / 900, 0, 512);
    }
    prio_norm = clamp_u32(prio_norm, 0, 1024);

    feat[0] = (s32)util;
    feat[1] = (s32)runq_pressure;
    feat[2] = (s32)wake_rate;
    feat[3] = (s32)duty;
    feat[4] = (s32)lat_feat;
    feat[5] = (s32)active_ratio;
    feat[6] = (s32)sib_busy;
    feat[7] = (s32)is_sync;
    feat[8] = (s32)pwr_pressure;
    feat[9] = (s32)prio_norm;
}

static __always_inline u64 map_nn_slice(const struct wattdog_nn_ctrl *ctrl, s32 out_slice)
{
    u64 smin = ctrl->slice_min_ns > 0 ? ctrl->slice_min_ns : 1500000ULL;
    u64 smax = ctrl->slice_max_ns >= smin ? ctrl->slice_max_ns : 10000000ULL;
    s32 raw = clamp_s32(out_slice + 512, 0, 1024);
    u64 span = smax - smin;
    return smin + ((span * (u64)raw) >> 10);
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
    u64 slice_ns)
{
    if (!st)
        return;

    st->nn_inferences++;
    st->last_pack_bias = clamp_s32(out[1], -1024, 1024);
    st->last_slice_us = (u32)(slice_ns >> 10);
    st->slice_sum_ns += slice_ns;
    st->slice_samples++;

    #pragma unroll
    for (int i = 0; i < WATTDOG_NN_IN; i++)
        st->last_feat[i] = feat[i];
    #pragma unroll
    for (int k = 0; k < WATTDOG_NN_OUT; k++)
        st->last_out[k] = out[k];
}

/*
 * Energy-aware LLC + SMT core packing with optional Soft Core Parking (`active_cpu_cap`).
 * Consolidates onto an already-awake physical core (SMT sibling) in the same LLC,
 * or lowest-index idle CPU inside `scan_limit` so upper cores stay undisturbed in deep C3/C6.
 */
static __always_inline s32 pick_packed_cpu(
    struct task_struct *p,
    s32 prev_cpu,
    u32 nr_cpus,
    u32 active_cpu_cap,
    bool *is_idle,
    bool *kept_in_cap)
{
    s32 prev_llc = get_llc_id(prev_cpu);
    u32 full_limit = nr_cpus > MAX_PACK_SCAN ? MAX_PACK_SCAN : nr_cpus;
    u32 cap_limit = (active_cpu_cap > 0 && active_cpu_cap < full_limit)
        ? active_cpu_cap
        : full_limit;

    /* 1. If prev_cpu is within our parking cluster, idle, and its SMT sibling is busy -> reuse */
    if (prev_cpu >= 0 && (u32)prev_cpu < cap_limit) {
        s32 prev_sib = get_smt_sibling(prev_cpu);
        struct cpu_rt_state *prev_sib_st = get_cpu_state(prev_sib);
        if (prev_sib_st && prev_sib_st->is_busy &&
            bpf_cpumask_test_cpu(prev_cpu, p->cpus_ptr) &&
            scx_bpf_test_and_clear_cpu_idle(prev_cpu)) {
            *is_idle = true;
            *kept_in_cap = active_cpu_cap > 0;
            return prev_cpu;
        }
    }

    u32 c;
    /* 2. Scan inside cap_limit for an idle CPU in the same LLC whose SMT sibling is already busy */
    bpf_for(c, 0, cap_limit) {
        struct wattdog_cpu_topo *topo = get_cpu_topo((s32)c);
        if (!topo || topo->llc_id != prev_llc)
            continue;
        struct cpu_rt_state *sst = get_cpu_state(topo->smt_sibling);
        if (sst && sst->is_busy &&
            bpf_cpumask_test_cpu(c, p->cpus_ptr) &&
            scx_bpf_test_and_clear_cpu_idle((s32)c)) {
            *is_idle = true;
            *kept_in_cap = active_cpu_cap > 0;
            return (s32)c;
        }
    }

    /* 3. Pack onto the lowest-index idle CPU inside cap_limit to keep upper cores in deep C3 */
    bpf_for(c, 0, cap_limit) {
        struct wattdog_cpu_topo *topo = get_cpu_topo((s32)c);
        if (topo && topo->llc_id != prev_llc)
            continue;
        if (bpf_cpumask_test_cpu(c, p->cpus_ptr) &&
            scx_bpf_test_and_clear_cpu_idle((s32)c)) {
            *is_idle = true;
            *kept_in_cap = active_cpu_cap > 0;
            return (s32)c;
        }
    }

    /* 4. If soft core-parking is active and all capped cores are busy, keep task queued on CPU 0..cap
     *    when system load is still light instead of waking a deep-C3 core; otherwise spill over. */
    if (active_cpu_cap > 0 && cap_limit < full_limit) {
        s32 qlen = scx_bpf_dsq_nr_queued(SHARED_DSQ);
        if (qlen < 2 && bpf_cpumask_test_cpu(0, p->cpus_ptr)) {
            *kept_in_cap = true;
            return (prev_cpu >= 0 && (u32)prev_cpu < cap_limit) ? prev_cpu : 0;
        }
    }

    /* 5. Spillover: lowest-index idle CPU across full system */
    bpf_for(c, 0, full_limit) {
        if (bpf_cpumask_test_cpu(c, p->cpus_ptr) &&
            scx_bpf_test_and_clear_cpu_idle((s32)c)) {
            *is_idle = true;
            return (s32)c;
        }
    }

    return prev_cpu;
}

/*
 * Latency-first spread: preserve L2 cache if prev_cpu's entire physical core is idle,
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
    bool is_idle = false;
    s32 cpu = prev_cpu;

    /* Update per-CPU wakeup EWMA */
    struct cpu_rt_state *prev_st = get_cpu_state(prev_cpu);
    if (prev_st) {
        u64 dt = now > prev_st->last_wake_ns ? (now - prev_st->last_wake_ns) : 1000000ULL;
        /* Convert inter-wakeup gap to [0..1024]: <100us -> 1024, >=10ms -> 10 */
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
    bool packed_decision = false;
    bool quarantined_decision = false;

    if (ctrl && ctrl->nn_enabled) {
        u32 slot = ctrl->active_slot & 1;
        struct wattdog_nn_weights *w = bpf_map_lookup_elem(&nn_weights_map, &slot);
        u32 pmin = clamp_u32(ctrl->perf_min, 64, SCX_CPUPERF_ONE);
        u32 pmax = clamp_u32(ctrl->perf_max, pmin, SCX_CPUPERF_ONE);
        u32 tgid = p->tgid;
        u32 *pol_ptr = bpf_map_lookup_elem(&pid_policy_map, &tgid);
        u32 pid_pol = pol_ptr ? *pol_ptr : WATTDOG_PID_POLICY_NORMAL;

        if (w) {
            s32 feat[WATTDOG_NN_IN];
            s32 out[WATTDOG_NN_OUT];
            build_features(p, tctx, prev_cpu, wake_flags, now, false, ctrl, feat);
            wattdog_nn_infer(w, feat, out);

            /* Map NN out[0] -> [perf_min .. perf_max] */
            s32 raw_perf = clamp_s32(out[0] + 512, 0, 1024);
            perf_target = pmin + (((u32)raw_perf * (pmax - pmin)) >> 10);
            pack_bias = clamp_s32(out[1], -1024, 1024);
            slice_ns = map_nn_slice(ctrl, out[2]);

            /* Chatty Background Quarantine:
             * Detects non-sync, nice>=0 background pollers waking frequently (>65Hz) with
             * tiny bursts (<1.5ms, <25% duty) — e.g. background Electron/web timers — and
             * confines them to Core 0 (CPUs 0..1) so they stop waking sleeping C3/C6 cores. */
            bool auto_chatty = ctrl->quarantine_enabled &&
                pid_pol == WATTDOG_PID_POLICY_NORMAL &&
                !(wake_flags & SCX_WAKE_SYNC) &&
                p->scx.weight <= 100 &&
                tctx &&
                tctx->ewma_sleep_ns > 0 &&
                tctx->ewma_sleep_ns < 15000000ULL &&
                tctx->ewma_run_ns > 0 &&
                tctx->ewma_run_ns < 1500000ULL &&
                feat[3] < 256;

            if (pid_pol == WATTDOG_PID_POLICY_QUARANTINE || auto_chatty) {
                quarantined_decision = true;
                pack_bias = 1024;
                perf_target = pmin;
                if (ctrl->slice_max_ns > 0)
                    slice_ns = ctrl->slice_max_ns;
            } else if (pid_pol == WATTDOG_PID_POLICY_EXEMPT) {
                pack_bias = -1024;
                if (perf_target < pmax)
                    perf_target = pmax;
            }

            /* Hard no-throttle safety guardrail: if recent latency exceeds budget, force boost + spread + short slice */
            u64 guard_us = ctrl->lat_guard_ns >> 10;
            if (prev_st && guard_us > 0 && prev_st->ewma_lat_us > guard_us) {
                quarantined_decision = false;
                perf_target = SCX_CPUPERF_ONE;
                pack_bias = -1024;
                slice_ns = ctrl->slice_min_ns > 0 ? ctrl->slice_min_ns : 1500000ULL;
                if (st)
                    st->lat_guard_trips++;
            }

            record_nn_xray(st, feat, out, slice_ns);
        }

        /* Execute routing: Quarantine (Core 0), Soft Core-Parking Pack, or Latency-First Spread */
        s32 qlen = scx_bpf_dsq_nr_queued(SHARED_DSQ);
        u32 cap = ctrl->active_cpu_cap;
        bool lat_calm = !prev_st || ctrl->lat_guard_ns == 0 ||
            prev_st->ewma_lat_us < ((ctrl->lat_guard_ns >> 10) >> 1);
        bool force_endurance_pack = (cap > 0 && qlen < 3 && lat_calm && pack_bias > -384);

        if (quarantined_decision && qlen < 4) {
            bool kept_in_cap = false;
            u32 qcap = ctrl->nr_cpus >= 2 ? 2 : 1;
            cpu = pick_packed_cpu(p, prev_cpu, ctrl->nr_cpus, qcap, &is_idle, &kept_in_cap);
            packed_decision = true;
            if (st) {
                st->quarantined++;
                if (kept_in_cap)
                    st->parked_saves++;
            }
        } else if ((pack_bias > 0 && qlen < 4) || force_endurance_pack) {
            bool kept_in_cap = false;
            cpu = pick_packed_cpu(p, prev_cpu, ctrl->nr_cpus, cap, &is_idle, &kept_in_cap);
            packed_decision = true;
            if (kept_in_cap && st)
                st->parked_saves++;
        } else {
            cpu = pick_spread_cpu(p, prev_cpu, wake_flags, &is_idle);
            packed_decision = false;
        }
    } else {
        cpu = scx_bpf_select_cpu_dfl(p, prev_cpu, wake_flags, &is_idle);
    }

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

    /* Fair vtime with bounded latency credit for short-burst interactive & high-prio tasks */
    u64 vtime = p->scx.dsq_vtime;
    u64 min_vtime = vtime_now > slice_ns ? (vtime_now - slice_ns) : 0;
    if (vtime < min_vtime)
        vtime = min_vtime;

    bool is_interactive = tctx && (tctx->sync_wake || tctx->ewma_run_ns < 500000ULL);
    if (is_interactive && vtime > (slice_ns >> 2))
        vtime -= (slice_ns >> 2);

    scx_bpf_dsq_insert_vtime(p, SHARED_DSQ, slice_ns, vtime, enq_flags);

    /* Preempt kick: only when urgent interactive task waits behind heavy compute
     * (suppressed in soft core-parking endurance mode unless queue builds up). */
    if (ctrl && ctrl->nn_enabled && (is_interactive || p->scx.weight > 150)) {
        s32 qlen = scx_bpf_dsq_nr_queued(SHARED_DSQ);
        s32 prev_cpu = scx_bpf_task_cpu(p);
        struct cpu_rt_state *cst = get_cpu_state(prev_cpu);
        bool allow_kick = (ctrl->active_cpu_cap == 0) ? (qlen <= 4) : (qlen >= 2 && qlen <= 4);
        if (allow_kick && cst && cst->is_busy && cst->cur_task_duty > 768) {
            scx_bpf_kick_cpu(prev_cpu, SCX_KICK_PREEMPT);
            struct wattdog_cpu_stats *st = get_cpu_stats();
            if (st)
                st->preempt_kicks++;
        }
    }
}

void BPF_STRUCT_OPS(wattdog_dispatch, s32 cpu, struct task_struct *prev)
{
    scx_bpf_dsq_move_to_local(SHARED_DSQ, 0);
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
        /* Update EWMA CPU utilization from busy vs total elapsed window */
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

    u32 pid = p->tgid;
    struct wattdog_pid_stats *ps = bpf_map_lookup_elem(&pid_stats_map, &pid);
    if (ps)
        __sync_fetch_and_add(&ps->runtime_ns, run_ns);
}

/*
 * Periodic tick hook: re-runs the in-kernel NN for sustained CPU-bound tasks
 * with live in-flight run duration so compute phases ramp cpuperf & slice
 * smoothly while enforcing the hard latency guardrail.
 */
void BPF_STRUCT_OPS(wattdog_tick, struct task_struct *p)
{
    struct wattdog_nn_ctrl *ctrl = get_ctrl();
    if (!ctrl || !ctrl->nn_enabled)
        return;

    s32 cpu = scx_bpf_task_cpu(p);
    u64 now = bpf_ktime_get_ns();
    u32 slot = ctrl->active_slot & 1;
    struct wattdog_nn_weights *w = bpf_map_lookup_elem(&nn_weights_map, &slot);
    if (!w)
        return;

    struct task_ctx *tctx = bpf_task_storage_get(&task_ctx_map, p, 0, 0);
    struct wattdog_cpu_stats *st = get_cpu_stats();
    struct cpu_rt_state *cst = get_cpu_state(cpu);

    s32 feat[WATTDOG_NN_IN];
    s32 out[WATTDOG_NN_OUT];
    build_features(p, tctx, cpu, 0, now, true, ctrl, feat);
    wattdog_nn_infer(w, feat, out);

    u32 pmin = clamp_u32(ctrl->perf_min, 64, SCX_CPUPERF_ONE);
    u32 pmax = clamp_u32(ctrl->perf_max, pmin, SCX_CPUPERF_ONE);
    s32 raw_perf = clamp_s32(out[0] + 512, 0, 1024);
    u32 perf_target = pmin + (((u32)raw_perf * (pmax - pmin)) >> 10);
    u64 slice_ns = map_nn_slice(ctrl, out[2]);

    u64 guard_us = ctrl->lat_guard_ns >> 10;
    if (cst && guard_us > 0 && cst->ewma_lat_us > guard_us) {
        perf_target = SCX_CPUPERF_ONE;
        slice_ns = ctrl->slice_min_ns > 0 ? ctrl->slice_min_ns : 1500000ULL;
        if (st)
            st->lat_guard_trips++;
    }

    if (tctx)
        tctx->last_slice_ns = slice_ns;

    record_nn_xray(st, feat, out, slice_ns);
    if (st)
        st->last_util = (u32)feat[0];

    apply_cpuperf(cpu, perf_target, st);
}

void BPF_STRUCT_OPS(wattdog_enable, struct task_struct *p)
{
    p->scx.dsq_vtime = vtime_now;
}

s32 BPF_STRUCT_OPS_SLEEPABLE(wattdog_init)
{
    return scx_bpf_create_dsq(SHARED_DSQ, -1);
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
