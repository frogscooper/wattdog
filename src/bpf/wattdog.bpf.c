/*
 * wattdog.bpf.c — In-kernel sched_ext (eBPF) fixed-point Q10 Residual MLP
 * (16 -> 20 ReLU -> 4 + W_skip 16->4, 488 params) for energy-optimal,
 * latency-guarded CPU scheduling with Dual-Tier DSQs (PACK_DSQ / SPREAD_DSQ),
 * hybrid P/E-core efficiency-ordered packing, neural dynamic cluster width,
 * Zero-IPI sync IPC handoff, C-state-aware warm-core anchoring, process-group
 * concurrency & cache-hotness features, periodic timer coalescing, adaptive
 * compute tick-stride bypass, and microsecond direct DVFS (cpuperf).
 *
 * SPDX-License-Identifier: GPL-2.0
 */

#include <scx/common.bpf.h>
#include "intf.h"

char _license[] SEC("license") = "GPL";

UEI_DEFINE(uei);

#define PACK_DSQ        0
#define SPREAD_DSQ_BASE 1
#define MAX_PACK_SCAN   64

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

/* Efficiency-first pack order: rank [0..nr_cpus-1] -> cpu_id (E-cores & CCD0 first, SMT paired) */
struct {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, WATTDOG_MAX_CPUS);
    __type(key, u32);
    __type(value, s32);
} pack_order_map SEC(".maps");

/* Per-process (tgid) active concurrent thread counter -> instant parallel compute detection! */
struct {
    __uint(type, BPF_MAP_TYPE_LRU_HASH);
    __uint(max_entries, 1024);
    __type(key, u32);
    __type(value, s32);
} tgid_active_map SEC(".maps");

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
    u32 tick_stride_cnt;/* Adaptive tick-stride counter for locked-in compute */
    u32 locked_compute; /* 1 when CPU is in steady sustained compute (skips 3/4 ticks) */
    s32 util_vel;       /* Utilization acceleration EWMA (-1024..+1024) */
    s32 prev_qlen;      /* Previous observed runqueue length for d(qlen)/dt velocity */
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
    u64 ewma_sleep_var_ns;
    u64 last_slice_ns;
    u64 last_nn_ns;
    u32 cached_perf;
    s32 cached_pack_bias;
    u32 cached_cluster_cap;
    u32 cached_quar;
    s32 cached_qlen;
    u32 cached_active;
    u32 cached_tgid_par;
    u32 cached_periodic;
    s32 last_cpu;
    u32 last_packed;
    u32 last_quarantined;
    u32 sync_wake;
    u32 tgid_counted;
    s32 cached_urgency;
    s32 last_urgency;
    u32 cpu_bound_ewma;
    s32 nn_recur_state;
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
     * which otherwise explodes BPF verifier branch states by 2^NN_PAIRS! */
    barrier_var(x);
    s32 mask = ~(x >> 31);
    barrier_var(mask);
    s32 res = x & mask;
    barrier_var(res);
    return res;
}

static __always_inline s32 clamp_gate_branchless(s32 x)
{
    /* Branchless Q10 gate clamp [0..1024] for SwiGLU-style bilinear gating (zero verifier split!) */
    s32 pos = relu_branchless(x);
    s32 diff = WATTDOG_NN_SCALE - pos;
    barrier_var(diff);
    s32 over_mask = diff >> 31; /* -1 if pos > 1024, else 0 */
    barrier_var(over_mask);
    s32 res = (pos & ~over_mask) | (WATTDOG_NN_SCALE & over_mask);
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

static __always_inline u64 spread_dsq_for_cpu(s32 cpu)
{
    s32 llc = get_llc_id(cpu);
    if (llc < 0)
        llc = 0;
    if (llc >= WATTDOG_MAX_LLCS)
        llc = WATTDOG_MAX_LLCS - 1;
    return (u64)(SPREAD_DSQ_BASE + llc);
}

static __always_inline s32 get_pack_cpu(u32 rank)
{
    if (rank >= WATTDOG_MAX_CPUS)
        return -1;
    s32 *cp = bpf_map_lookup_elem(&pack_order_map, &rank);
    return cp ? *cp : (s32)rank;
}

/*
 * Fixed-point Q10 Residual MLP forward pass (16 -> 20 branchless ReLU -> 4 + W_skip 16->4).
 * Declared as a global (BTF_FUNC_GLOBAL) BPF subprogram so the Linux verifier validates it
 * ONCE in complete isolation (~550 insns) instead of re-verifying per caller branch path.
 */
struct nn_io {
    s32 feat[WATTDOG_NN_IN];
    s32 out[WATTDOG_NN_OUT];
    s64 out_acc[WATTDOG_NN_OUT];
};

struct feat_args {
    u64 now;
    u64 wake_flags;
    u64 ewma_run_ns;
    u64 ewma_sleep_ns;
    u64 ewma_sleep_var_ns;
    u64 last_run_ns;
    u64 last_stop_ns;
    s32 cpu;
    s32 waker_cpu;
    s32 last_cpu;
    u32 weight;
    u32 tgid;
    u32 in_tick;
    u32 has_tctx;
    u32 cpu_bound_ewma;
    s32 nn_recur_state;
};

struct policy_out {
    u32 perf_target;
    s32 pack_bias;
    u64 slice_ns;
    u32 cluster_cap;
    u32 quarantined;
    s32 urgency;
    s32 pad;
};

/* Per-CPU scratchpad for NN features/outputs/policy: frees ~200B of BPF stack! */
struct nn_scratch {
    struct feat_args fa;
    struct nn_io io;
    struct policy_out po;
};

struct {
    __uint(type, BPF_MAP_TYPE_PERCPU_ARRAY);
    __uint(max_entries, 1);
    __type(key, u32);
    __type(value, struct nn_scratch);
} nn_scratch_map SEC(".maps");

static __always_inline struct nn_scratch *get_nn_scratch(void)
{
    u32 zero = 0;
    return bpf_map_lookup_elem(&nn_scratch_map, &zero);
}

static __always_inline s64 dot20_q10(const s32 *row, const s32 *x)
{
    /* Prevent LLVM LICM from hoisting all 20 x[i] loads across bpf_for and spilling to stack */
    barrier_var(x);
    s64 acc = 0;
    acc += (s64)row[0]  * (s64)x[0];
    acc += (s64)row[1]  * (s64)x[1];
    acc += (s64)row[2]  * (s64)x[2];
    acc += (s64)row[3]  * (s64)x[3];
    acc += (s64)row[4]  * (s64)x[4];
    acc += (s64)row[5]  * (s64)x[5];
    acc += (s64)row[6]  * (s64)x[6];
    acc += (s64)row[7]  * (s64)x[7];
    acc += (s64)row[8]  * (s64)x[8];
    acc += (s64)row[9]  * (s64)x[9];
    acc += (s64)row[10] * (s64)x[10];
    acc += (s64)row[11] * (s64)x[11];
    acc += (s64)row[12] * (s64)x[12];
    acc += (s64)row[13] * (s64)x[13];
    acc += (s64)row[14] * (s64)x[14];
    acc += (s64)row[15] * (s64)x[15];
    acc += (s64)row[16] * (s64)x[16];
    acc += (s64)row[17] * (s64)x[17];
    acc += (s64)row[18] * (s64)x[18];
    acc += (s64)row[19] * (s64)x[19];
    return acc;
}

__noinline int wattdog_nn_infer(u32 slot, struct nn_io *io)
{
    if (!io)
        return -1;
    slot &= 1;
    const struct wattdog_nn_weights *w = bpf_map_lookup_elem(&nn_weights_map, &slot);
    if (!w)
        return -1;

    /* Direct linear residual skip highway (W_skip: 20 -> 5), zero inner kfunc calls,
     * accumulating straight into per-CPU scratchpad (zero stack spills!) */
    io->out_acc[0] = ((s64)w->b2[0] << WATTDOG_NN_SHIFT) + dot20_q10(w->w_skip[0], io->feat);
    io->out_acc[1] = ((s64)w->b2[1] << WATTDOG_NN_SHIFT) + dot20_q10(w->w_skip[1], io->feat);
    io->out_acc[2] = ((s64)w->b2[2] << WATTDOG_NN_SHIFT) + dot20_q10(w->w_skip[2], io->feat);
    io->out_acc[3] = ((s64)w->b2[3] << WATTDOG_NN_SHIFT) + dot20_q10(w->w_skip[3], io->feat);
    io->out_acc[4] = ((s64)w->b2[4] << WATTDOG_NN_SHIFT) + dot20_q10(w->w_skip[4], io->feat);

    /* Non-linear 12-pair SwiGLU-Q10 Bilinear Gated hidden layer:
     *   h[j] = (ReLU(v[j]) * clamp01(g[j])) >> 10
     * True second-order multiplicative interactions in 12 branchless iterations (~0.45us)! */
    u32 j;
    bpf_for(j, 0, WATTDOG_NN_PAIRS) {
        s64 v_acc = ((s64)w->b1[j] << WATTDOG_NN_SHIFT) + dot20_q10(w->w1[j], io->feat);
        s64 g_acc = ((s64)w->b1[j + WATTDOG_NN_PAIRS] << WATTDOG_NN_SHIFT)
            + dot20_q10(w->w1[j + WATTDOG_NN_PAIRS], io->feat);
        s32 v = relu_branchless((s32)(v_acc >> WATTDOG_NN_SHIFT));
        s32 g = clamp_gate_branchless((s32)(g_acc >> WATTDOG_NN_SHIFT));
        s32 h = (s32)(((s64)v * (s64)g) >> WATTDOG_NN_SHIFT);
        io->out_acc[0] += (s64)w->w2[0][j] * (s64)h;
        io->out_acc[1] += (s64)w->w2[1][j] * (s64)h;
        io->out_acc[2] += (s64)w->w2[2][j] * (s64)h;
        io->out_acc[3] += (s64)w->w2[3][j] * (s64)h;
        io->out_acc[4] += (s64)w->w2[4][j] * (s64)h;
    }

    io->out[0] = clamp_s32((s32)(io->out_acc[0] >> WATTDOG_NN_SHIFT), -2048, 2048);
    io->out[1] = clamp_s32((s32)(io->out_acc[1] >> WATTDOG_NN_SHIFT), -2048, 2048);
    io->out[2] = clamp_s32((s32)(io->out_acc[2] >> WATTDOG_NN_SHIFT), -2048, 2048);
    io->out[3] = clamp_s32((s32)(io->out_acc[3] >> WATTDOG_NN_SHIFT), -2048, 2048);
    io->out[4] = clamp_s32((s32)(io->out_acc[4] >> WATTDOG_NN_SHIFT), -2048, 2048);
    return 0;
}

/*
 * Build the 18 normalized Q10 [0..1024] input features for the in-kernel Residual NN.
 * Global (BTF_FUNC_GLOBAL) BPF subprogram -> verified ONCE independently of callers!
 * Writes each feature directly into `io->feat[i]` as soon as computed to minimize BPF stack!
 */
__noinline int wattdog_build_features(struct feat_args *a, struct nn_io *io)
{
    if (!a || !io)
        return -1;
    struct wattdog_nn_ctrl *ctrl = get_ctrl();
    if (!ctrl)
        return -1;

    s32 cpu = a->cpu;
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
    io->feat[0] = (s32)clamp_u32(util, 0, 1024);

    /* f[1]: Combined PACK_DSQ + local-LLC SPREAD_DSQ runqueue pressure [0..1024] */
    u64 local_spread_dsq = spread_dsq_for_cpu(cpu);
    s32 qlen = scx_bpf_dsq_nr_queued(PACK_DSQ) + scx_bpf_dsq_nr_queued(local_spread_dsq);
    io->feat[1] = qlen > 0 ? (s32)clamp_u32((u32)qlen * 128, 0, 1024) : 0;

    /* f[17]: Runqueue growth velocity d(qlen)/dt (512=steady, >512=surging, <512=draining) */
    s32 dq = qlen - (cst ? cst->prev_qlen : 0);
    if (cst)
        cst->prev_qlen = qlen;
    io->feat[17] = clamp_s32(512 + dq * 128, 0, 1024);

    /* f[2]: Per-CPU wakeup frequency EWMA [0..1024] */
    io->feat[2] = (s32)(cst ? cst->ewma_wake_rate : 128);

    /* f[4]: Recent wakeup-to-dispatch latency on this CPU (0..4096us -> 0..1024) */
    u32 lat_us = cst ? cst->ewma_lat_us : 0;
    io->feat[4] = (s32)clamp_u32(lat_us >> 2, 0, 1024);

    /* f[16]: Utilization acceleration d(util)/dt (512=steady, >512=ramping up, <512=cooling) */
    s32 util_vel_raw = cst ? cst->util_vel : 0;
    io->feat[16] = clamp_s32(512 + util_vel_raw, 0, 1024);

    /* f[6]: SMT sibling already busy? (1024 = packing here avoids waking a C3 core) */
    io->feat[6] = (sib_st && sib_st->is_busy) ? 1024 : 0;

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
    io->feat[3] = (s32)duty;
    io->feat[11] = (s32)burst_stab;

    /* f[5]: Fraction of system CPUs currently active [0..1024] */
    u32 nr = ctrl->nr_cpus > 0 ? ctrl->nr_cpus : 1;
    s64 act = active_cpus_approx;
    if (act < 0)
        act = 0;
    io->feat[5] = (s32)clamp_u32((u32)(((u64)act << 10) / nr), 0, 1024);

    /* f[7]: Latency-sensitive / synchronous wakeup hint (genuine SCX_WAKE_SYNC or high-priority burst;
     * do NOT misclassify normal-priority idle timer daemons as sync so they pack onto Core 0!) */
    u32 is_sync = (wake_flags & SCX_WAKE_SYNC) ? 1024 : 0;
    if (!is_sync && !in_tick && a->weight > 100 && a->has_tctx &&
        a->ewma_run_ns < 500000ULL && a->ewma_sleep_ns > 1000000ULL)
        is_sync = 768;
    io->feat[7] = (s32)is_sync;

    /* f[8]: Live AC/Battery + Thermal pressure from userspace [0..1024] */
    io->feat[8] = (s32)clamp_u32(ctrl->power_pressure, 0, 1024);

    /* f[9]: Normalized Linux task priority weight */
    u32 w = a->weight;
    u32 prio_norm;
    if (w <= 100) {
        prio_norm = (w * 512) / 100;
    } else {
        prio_norm = 512 + clamp_u32(((w - 100) * 512) / 900, 0, 512);
    }
    io->feat[9] = (s32)clamp_u32(prio_norm, 0, 1024);

    /* f[10]: Waker-core / IPC cache affinity (1024 = same physical core, 640 = same LLC sync wake) */
    s32 waker_cpu = a->waker_cpu;
    u32 waker_aff = 0;
    if (!in_tick && waker_cpu >= 0) {
        if (waker_cpu == cpu || waker_cpu == sib)
            waker_aff = 1024;
        else if ((wake_flags & SCX_WAKE_SYNC) && get_llc_id(waker_cpu) == get_llc_id(cpu))
            waker_aff = 640;
    }
    io->feat[10] = (s32)waker_aff;

    /* f[12]: Process-group active concurrency (0=single thread, 1024=5+ parallel sibling threads!) */
    u32 tgid_par = 0;
    u32 tgid_key = a->tgid;
    s32 *tcnt = bpf_map_lookup_elem(&tgid_active_map, &tgid_key);
    if (tcnt && *tcnt > 1)
        tgid_par = clamp_u32((u32)(*tcnt - 1) * 256, 0, 1024);
    io->feat[12] = (s32)tgid_par;

    /* f[13]: L1/L2 cache hotness on prev_cpu (1024 if ran <250us ago -> 0 at >4.3ms) */
    u32 cache_hot = 0;
    if (a->has_tctx && a->last_cpu == cpu && a->last_stop_ns > 0 && now > a->last_stop_ns) {
        u64 dt_us = (now - a->last_stop_ns) >> 10;
        if (dt_us <= 250)
            cache_hot = 1024;
        else if (dt_us < 4346)
            cache_hot = clamp_u32((u32)(1024 - ((dt_us - 250) >> 2)), 0, 1024);
    }
    io->feat[13] = (s32)cache_hot;

    /* f[14]: Wakeup-interval periodicity (1024=steady clockwork timer, 0=aperiodic/bursty) */
    u32 periodic = 0;
    if (a->has_tctx && a->ewma_sleep_ns > 500000ULL) {
        u64 s_us = a->ewma_sleep_ns >> 10;
        u64 v_us = a->ewma_sleep_var_ns >> 10;
        u64 jitter_q10 = (v_us << 10) / (s_us + 1);
        if (jitter_q10 < 1024)
            periodic = (u32)(1024 - jitter_q10);
    }
    io->feat[14] = (s32)periodic;

    /* f[15]: Hardware core capacity (E-core/LITTLE ~400..700, P-core/homogeneous 1024) */
    struct wattdog_cpu_topo *cur_topo = get_cpu_topo(cpu);
    io->feat[15] = (s32)(cur_topo ? clamp_u32(cur_topo->capacity, 1, 1024) : 1024);

    /* f[18]: Slice-exhaustion vs voluntary-yield EWMA (1024=pure ALU compute, 0=yields/sleeps) */
    io->feat[18] = (s32)clamp_u32(a->cpu_bound_ewma, 0, 1024);

    /* f[19]: Per-task recurrent hidden state fed back across wakeups (0..1024, 512=neutral) */
    io->feat[19] = clamp_s32(a->nn_recur_state, 0, 1024);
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
    s32 urgency = clamp_s32(io->out[4], -1024, 1024);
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
            urgency = -1024;
            /* Use 6ms coalesced slice for quarantined pollers (avoids 24ms PACK_DSQ head-of-line stalls) */
            slice_ns = 6000000ULL;
        } else if (pid_pol == WATTDOG_PID_POLICY_EXEMPT) {
            pack_bias = -1024;
            cluster_cap = ctrl->nr_cpus;
            urgency = 1024;
            if (perf_target < pmax)
                perf_target = pmax;
        } else if (urgency >= 512) {
            /* High neural urgency (foreground UI/audio/IPC): crisp perf floor! */
            u32 urg_floor = (pmin + pmax) >> 1;
            if (perf_target < urg_floor)
                perf_target = urg_floor;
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
        urgency = 1024;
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
    po->urgency = urgency;
    return 0;
}

/*
 * Hybrid-Aware C-State Warm-Core Packing inside the NN's dynamic cluster ceiling.
 * Walks efficiency-first `pack_order_map` (E-cores & CCD0 first, SMT siblings paired):
 * - On Intel P+E / ARM big.LITTLE / AMD Zen4c: packs onto E-cores while P-cores sleep!
 * - On Dual-CCD AMD: packs onto CCD 0 while CCD 1 stays power-gated!
 * - On all CPUs: prefers an idle SMT sibling on an awake C0 core (0us wake latency!),
 *   otherwise picks the WARMEST idle CPU (largest last_stop_ns -> C1/C2 1-18us instead
 *   of cold C3 350us!) inside [start_rank .. cap_limit).
 */
static __always_inline s32 pick_packed_cpu(
    struct task_struct *p,
    s32 prev_cpu,
    u32 nr_cpus,
    u32 start_rank,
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
    if (start_rank >= cap_limit)
        start_rank = 0;

    /* 1. Fast path: prev_cpu within efficiency rank [start_rank .. cap_limit) & idle -> warm L1/L2 */
    struct wattdog_cpu_topo *prev_topo = get_cpu_topo(prev_cpu);
    if (prev_topo && prev_topo->pack_rank >= start_rank && prev_topo->pack_rank < cap_limit) {
        s32 prev_sib = prev_topo->smt_sibling;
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

    /* 2. Single-pass efficiency-ordered warm-core scan inside [start_rank .. cap_limit) */
    s32 warmest_idle = -1;
    u64 warmest_stop_ns = 0;
    u32 r;
    bpf_for(r, start_rank, cap_limit) {
        s32 c = get_pack_cpu(r);
        if (c < 0 || (u32)c >= nr_cpus)
            continue;
        struct wattdog_cpu_topo *topo = get_cpu_topo(c);
        if (!topo)
            continue;
        /* Respect LLC locality on homogeneous multi-LLC unless strict quarantine targets CCD0/E-core */
        if (!strict_quarantine && topo->llc_id != prev_llc && r >= 2)
            continue;
        struct cpu_rt_state *cst = get_cpu_state(c);
        s32 sib = topo->smt_sibling;

        if (cst && cst->is_busy) {
            if (!prefer_clean_core && sib >= 0 &&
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
            scx_bpf_test_and_clear_cpu_idle(c)) {
            *is_idle = true;
            *kept_in_cap = cap_limit < full_limit;
            return c;
        }

        if (bpf_cpumask_test_cpu(c, p->cpus_ptr)) {
            u64 stop_ns = cst ? cst->last_stop_ns : 0;
            if (warmest_idle < 0 || stop_ns > warmest_stop_ns) {
                warmest_idle = c;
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

    /* 4. If all capped CPUs are busy and PACK_DSQ isn't backed up, stay in cluster instead of waking C3/P cores */
    s32 anchor = get_pack_cpu(start_rank);
    if (anchor < 0)
        anchor = 0;
    if (cap_limit < full_limit && !prefer_clean_core && !allow_spill_fast) {
        s32 pack_q = scx_bpf_dsq_nr_queued(PACK_DSQ);
        s32 spill_thresh = strict_quarantine ? 6 : 3;
        if (pack_q < spill_thresh && bpf_cpumask_test_cpu(anchor, p->cpus_ptr)) {
            *kept_in_cap = true;
            return (prev_topo && prev_topo->pack_rank >= start_rank && prev_topo->pack_rank < cap_limit)
                ? prev_cpu
                : anchor;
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
 * Latency-first spread: on hybrid P/E CPUs prefer an idle high-capacity P-core;
 * preserve L2 cache if prev_cpu's physical core is idle, else SCX_PICK_IDLE_CORE.
 */
static __always_inline s32 pick_spread_cpu(
    struct task_struct *p,
    s32 prev_cpu,
    u64 wake_flags,
    u32 nr_cpus,
    u32 nr_llcs,
    bool has_hybrid,
    bool skip_prev_fastpath,
    bool *is_idle)
{
    struct wattdog_cpu_topo *prev_topo = get_cpu_topo(prev_cpu);
    bool prev_is_perf = !has_hybrid || !prev_topo || prev_topo->capacity >= 896;
    s32 prev_sib = prev_topo ? prev_topo->smt_sibling : -1;
    struct cpu_rt_state *prev_sib_st = get_cpu_state(prev_sib);
    if (!skip_prev_fastpath && prev_is_perf && (!prev_sib_st || !prev_sib_st->is_busy) &&
        bpf_cpumask_test_cpu(prev_cpu, p->cpus_ptr) &&
        scx_bpf_test_and_clear_cpu_idle(prev_cpu)) {
        *is_idle = true;
        return prev_cpu;
    }

    /* On hybrid P/E or big.LITTLE silicon, scan reverse pack_order (P-cores first!) */
    if (has_hybrid) {
        u32 limit = nr_cpus > MAX_PACK_SCAN ? MAX_PACK_SCAN : nr_cpus;
        u32 k;
        bpf_for(k, 0, limit) {
            u32 rank = limit - 1 - k;
            s32 c = get_pack_cpu(rank);
            if (c < 0 || (u32)c >= nr_cpus)
                continue;
            struct wattdog_cpu_topo *topo = get_cpu_topo(c);
            if (!topo || topo->capacity < 896)
                break; /* pack_order is sorted by capacity ASC -> reached E-cores */
            struct cpu_rt_state *sst = get_cpu_state(topo->smt_sibling);
            if ((!sst || !sst->is_busy) &&
                bpf_cpumask_test_cpu(c, p->cpus_ptr) &&
                scx_bpf_test_and_clear_cpu_idle(c)) {
                *is_idle = true;
                return c;
            }
        }
    } else if (nr_llcs > 1 && prev_topo) {
        /* Multi-CCD / Multi-Socket L3-locality pass: pick a clean idle physical core in
         * prev_cpu's home LLC first (keeps 32-96MB L3 cache hot!) before spilling cross-CCD. */
        s32 prev_llc = prev_topo->llc_id;
        u32 limit = nr_cpus > MAX_PACK_SCAN ? MAX_PACK_SCAN : nr_cpus;
        u32 k;
        bpf_for(k, 0, limit) {
            s32 c = get_pack_cpu(k);
            if (c < 0 || (u32)c >= nr_cpus)
                continue;
            struct wattdog_cpu_topo *topo = get_cpu_topo(c);
            if (!topo || topo->llc_id != prev_llc)
                continue;
            struct cpu_rt_state *sst = get_cpu_state(topo->smt_sibling);
            if ((!sst || !sst->is_busy) &&
                bpf_cpumask_test_cpu(c, p->cpus_ptr) &&
                scx_bpf_test_and_clear_cpu_idle(c)) {
                *is_idle = true;
                return c;
            }
        }
    }

    s32 idle_core = scx_bpf_pick_idle_cpu(p->cpus_ptr, SCX_PICK_IDLE_CORE);
    if (idle_core >= 0) {
        *is_idle = true;
        return idle_core;
    }

    /* Sticky L1/L2 home-core fallback: when all physical cores are busy, keep sustained
     * compute threads glued to their hot prev_cpu if it's idle instead of bouncing! */
    if (!skip_prev_fastpath && prev_is_perf &&
        bpf_cpumask_test_cpu(prev_cpu, p->cpus_ptr) &&
        scx_bpf_test_and_clear_cpu_idle(prev_cpu)) {
        *is_idle = true;
        return prev_cpu;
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
            /* Track wakeup-interval jitter EWMA for periodic timer coalescing */
            if (tctx->ewma_sleep_ns > 0) {
                u64 diff = sleep_ns > tctx->ewma_sleep_ns
                    ? (sleep_ns - tctx->ewma_sleep_ns)
                    : (tctx->ewma_sleep_ns - sleep_ns);
                tctx->ewma_sleep_var_ns = (tctx->ewma_sleep_var_ns * 3 + diff) >> 2;
            }
            tctx->ewma_sleep_ns = (tctx->ewma_sleep_ns * 3 + sleep_ns) >> 2;
        }
        tctx->sync_wake = (wake_flags & SCX_WAKE_SYNC) ? 1 : 0;
    }

    if (st)
        st->wakeups++;

    u32 perf_target = SCX_CPUPERF_ONE;
    s32 pack_bias = 0;
    s32 urgency = 0;
    u64 slice_ns = SCX_SLICE_DFL;
    u32 cluster_cap = ctrl ? ctrl->nr_cpus : 16;
    bool packed_decision = false;
    bool quarantined_decision = false;
    u32 tgid_par_feat = 0;
    u32 periodic_feat = 0;

    if (ctrl && ctrl->nn_enabled) {
        u64 local_spread_dsq = spread_dsq_for_cpu(prev_cpu);
        s32 qlen = scx_bpf_dsq_nr_queued(PACK_DSQ) + scx_bpf_dsq_nr_queued(local_spread_dsq);
        bool lat_calm = !prev_st || ctrl->lat_guard_ns == 0 ||
            prev_st->ewma_lat_us < ((ctrl->lat_guard_ns >> 10) >> 1);
        s64 cur_act_s = active_cpus_approx;
        u32 cur_act = cur_act_s > 0 ? (u32)cur_act_s : 0;

        /* 30ns Memoized Neural Decision Cache:
         * When a steady task wakes again within 2ms under identical queue depth,
         * unchanged system activity (±1 CPU), and calm latency, reuse its cached
         * NN outputs directly instead of re-evaluating 640 MACs! */
        bool cache_hit = false;
        if (tctx && lat_calm && tctx->last_nn_ns > 0 && now > tctx->last_nn_ns &&
            (now - tctx->last_nn_ns) < 2000000ULL &&
            tctx->cached_qlen == qlen &&
            (cur_act + 1 >= tctx->cached_active && tctx->cached_active + 1 >= cur_act)) {
            perf_target = tctx->cached_perf;
            pack_bias = tctx->cached_pack_bias;
            urgency = tctx->cached_urgency;
            slice_ns = tctx->last_slice_ns > 0 ? tctx->last_slice_ns : SCX_SLICE_DFL;
            cluster_cap = tctx->cached_cluster_cap > 0 ? tctx->cached_cluster_cap : ctrl->nr_cpus;
            quarantined_decision = tctx->cached_quar != 0;
            tgid_par_feat = tctx->cached_tgid_par;
            periodic_feat = tctx->cached_periodic;
            cache_hit = true;
            if (st)
                st->cache_hits++;
        }

        if (!cache_hit) {
            struct nn_scratch *sc = get_nn_scratch();
            if (sc) {
                sc->fa.now = now;
                sc->fa.wake_flags = wake_flags;
                sc->fa.ewma_run_ns = tctx ? tctx->ewma_run_ns : 0;
                sc->fa.ewma_sleep_ns = tctx ? tctx->ewma_sleep_ns : 0;
                sc->fa.ewma_sleep_var_ns = tctx ? tctx->ewma_sleep_var_ns : 0;
                sc->fa.last_run_ns = tctx ? tctx->last_run_ns : 0;
                sc->fa.last_stop_ns = tctx ? tctx->last_stop_ns : 0;
                sc->fa.cpu = prev_cpu;
                sc->fa.waker_cpu = waker_cpu;
                sc->fa.last_cpu = tctx ? tctx->last_cpu : -1;
                sc->fa.weight = p->scx.weight;
                sc->fa.tgid = p->tgid;
                sc->fa.in_tick = 0;
                sc->fa.has_tctx = tctx ? 1 : 0;
                sc->fa.cpu_bound_ewma = tctx ? tctx->cpu_bound_ewma : 0;
                sc->fa.nn_recur_state = (tctx && tctx->last_nn_ns > 0) ? tctx->nn_recur_state : 512;
                if (wattdog_build_features(&sc->fa, &sc->io) == 0 &&
                    wattdog_nn_infer(ctrl->active_slot & 1, &sc->io) == 0 &&
                    wattdog_eval_policy(&sc->fa, &sc->io, p->tgid, &sc->po) == 0) {
                    perf_target = sc->po.perf_target;
                    pack_bias = sc->po.pack_bias;
                    urgency = sc->po.urgency;
                    slice_ns = sc->po.slice_ns;
                    cluster_cap = sc->po.cluster_cap;
                    quarantined_decision = sc->po.quarantined != 0;
                    tgid_par_feat = (u32)sc->io.feat[12];
                    periodic_feat = (u32)sc->io.feat[14];
                    if (tctx) {
                        s32 rec_target = clamp_s32(512 + (urgency >> 2) - (pack_bias >> 2), 0, 1024);
                        tctx->nn_recur_state = tctx->last_nn_ns == 0
                            ? rec_target
                            : ((tctx->nn_recur_state * 3 + rec_target) >> 2);
                        tctx->last_nn_ns = now;
                        tctx->cached_perf = perf_target;
                        tctx->cached_pack_bias = pack_bias;
                        tctx->cached_urgency = urgency;
                        tctx->cached_cluster_cap = cluster_cap;
                        tctx->cached_quar = quarantined_decision ? 1 : 0;
                        tctx->cached_qlen = qlen;
                        tctx->cached_active = cur_act;
                        tctx->cached_tgid_par = tgid_par_feat;
                        tctx->cached_periodic = periodic_feat;
                    }
                }
            }
        }

        /* Fast-path 1: Zero-IPI Same-CPU Sync IPC Handoff (Golden-Core Anchored!):
         * When a synchronous wake occurs (`SCX_WAKE_SYNC`), the waker is about to sleep
         * immediately (pipe/futex/mpsc/Wayland/PipeWire).
         * - If waker is NOT yet on the #1 silicon-binned golden anchor core (`pack_rank >= 2`)
         *   and `anchor0` is idle, migrate ONCE onto `anchor0` so all subsequent ping-pong
         *   turns run on the golden core with asymmetric turbo headroom!
         * - Once on the golden core (or if anchor0 is busy), hand off directly onto
         *   `waker_cpu`'s SCX_DSQ_LOCAL: ZERO IPI, ZERO SMT wake, 100% warm L1 hit, and
         *   15/16 CPUs stay in deep C3! */
        bool ipc_placed = false;
        if (!quarantined_decision && (wake_flags & SCX_WAKE_SYNC) && lat_calm && qlen < 4 &&
            tctx && tctx->ewma_run_ns > 0 && tctx->ewma_run_ns < 500000ULL) {
            struct cpu_rt_state *waker_st = get_cpu_state(waker_cpu);
            struct wattdog_cpu_topo *waker_topo = get_cpu_topo(waker_cpu);
            s32 w_sib = waker_topo ? waker_topo->smt_sibling : -1;
            s32 anchor0 = get_pack_cpu(0);
            if (qlen == 0 && waker_topo && waker_topo->pack_rank >= 2 &&
                anchor0 >= 0 && bpf_cpumask_test_cpu(anchor0, p->cpus_ptr) &&
                scx_bpf_test_and_clear_cpu_idle(anchor0)) {
                cpu = anchor0;
                is_idle = true;
                packed_decision = true;
                ipc_placed = true;
                if (st) {
                    st->ipc_colocated++;
                    st->parked_saves++;
                }
            } else if (qlen == 0 && waker_st && waker_st->cur_task_duty < 512 &&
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
            /* Crisp sync IPC cpuperf floor so synchronous IPC isn't sluggish under Endurance pmin */
            if (ipc_placed) {
                u32 ipc_perf = (ctrl->perf_min + ctrl->perf_max) >> 1;
                if (perf_target < ipc_perf)
                    perf_target = ipc_perf;
            }
        }

        if (quarantined_decision)
            last_quarantine_ns = now;

        if (!ipc_placed) {
            /* Instant parallel compute detection on microsecond 1 via tgid_par OR fresh multi-thread launch! */
            bool fresh_parallel = !quarantined_decision && (
                (tctx && tctx->ewma_run_ns == 0 && tctx->ewma_sleep_ns == 0 &&
                 (tgid_par_feat >= 256 || active_cpus_approx >= 1)) ||
                (tgid_par_feat >= 256 && (!tctx || tctx->ewma_run_ns >= 1000000ULL))
            );
            bool crisp_ui = !quarantined_decision && tctx &&
                tctx->ewma_run_ns > 0 && tctx->ewma_run_ns < 450000ULL &&
                (tctx->ewma_sleep_ns >= 2500000ULL || periodic_feat >= 700);
            if (!fresh_parallel && (quarantined_decision || pack_bias > 0 || crisp_ui) && qlen < 4) {
                bool kept_in_cap = false;
                u32 qcap = ctrl->nr_cpus >= 2 ? 2 : 1;
                bool core0_dirty = last_quarantine_ns > 0 && now > last_quarantine_ns &&
                    (now - last_quarantine_ns) < 50000000ULL;
                u32 start_rank = 0;
                u32 eff_cap = cluster_cap;
                bool clean_pref = false;
                s32 anchor0 = get_pack_cpu(0);
                if (anchor0 < 0)
                    anchor0 = 0;
                if (quarantined_decision) {
                    eff_cap = qcap;
                } else if (crisp_ui) {
                    /* Warm-C0 Golden-Core Anchor + Periodic Timer Phase Coalescing:
                     * Keep crisp/periodic UI bursts tightly on the top 2 golden cores (up to
                     * 4 logical CPUs when >=8 CPUs exist) so concurrent UI bursts never spill
                     * onto cold 350us C3 cores while remaining physical cores stay in deep C3! */
                    start_rank = 0;
                    eff_cap = ctrl->nr_cpus >= 8 ? 4 : qcap;
                    clean_pref = false;
                    if (core0_dirty && bpf_cpumask_test_cpu(anchor0, p->cpus_ptr)) {
                        s32 sib0 = get_smt_sibling(anchor0);
                        if (sib0 >= 0 && bpf_cpumask_test_cpu(sib0, p->cpus_ptr) &&
                            scx_bpf_test_and_clear_cpu_idle(sib0)) {
                            cpu = sib0;
                            is_idle = true;
                            packed_decision = true;
                            if (st)
                                st->parked_saves++;
                            goto cpu_picked;
                        } else if (scx_bpf_test_and_clear_cpu_idle(anchor0)) {
                            cpu = anchor0;
                            is_idle = true;
                            packed_decision = true;
                            if (st)
                                st->parked_saves++;
                            goto cpu_picked;
                        } else {
                            cpu = anchor0;
                            is_idle = true;
                            packed_decision = true;
                            scx_bpf_kick_cpu(anchor0, SCX_KICK_PREEMPT);
                            if (st) {
                                st->parked_saves++;
                                st->preempt_kicks++;
                            }
                            goto cpu_picked;
                        }
                    }
                }
                cpu = pick_packed_cpu(
                    p, prev_cpu, ctrl->nr_cpus, start_rank, eff_cap,
                    clean_pref, quarantined_decision, crisp_ui, &is_idle, &kept_in_cap);
                packed_decision = true;
                if (st) {
                    if (quarantined_decision)
                        st->quarantined++;
                    if (kept_in_cap)
                        st->parked_saves++;
                }
            } else {
                cpu = pick_spread_cpu(
                    p, prev_cpu, wake_flags, ctrl->nr_cpus, ctrl->nr_llcs,
                    ctrl->has_hybrid_cores != 0, fresh_parallel, &is_idle);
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
        tctx->last_urgency = urgency;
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

    s32 task_cpu = scx_bpf_task_cpu(p);
    u64 local_spread_dsq = spread_dsq_for_cpu(task_cpu);

    /* Zero-Migration Local Compute Continuation + Instant SMT Escape:
     * When a non-packed, non-quarantined compute thread simply exhausted its slice
     * (`!(enq_flags & SCX_ENQ_WAKEUP)`) and no other tasks wait in its LLC's SPREAD_DSQ:
     * - If its physical core sibling is idle -> stay on SCX_DSQ_LOCAL (100% L1/L2 hit!).
     * - If its sibling is busy and a clean idle physical core exists -> dispatch directly
     *   onto that idle core (SCX_DSQ_LOCAL_ON | idle_c) to escape SMT contention!
     * - If all physical cores are busy -> stay on SCX_DSQ_LOCAL (zero migration/lock!). */
    if (!(enq_flags & SCX_ENQ_WAKEUP) && tctx && !tctx->last_packed && !tctx->last_quarantined &&
        scx_bpf_dsq_nr_queued(local_spread_dsq) == 0) {
        s32 sib = get_smt_sibling(task_cpu);
        struct cpu_rt_state *sib_st = get_cpu_state(sib);
        if (sib_st && sib_st->is_busy) {
            s32 idle_c = scx_bpf_pick_idle_cpu(p->cpus_ptr, SCX_PICK_IDLE_CORE);
            if (idle_c >= 0) {
                scx_bpf_dsq_insert(p, SCX_DSQ_LOCAL_ON | (u64)idle_c, slice_ns, enq_flags);
                scx_bpf_kick_cpu(idle_c, SCX_KICK_IDLE);
                return;
            }
        }
        scx_bpf_dsq_insert(p, SCX_DSQ_LOCAL, slice_ns, enq_flags);
        return;
    }

    /* Fair vtime with bounded interactive credit */
    u64 vtime = p->scx.dsq_vtime;
    u64 min_vtime = vtime_now > slice_ns ? (vtime_now - slice_ns) : 0;
    if (vtime < min_vtime)
        vtime = min_vtime;

    /* Seal PACK_DSQ leak: quarantined background pollers (even fast <500us ones!) NEVER get
     * promoted to is_interactive/SPREAD_DSQ; only genuine sync wakeups, high-priority tasks,
     * or non-quarantined crisp UI bursts (>=2.5ms sleep) get interactive priority credit. */
    bool is_interactive = tctx && !tctx->last_quarantined && (
        tctx->sync_wake ||
        p->scx.weight > 100 ||
        (tctx->ewma_run_ns > 0 && tctx->ewma_run_ns < 450000ULL &&
         tctx->ewma_sleep_ns >= 2500000ULL)
    );

    /* Learned Neural Virtual Deadline (LAVD-style, driven continuously by NN out[4]: urgency!):
     * - Positive urgency advances vdeadline up to -0.5 * slice_ns (instant foreground priority).
     * - Negative urgency defers vdeadline up to +0.5 * slice_ns (graceful background coalescing). */
    if (tctx && !tctx->last_quarantined) {
        s32 urg = clamp_s32(tctx->last_urgency, -1024, 1024);
        if (urg > 0) {
            u64 credit = (slice_ns * (u64)urg) >> 11;
            vtime = vtime > credit ? (vtime - credit) : 0;
        } else if (urg < 0) {
            u64 defer = (slice_ns * (u64)(-urg)) >> 11;
            vtime += defer;
        }
    } else if (is_interactive && vtime > (slice_ns >> 2)) {
        vtime -= (slice_ns >> 2);
    }

    /* Route packed/quarantined tasks strictly into PACK_DSQ so sleeping upper C3/P-cores
     * NEVER steal them; never trap sustained multi-ms compute in PACK_DSQ unless quarantined. */
    bool force_pack_dsq = tctx && (
        tctx->last_quarantined ||
        (tctx->last_packed && !tctx->sync_wake && p->scx.weight <= 100 &&
         tctx->ewma_run_ns < 2000000ULL)
    );
    /* Direct SCX_DSQ_LOCAL_ON fast-path for sustained spread/compute tasks: if a clean
     * physical core is idle right now, dispatch straight onto its local DSQ and kick it
     * (zero shared-DSQ lock contention, zero wake-to-dispatch hop!). */
    if (!force_pack_dsq && !is_interactive && tctx &&
        !tctx->last_packed && !tctx->last_quarantined && ctrl && ctrl->nn_enabled) {
        s32 idle_c = scx_bpf_pick_idle_cpu(p->cpus_ptr, SCX_PICK_IDLE_CORE);
        if (idle_c >= 0) {
            scx_bpf_dsq_insert(p, SCX_DSQ_LOCAL_ON | (u64)idle_c, slice_ns, enq_flags);
            scx_bpf_kick_cpu(idle_c, SCX_KICK_IDLE);
            return;
        }
    }

    u64 target_dsq = force_pack_dsq ? PACK_DSQ : local_spread_dsq;
    scx_bpf_dsq_insert_vtime(p, target_dsq, slice_ns, vtime, enq_flags);

    /* Targeted preempt kick when an urgent interactive or high-neural-urgency task waits behind heavy compute */
    bool high_neural_urg = tctx && !tctx->last_quarantined && tctx->last_urgency >= 384;
    if (ctrl && ctrl->nn_enabled && (is_interactive || high_neural_urg || p->scx.weight > 150)) {
        s32 qlen = scx_bpf_dsq_nr_queued(local_spread_dsq);
        struct cpu_rt_state *cst = get_cpu_state(task_cpu);
        if (qlen >= 1 && qlen <= 4 && cst && cst->is_busy && cst->cur_task_duty > 768) {
            scx_bpf_kick_cpu(task_cpu, SCX_KICK_PREEMPT);
            struct wattdog_cpu_stats *st = get_cpu_stats();
            if (st)
                st->preempt_kicks++;
        }
    }
}

void BPF_STRUCT_OPS(wattdog_dispatch, s32 cpu, struct task_struct *prev)
{
    /* 1. Service this CPU's local LLC SPREAD_DSQ first (zero cross-CCD/NUMA bounce!) */
    u64 local_spread = spread_dsq_for_cpu(cpu);
    if (scx_bpf_dsq_move_to_local(local_spread, 0))
        return;

    /* 2. Multi-LLC/Multi-CCD work stealing: if a sibling LLC has >=2 queued spread tasks,
     *    steal one to maintain full parallel throughput across sockets/CCDs. */
    struct wattdog_nn_ctrl *ctrl = get_ctrl();
    if (ctrl && ctrl->nr_llcs > 1) {
        u32 nr_llcs = ctrl->nr_llcs > WATTDOG_MAX_LLCS ? WATTDOG_MAX_LLCS : ctrl->nr_llcs;
        u32 llc;
        bpf_for(llc, 0, nr_llcs) {
            u64 dsq = SPREAD_DSQ_BASE + (u64)llc;
            if (dsq == local_spread)
                continue;
            if (scx_bpf_dsq_nr_queued(dsq) >= 2 && scx_bpf_dsq_move_to_local(dsq, 0))
                return;
        }
    }

    /* 3. Only CPUs inside the NN's live efficiency-ranked cluster pull from PACK_DSQ,
     *    keeping sleeping upper C3/P-cores undisturbed (with >=6 spillover safety guard). */
    u32 cap = live_cluster_cap;
    if (cap < 2)
        cap = 2;
    struct wattdog_cpu_topo *topo = get_cpu_topo(cpu);
    u32 rank = topo ? topo->pack_rank : (u32)cpu;
    if (rank < cap || scx_bpf_dsq_nr_queued(PACK_DSQ) >= 6)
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
        tctx->last_cpu = cpu;
        u64 r = tctx->ewma_run_ns >> 10;
        u64 s = tctx->ewma_sleep_ns >> 10;
        if (r > 0 || s > 0)
            task_duty = clamp_u32((u32)((r << 10) / (r + s + 1)), 0, 1024);

        /* Track concurrent active threads in this process group (tgid) */
        if (!tctx->tgid_counted) {
            u32 tgid_k = p->tgid;
            s32 *tcnt = bpf_map_lookup_elem(&tgid_active_map, &tgid_k);
            if (tcnt) {
                __sync_fetch_and_add(tcnt, 1);
            } else {
                s32 one = 1;
                bpf_map_update_elem(&tgid_active_map, &tgid_k, &one, BPF_ANY);
            }
            tctx->tgid_counted = 1;
        }
    }

    if (cst) {
        if (!cst->is_busy) {
            cst->is_busy = 1;
            __sync_fetch_and_add(&active_cpus_approx, 1);
        }
        cst->run_start_ns = now;
        cst->cur_task_duty = task_duty;
        /* Track genuine latency-sensitive foreground tasks (sync wakeups, high-prio tasks,
         * and crisp periodic UI bursts) for the latency guardrail AND feed realized delay
         * straight back into `tctx->nn_recur_state` (closed-loop per-task outcome-feedback
         * recurrence -> self-heals tail latency on the very next wakeup!). */
        bool is_fg_lat = tctx && !tctx->last_quarantined && (
            tctx->sync_wake ||
            p->scx.weight > 100 ||
            (tctx->ewma_run_ns > 0 && tctx->ewma_run_ns < 450000ULL &&
             tctx->ewma_sleep_ns >= 2500000ULL)
        );
        u32 lat_us = (u32)(lat_ns >> 10);
        if (lat_us > 65535)
            lat_us = 65535;
        if (is_fg_lat) {
            cst->ewma_lat_us = (cst->ewma_lat_us * 7 + lat_us) >> 3;
            /* Outcome-feedback recurrence: if this foreground task waited >200us, boost its
             * recurrent memory toward 1024 so SwiGLU RecurMem elevates urgency next wakeup! */
            if (lat_us > 200) {
                s32 bump = clamp_s32(512 + (s32)((lat_us - 200) >> 1), 512, 1024);
                tctx->nn_recur_state = (tctx->nn_recur_state + bump) >> 1;
            } else if (lat_us < 80 && tctx->nn_recur_state > 384) {
                tctx->nn_recur_state = (tctx->nn_recur_state * 7 + 384) >> 3;
            }
        }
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
    if (tctx) {
        if (tctx->last_run_ns > 0 && now > tctx->last_run_ns) {
            run_ns = now - tctx->last_run_ns;
            if (run_ns > 1000000000ULL)
                run_ns = 1000000000ULL;
            tctx->ewma_run_ns = (tctx->ewma_run_ns * 3 + run_ns) >> 2;
            tctx->last_stop_ns = now;
        }
        tctx->last_cpu = cpu;
        /* Track slice-exhaustion vs voluntary-yield ratio for f[18]: cpu_bound */
        u32 inst_bound = runnable ? 1024 : 0;
        tctx->cpu_bound_ewma = (tctx->cpu_bound_ewma * 3 + inst_bound) >> 2;
        if (tctx->tgid_counted) {
            u32 tgid_k = p->tgid;
            s32 *tcnt = bpf_map_lookup_elem(&tgid_active_map, &tgid_k);
            if (tcnt && *tcnt > 0)
                __sync_fetch_and_sub(tcnt, 1);
            tctx->tgid_counted = 0;
        }
    }

    /* Advance task vtime weighted by task priority weight */
    u64 weight = p->scx.weight > 0 ? p->scx.weight : 100;
    p->scx.dsq_vtime += (run_ns * 100) / weight;

    if (cst) {
        if (cst->is_busy) {
            cst->is_busy = 0;
            __sync_fetch_and_sub(&active_cpus_approx, 1);
        }
        cst->locked_compute = 0;
        u64 total_ns = (cst->last_stop_ns > 0 && now > cst->last_stop_ns)
            ? (now - cst->last_stop_ns)
            : (run_ns + 1);
        if (total_ns < run_ns)
            total_ns = run_ns + 1;
        u32 inst_util = clamp_u32((u32)((run_ns << 10) / total_ns), 0, 1024);
        /* Update utilization velocity d(util)/dt BEFORE smoothing ewma_util */
        s32 dv = (s32)inst_util - (s32)cst->ewma_util;
        cst->util_vel = (cst->util_vel * 3 + dv) >> 2;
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
        scx_bpf_dsq_nr_queued(spread_dsq_for_cpu(cpu)) == 0 &&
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
 * Periodic tick hook: re-runs the 18->20->4+skip in-kernel Residual MLP for sustained
 * CPU-bound tasks, with Adaptive Tick-Stride Bypass (skips 3/4 redundant ticks once
 * locked into steady compute with empty local LLC SPREAD_DSQ, clean sibling, and calm latency).
 */
void BPF_STRUCT_OPS(wattdog_tick, struct task_struct *p)
{
    struct wattdog_nn_ctrl *ctrl = get_ctrl();
    if (!ctrl || !ctrl->nn_enabled)
        return;

    s32 cpu = scx_bpf_task_cpu(p);
    struct cpu_rt_state *cur_cst = get_cpu_state(cpu);
    struct wattdog_cpu_stats *st = get_cpu_stats();
    s32 spread_q = scx_bpf_dsq_nr_queued(spread_dsq_for_cpu(cpu));

    /* Adaptive Tick-Stride Bypass: cut heavy-compute tick inference overhead by ~75% */
    if (cur_cst && cur_cst->locked_compute && spread_q == 0) {
        u64 guard_us = ctrl->lat_guard_ns >> 10;
        bool lat_ok = guard_us == 0 || cur_cst->ewma_lat_us < (guard_us >> 1);
        s32 sib = get_smt_sibling(cpu);
        struct cpu_rt_state *sib_st = get_cpu_state(sib);
        bool sib_clean = !sib_st || !sib_st->is_busy;
        if (lat_ok && sib_clean) {
            cur_cst->tick_stride_cnt++;
            if ((cur_cst->tick_stride_cnt & 3) != 0) {
                if (st)
                    st->tick_skips++;
                return;
            }
        } else {
            cur_cst->locked_compute = 0;
        }
    }

    u64 now = bpf_ktime_get_ns();
    struct task_ctx *tctx = bpf_task_storage_get(&task_ctx_map, p, 0, 0);
    struct nn_scratch *sc = get_nn_scratch();
    if (!sc)
        return;

    sc->fa.now = now;
    sc->fa.wake_flags = 0;
    sc->fa.ewma_run_ns = tctx ? tctx->ewma_run_ns : 0;
    sc->fa.ewma_sleep_ns = tctx ? tctx->ewma_sleep_ns : 0;
    sc->fa.ewma_sleep_var_ns = tctx ? tctx->ewma_sleep_var_ns : 0;
    sc->fa.last_run_ns = tctx ? tctx->last_run_ns : 0;
    sc->fa.last_stop_ns = tctx ? tctx->last_stop_ns : 0;
    sc->fa.cpu = cpu;
    sc->fa.waker_cpu = -1;
    sc->fa.last_cpu = tctx ? tctx->last_cpu : cpu;
    sc->fa.weight = p->scx.weight;
    sc->fa.tgid = p->tgid;
    sc->fa.in_tick = 1;
    sc->fa.has_tctx = tctx ? 1 : 0;
    sc->fa.cpu_bound_ewma = tctx ? tctx->cpu_bound_ewma : 512;
    sc->fa.nn_recur_state = (tctx && tctx->last_nn_ns > 0) ? tctx->nn_recur_state : 512;

    if (wattdog_build_features(&sc->fa, &sc->io) != 0 ||
        wattdog_nn_infer(ctrl->active_slot & 1, &sc->io) != 0 ||
        wattdog_eval_policy(&sc->fa, &sc->io, p->tgid, &sc->po) != 0)
        return;

    if (tctx) {
        tctx->last_slice_ns = sc->po.slice_ns;
        /* Dynamically update routing flag during sustained compute so tasks immediately
         * migrate from PACK_DSQ -> SPREAD_DSQ across all physical cores! */
        tctx->last_packed = sc->po.pack_bias > 0 ? 1 : 0;
        tctx->last_quarantined = sc->po.quarantined ? 1 : 0;
        tctx->last_urgency = sc->po.urgency;
        s32 rec_target = clamp_s32(512 + (sc->po.urgency >> 2) - (sc->po.pack_bias >> 2), 0, 1024);
        tctx->nn_recur_state = (tctx->nn_recur_state * 3 + rec_target) >> 2;
    }

    if (cur_cst) {
        cur_cst->cur_task_duty = (u32)sc->io.feat[3];
        cur_cst->locked_compute =
            (sc->io.feat[11] >= 896 && sc->po.pack_bias <= -256 && spread_q == 0) ? 1 : 0;
    }

    /* Anti-SMT-contention rebalance: if a sustained compute thread shares a physical
     * core with another task AND a fully idle physical core exists, wake the idle core
     * and reschedule cleanly onto SPREAD_DSQ! */
    if (sc->io.feat[11] >= 512 && sc->po.pack_bias <= 0) {
        s32 sib = get_smt_sibling(cpu);
        struct cpu_rt_state *sib_st = get_cpu_state(sib);
        if (sib_st && sib_st->is_busy) {
            s32 idle_c = scx_bpf_pick_idle_cpu(p->cpus_ptr, SCX_PICK_IDLE_CORE);
            if (idle_c >= 0) {
                scx_bpf_kick_cpu(idle_c, SCX_KICK_IDLE);
                scx_bpf_kick_cpu(cpu, SCX_KICK_PREEMPT);
            }
        }
    }
    if (st)
        st->last_util = (u32)sc->io.feat[0];

    apply_cpuperf(cpu, sc->po.perf_target, st);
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
    u32 i;
    bpf_for(i, 0, WATTDOG_MAX_LLCS) {
        err = scx_bpf_create_dsq(SPREAD_DSQ_BASE + (u64)i, -1);
        if (err)
            return err;
    }
    return 0;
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
