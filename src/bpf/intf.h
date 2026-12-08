#ifndef __WATTDOG_INTF_H
#define __WATTDOG_INTF_H

#ifndef __VMLINUX_H__
#include <stdint.h>
typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
typedef int32_t s32;
typedef int64_t s64;
#endif

#define WATTDOG_MAX_CPUS    128
#define WATTDOG_NN_IN       10
#define WATTDOG_NN_HIDDEN   16
#define WATTDOG_NN_OUT      3
#define WATTDOG_NN_SCALE    1024
#define WATTDOG_NN_SHIFT    10
#define WATTDOG_LAT_BUCKETS 16
#define WATTDOG_COMM_LEN    16
#define WATTDOG_PID_MAX     512

/*
 * Quantized Q10 fixed-point MLP: 10 -> 16 (branchless ReLU) -> 3
 * Total parameters: 10*16 + 16 + 16*3 + 3 = 227 s32 weights.
 * Value 1024 represents 1.0.
 *
 * Inputs (all Q10 [0..1024]):
 *   0: cpu_util        (idle-decayed + in-flight CPU utilization EWMA)
 *   1: runq_pressure   (global shared DSQ depth pressure)
 *   2: wake_rate       (per-CPU wakeup rate EWMA)
 *   3: task_duty       (task burst duty ratio: short burst -> 0, compute -> 1024)
 *   4: recent_lat      (recent scheduling latency EWMA, 0..4ms -> 0..1024)
 *   5: active_ratio    (fraction of system CPUs currently active)
 *   6: sibling_busy    (1024 if SMT sibling is busy, else 0)
 *   7: is_sync_wake    (synchronous or short-interactive wakeup hint)
 *   8: power_pressure  (live AC/Battery + thermal headroom signal from userspace)
 *   9: task_prio       (normalized task priority weight: nice +19 -> 0, 0 -> 512, -20 -> 1024)
 *
 * Outputs (Q10):
 *   0: perf_delta      (centered at +512 -> mapped into [perf_min .. perf_max])
 *   1: pack_bias       (>0 packs onto awake cores for C3 savings, <=0 spreads for p99)
 *   2: slice_delta     (centered at +512 -> mapped into [slice_min_ns .. slice_max_ns])
 */
struct wattdog_nn_weights {
    s32 w1[WATTDOG_NN_HIDDEN][WATTDOG_NN_IN];
    s32 b1[WATTDOG_NN_HIDDEN];
    s32 w2[WATTDOG_NN_OUT][WATTDOG_NN_HIDDEN];
    s32 b2[WATTDOG_NN_OUT];
};

/*
 * Static CPU topology & capacity descriptor populated from sysfs at attach time.
 */
struct wattdog_cpu_topo {
    s32 smt_sibling; /* SMT sibling CPU ID, or -1 if none */
    s32 llc_id;      /* Last-level cache / CCX domain ID */
    u32 core_id;     /* Physical core index */
    u32 capacity;    /* Relative CPU capacity [1..1024] (hybrid P/E-core & preferred core) */
};

/*
 * Live control parameters updated atomically from userspace.
 * Double-buffering active_slot (0 or 1) lets userspace hot-swap NN weights
 * with zero locks or stalls in the kernel scheduling fast path.
 */
struct wattdog_nn_ctrl {
    u32 active_slot;
    u32 nn_enabled;
    u32 perf_min;        /* Minimum SCX cpuperf target [64..1024] */
    u32 perf_max;        /* Maximum SCX cpuperf target [64..1024] */
    u64 lat_guard_ns;    /* Hard latency guardrail; exceeds -> force boost + spread */
    u64 slice_min_ns;    /* Minimum dynamic timeslice in ns (e.g. 1.5 ms) */
    u64 slice_max_ns;    /* Maximum dynamic timeslice in ns (e.g. 10 ms) */
    u32 power_pressure;  /* Live AC/Battery + thermal pressure [0..1024] */
    u32 generation;      /* Online CMA-ES generation counter */
    u32 nr_cpus;         /* Online CPU count */
    u32 pad;
};

/*
 * Per-CPU telemetry accumulated lock-free inside the kernel.
 */
struct wattdog_cpu_stats {
    u64 dispatches;
    u64 packed;
    u64 spread;
    u64 nn_inferences;
    u64 perf_sum;
    u64 perf_samples;
    u64 slice_sum_ns;
    u64 slice_samples;
    u64 lat_guard_trips;
    u64 preempt_kicks;
    u64 busy_ns;
    u64 wakeups;
    u64 lat_hist[WATTDOG_LAT_BUCKETS];
    u32 last_perf;
    s32 last_pack_bias;
    u32 last_util;
    u32 last_lat_us;
    u32 last_slice_us;
    u32 is_busy;
    s32 last_feat[WATTDOG_NN_IN];
    s32 last_out[WATTDOG_NN_OUT];
    s32 pad_align;
};

/*
 * Per-PID wakeup & energy-behavior tracking inside the kernel.
 */
struct wattdog_pid_stats {
    u32 pid;
    u32 pad;
    char comm[WATTDOG_COMM_LEN];
    u64 wakeups;
    u64 runtime_ns;
    u64 max_lat_ns;
    u64 packed_cnt;
    u64 spread_cnt;
};

#endif /* __WATTDOG_INTF_H */
