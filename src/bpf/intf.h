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
#define WATTDOG_NN_IN       12
#define WATTDOG_NN_HIDDEN   20
#define WATTDOG_NN_OUT      4
#define WATTDOG_NN_SCALE    1024
#define WATTDOG_NN_SHIFT    10
#define WATTDOG_LAT_BUCKETS 16
#define WATTDOG_COMM_LEN    16
#define WATTDOG_PID_MAX     512

/* Per-PID explicit policy flags for pid_policy_map */
#define WATTDOG_PID_POLICY_NORMAL     0
#define WATTDOG_PID_POLICY_QUARANTINE 1
#define WATTDOG_PID_POLICY_EXEMPT     2

/*
 * Quantized Q10 fixed-point MLP: 12 -> 20 (branchless ReLU) -> 4
 * Total parameters: 12*20 + 20 + 20*4 + 4 = 344 s32 weights.
 * Value 1024 represents 1.0.
 *
 * Inputs (Q10 [0..1024]):
 *   0: cpu_util        (idle-decayed + in-flight CPU utilization EWMA)
 *   1: runq_pressure   (combined PACK_DSQ + SPREAD_DSQ queue pressure)
 *   2: wake_rate       (per-CPU wakeup frequency EWMA)
 *   3: task_duty       (task burst duty ratio: short burst -> 0, compute -> 1024)
 *   4: recent_lat      (recent wakeup-to-run latency EWMA, 0..4ms -> 0..1024)
 *   5: active_cpu      (fraction of system CPUs currently active)
 *   6: smt_sib         (1024 if SMT sibling is busy, else 0)
 *   7: sync_wake       (synchronous or short-interactive wakeup hint)
 *   8: pwr_press       (live AC/Battery + thermal pressure from userspace)
 *   9: task_prio       (normalized task priority weight: nice +19 -> 0, 0 -> 512, -20 -> 1024)
 *  10: waker_affinity  (1024 if waker is on same LLC/core -> IPC cache locality!)
 *  11: burst_stability (1024 if task runs sustained multi-ms compute bursts, 0 if micro-burst)
 *
 * Outputs (Q10):
 *   0: perf_delta      (centered at +512 -> mapped into [perf_min .. perf_max] for scx_bpf_cpuperf_set)
 *   1: pack_bias       (>0 routes to PACK_DSQ / awake cluster; <=0 routes to SPREAD_DSQ / idle core)
 *   2: slice_delta     (centered at +512 -> mapped into [slice_min_ns .. slice_max_ns])
 *   3: cluster_width   (centered at +512 -> dynamic active CPU cluster ceiling [2 .. nr_cpus]!)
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
    u32 perf_min;           /* Minimum SCX cpuperf target [64..1024] */
    u32 perf_max;           /* Maximum SCX cpuperf target [64..1024] */
    u64 lat_guard_ns;       /* Hard latency guardrail; exceeds -> force boost + spread */
    u64 slice_min_ns;       /* Minimum dynamic timeslice in ns */
    u64 slice_max_ns;       /* Maximum dynamic timeslice in ns */
    u32 power_pressure;     /* Live AC/Battery + thermal pressure [0..1024] */
    u32 active_cpu_cap;     /* Optional hard cap override (0 = NN controls cluster_width dynamically!) */
    u32 quarantine_enabled; /* Auto-quarantine chatty low-duty background pollers onto Core 0 */
    u32 generation;         /* Online CMA-ES generation counter */
    u32 nr_cpus;            /* Online CPU count */
    u32 pad;
};

/*
 * Per-CPU telemetry accumulated lock-free inside the kernel.
 */
struct wattdog_cpu_stats {
    u64 dispatches;
    u64 packed;
    u64 spread;
    u64 parked_saves;    /* Wakeups kept inside neural cluster without waking deep-C3 cores */
    u64 quarantined;     /* Chatty background pollers confined to Core 0 */
    u64 ipc_colocated;   /* Synchronous IPC wakeups colocated onto warm waker core/SMT */
    u64 nn_inferences;
    u64 perf_sum;
    u64 perf_samples;
    u64 slice_sum_ns;
    u64 slice_samples;
    u64 cluster_sum;
    u64 cluster_samples;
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
    u32 last_cluster_cap;
    u32 is_busy;
    u32 pad_u32;
    s32 last_feat[WATTDOG_NN_IN];
    s32 last_out[WATTDOG_NN_OUT];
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
    u64 quarantined_cnt;
};

#endif /* __WATTDOG_INTF_H */
