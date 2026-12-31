//! Fixed-point Q10 Recurrent Gated-ReLU (SwiGLU-Q10) Residual Neural Network:
//!   `20 -> 12 Bilinear Gated Pairs (24 Value/Gate units) -> 5 + W_skip(20->5)` (669 parameters)
//! matching `src/bpf/wattdog.bpf.c`, 3-regime workload-normalized power modeling,
//! and Paired-Antithetic Two-Stage EDP-Aware Separable CMA-ES.

use anyhow::{Context, Result};
use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

pub const NN_IN: usize = 20;
pub const NN_PAIRS: usize = 12;
pub const NN_HIDDEN: usize = 24; // 12 Value units [0..12] + 12 Gate units [12..24]
pub const NN_OUT: usize = 5;
pub const NN_SCALE: f32 = 1024.0;
pub const NN_SHIFT: i32 = 10;
pub const NN_PARAM_COUNT: usize =
    NN_HIDDEN * NN_IN + NN_HIDDEN + NN_OUT * NN_PAIRS + NN_OUT + NN_OUT * NN_IN; // 669
const OUTPUT_HEAD_OFFSET: usize = NN_HIDDEN * NN_IN + NN_HIDDEN; // 504

pub const PROFILE_VERSION: u32 = 7;

pub const FEATURE_NAMES: [&str; NN_IN] = [
    "cpu_util",
    "runq_depth",
    "wake_rate",
    "task_duty",
    "recent_lat",
    "active_cpu",
    "smt_sib",
    "sync_wake",
    "pwr_press",
    "task_prio",
    "waker_aff",
    "burst_stab",
    "tgid_par",
    "cache_hot",
    "periodic",
    "core_cap",
    "util_vel",
    "runq_vel",
    "cpu_bound",
    "task_recur",
];

pub const HIDDEN_NAMES: [&str; NN_PAIRS] = [
    "ComputeBst",
    "SurgeReact",
    "UrgentUI",
    "SmtCoal",
    "BgQuar",
    "DeepC3",
    "EcoGate",
    "IpcLocal",
    "ParAllCore",
    "PeriodicUI",
    "HighPrio",
    "RecurMem",
];

#[allow(dead_code)]
pub const OUTPUT_NAMES: [&str; NN_OUT] = [
    "perf_delta",
    "pack_bias",
    "slice_delta",
    "cluster_width",
    "urgency",
];

/// Workload regime for multi-slot NN weight specialization (prevents catastrophic forgetting
/// when switching between idle/browsing, interactive/mixed, and heavy parallel compute).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkloadRegime {
    IdleLight,
    InteractiveMixed,
    ComputeHeavy,
}

impl WorkloadRegime {
    pub fn classify(c0_active_pct: f64) -> Self {
        if c0_active_pct < 12.0 {
            Self::IdleLight
        } else if c0_active_pct < 48.0 {
            Self::InteractiveMixed
        } else {
            Self::ComputeHeavy
        }
    }

    pub fn index(self) -> usize {
        match self {
            Self::IdleLight => 0,
            Self::InteractiveMixed => 1,
            Self::ComputeHeavy => 2,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::IdleLight => "IDLE/LIGHT",
            Self::InteractiveMixed => "MIXED/UI",
            Self::ComputeHeavy => "COMPUTE",
        }
    }
}

/// High-level scheduling/energy profile controlling bounds, core-parking, and DVFS policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum PowerProfile {
    /// Adapts automatically: Endurance/Eco on battery, Balanced on AC.
    Auto,
    /// Maximum battery hours: tight neural cluster, silicon V/f sweet-spot, EPP=power, low-power EC, ABM=3.
    Endurance,
    /// Aggressive deep-C3 packing & lower DVFS floor with on-demand burst unlock.
    Eco,
    /// Best energy-delay product (EDP): saves idle/mid-load watts with crisp responsiveness.
    Balanced,
    /// Tight latency guardrail and high DVFS floor for sustained peak performance / gaming.
    Performance,
}

impl PowerProfile {
    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "AUTO",
            Self::Endurance => "ENDUR",
            Self::Eco => "ECO",
            Self::Balanced => "BALANCED",
            Self::Performance => "PERF",
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::Auto => Self::Endurance,
            Self::Endurance => Self::Eco,
            Self::Eco => Self::Balanced,
            Self::Balanced => Self::Performance,
            Self::Performance => Self::Auto,
        }
    }

    /// Returns `(perf_min, perf_max, lat_guard_us, slice_min_us, slice_max_us)`.
    pub fn bounds(self, user_lat_budget_us: u64) -> (u32, u32, u64, u64, u64) {
        match self {
            Self::Endurance => (
                64,
                704,
                (user_lat_budget_us as f64 * 1.5) as u64,
                2000,
                24_000,
            ),
            Self::Eco => (
                96,
                864,
                (user_lat_budget_us as f64 * 1.3) as u64,
                1800,
                22_000,
            ),
            Self::Auto | Self::Balanced => (112, 1024, user_lat_budget_us, 1200, 22_000),
            Self::Performance => (384, 1024, (user_lat_budget_us / 2).max(500), 1000, 8000),
        }
    }

    /// Optional soft core-parking cap (0 = NN's 4th output `cluster_width` controls dynamically;
    /// >0 = tighter ceiling that the NN can still burst past when `cluster_width >= 75%`).
    pub fn active_cpu_cap(self, nr_cpus: usize, on_battery: bool) -> u32 {
        if nr_cpus <= 4 {
            return 0;
        }
        match self {
            Self::Endurance => (nr_cpus / 4).max(4) as u32,
            Self::Eco => (nr_cpus / 2).max(4) as u32,
            Self::Auto => {
                if on_battery {
                    (nr_cpus / 4).max(4) as u32
                } else {
                    0
                }
            }
            Self::Balanced | Self::Performance => 0,
        }
    }

    /// Compute live Q10 [0..1024] power_pressure hint for kernel feature f[8].
    pub fn power_pressure(self, on_battery: bool, cpu_temp_c: Option<f64>) -> u32 {
        let thermal = cpu_temp_c
            .map(|t| (((t - 58.0) / 30.0).clamp(0.0, 1.0) * 512.0) as u32)
            .unwrap_or(0);
        let base = match self {
            Self::Auto => {
                if on_battery {
                    832
                } else {
                    256
                }
            }
            Self::Endurance => 1024,
            Self::Eco => 832,
            Self::Balanced => 384,
            Self::Performance => 0,
        };
        (base + thermal).min(1024)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NnWeights {
    pub w1: [[f32; NN_IN]; NN_HIDDEN],
    pub b1: [f32; NN_HIDDEN],
    pub w2: [[f32; NN_PAIRS]; NN_OUT],
    pub b2: [f32; NN_OUT],
    pub w_skip: [[f32; NN_IN]; NN_OUT],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SavedProfile {
    #[serde(default = "default_version")]
    pub version: u32,
    #[serde(default = "default_arch")]
    pub arch: String,
    pub generation: u32,
    pub best_loss: f64,
    pub weights: NnWeights,
    /// Per-regime specialized weights: `[IdleLight, InteractiveMixed, ComputeHeavy]`.
    #[serde(default)]
    pub regime_weights: Option<[NnWeights; 3]>,
    /// Auto-calibrated silicon minimum-Joule V²·f frequency knee fraction of `hw_max_khz` (e.g. 0.70).
    #[serde(default)]
    pub calibrated_knee_pct: Option<f64>,
}

fn default_version() -> u32 {
    PROFILE_VERSION
}

fn default_arch() -> String {
    format!("{NN_IN}->{NN_PAIRS}x2(SwiGLU)->{NN_OUT}+skip")
}

#[derive(Debug, Clone, Copy)]
pub struct NnInferenceDetail {
    pub hidden: [i32; NN_PAIRS],
    pub gates: [i32; NN_PAIRS],
    pub out: [i32; NN_OUT],
}

impl Default for NnWeights {
    fn default() -> Self {
        Self::energy_aware_prior()
    }
}

impl NnWeights {
    /// Physically grounded 12-pair SwiGLU-Q10 Bilinear Gated Residual prior (`20 -> 12x2 -> 5 + W_skip`).
    /// Each hidden unit `j ∈ 0..12` computes `h[j] = ReLU(v[j]) * clamp01(g[j])`, enabling true
    /// second-order multiplicative interactions (e.g. `EcoGate` multiplicatively shuts off to exact 0
    /// on parallel compute/contention; `SurgeReact` escalates quadratically on queue+latency surge!),
    /// plus learned 5th output `out[4]: urgency` driving Neural Virtual Deadlines (`vdeadline`)!
    pub fn energy_aware_prior() -> Self {
        let mut w1 = [[0.0f32; NN_IN]; NN_HIDDEN];
        let mut b1 = [0.0f32; NN_HIDDEN];
        let mut w2 = [[0.0f32; NN_PAIRS]; NN_OUT];
        let mut b2 = [0.0f32; NN_OUT];
        let mut w_skip = [[0.0f32; NN_IN]; NN_OUT];

        // Helper: gate index for pair j is `g = j + NN_PAIRS`
        // 0: ComputeBst — Sustained ALU compute / high util / util ramp-up, GATED OFF for nice>0 batch!
        w1[0][0] = 0.85; // cpu_util
        w1[0][3] = 0.90; // task_duty
        w1[0][18] = 0.70; // cpu_bound (slice exhaustion!)
        w1[0][16] = 0.40; // util_vel
        b1[0] = -0.65;
        w1[12][12] = 0.35; // gate: boosts to 1.0 on parallel tgid_par
        w1[12][9] = 1.40; // gate: requires normal+ priority (task_prio>=0.5 -> open; nice+19 -> 0!)
        b1[12] = 0.15; // 0.15 + 1.40*0.5 = 0.85 at normal prio; 0.15 + 0.04 = 0.19 at nice+19!
        w2[0][0] = 0.70;
        w2[1][0] = -0.85;
        w2[2][0] = 0.85;
        w2[3][0] = 1.05;
        w2[4][0] = -0.10;

        // 1: SurgeReact — Runqueue depth + runqueue surge velocity × (0.7 + recent_lat)
        w1[1][1] = 1.35; // runq_depth
        w1[1][17] = 0.75; // runq_vel (centered at 0.5)
        b1[1] = -0.45;
        w1[13][4] = 0.60; // gate: 0.70 baseline -> 1.0 when latency is also rising!
        b1[13] = 0.70;
        w2[0][1] = 0.95;
        w2[1][1] = -1.10;
        w2[2][1] = -0.65;
        w2[3][1] = 1.15;
        w2[4][1] = 0.85;

        // 2: UrgentUI — Latency-sensitive sync / high-prio UI, GATED OFF for ALU hogs & local IPC!
        w1[2][4] = 1.25; // recent_lat
        w1[2][7] = 0.65; // sync_wake
        w1[2][9] = 0.45; // task_prio
        b1[2] = -0.40;
        w1[14][18] = -0.85; // gate OFF when pure ALU cpu_bound!
        w1[14][10] = -0.45; // attenuate when same-core IPC (let IpcLocal pack it!)
        b1[14] = 1.05;
        w2[0][2] = 0.85;
        w2[1][2] = -0.95;
        w2[2][2] = -0.85;
        w2[3][2] = 0.60;
        w2[4][2] = 1.25; // high neural urgency -> advance vdeadline!

        // 3: SmtCoal — Warm SMT sibling + hot cache + periodic packing, GATED OFF under queue/lat/compute!
        w1[3][6] = 0.90; // smt_sib
        w1[3][13] = 0.45; // cache_hot
        w1[3][14] = 0.35; // periodic
        b1[3] = -0.15;
        w1[15][1] = -1.10; // gate OFF on runq_depth
        w1[15][4] = -0.85; // gate OFF on recent_lat
        w1[15][18] = -0.85; // gate OFF on ALU cpu_bound
        w1[15][12] = -0.85; // gate OFF on parallel launch
        b1[15] = 1.00;
        w2[0][3] = -0.25;
        w2[1][3] = 1.05;
        w2[2][3] = -0.05;
        w2[3][3] = -0.75;
        w2[4][3] = 0.10;

        // 4: BgQuar — Chatty low-duty / nice+19 background batch, stays OPEN for nice+19 batch jobs!
        w1[4][2] = 0.70; // wake_rate
        w1[4][3] = -0.45; // low task_duty
        w1[4][9] = -1.45; // strong nice > 0 detector (nice+19 -> +0.85!)
        b1[4] = 0.80;
        w1[16][7] = -0.95; // gate OFF on sync_wake
        w1[16][4] = -0.80; // gate OFF on recent_lat
        w1[16][12] = -0.80; // gate OFF on parallel foreground launch
        b1[16] = 1.00;
        w2[0][4] = -0.65;
        w2[1][4] = 1.25;
        w2[2][4] = 0.40;
        w2[3][4] = -1.10;
        w2[4][4] = -1.15; // strongly negative urgency -> defer vdeadline behind foreground!

        // 5: DeepC3 — Quiet system (most cores asleep, micro-burst) -> collapse cluster to 2 CPUs,
        //             GATED OFF instantly by runq_depth OR velocity surge!
        w1[5][5] = -0.85; // low active_cpu
        w1[5][11] = -0.65; // low burst_stab
        w1[5][18] = -0.55; // not cpu_bound
        b1[5] = 0.90;
        w1[17][1] = -1.20; // gate OFF on runq_depth
        w1[17][16] = -0.65; // gate OFF on util_vel surge (>0.5)
        w1[17][17] = -0.75; // gate OFF on runq_vel surge (>0.5)
        w1[17][12] = -1.00; // gate OFF on parallel launch
        b1[17] = 1.65; // 0.95 + 0.5*(0.65+0.75) => 0.95 at steady vel=0.5, 0.25 on full surge!
        w2[0][5] = -0.45;
        w2[1][5] = 0.90;
        w2[2][5] = 0.05;
        w2[3][5] = -1.10;
        w2[4][5] = -0.25;

        // 6: EcoGate — Battery/thermal pressure + E-core capacity, MULTIPLICATIVELY GATED TO ZERO
        //              the instant sustained compute, parallel launch, or latency contention appears!
        w1[6][8] = 0.95; // pwr_press
        w1[6][15] = -0.75; // low core_cap (E-core / LITTLE)
        b1[6] = 0.65; // 0.65 - 0.75*1.0 = -0.10 on P-core; +0.28 on E-core!
        w1[18][11] = -1.15; // gate OFF on sustained burst_stab
        w1[18][1] = -0.90; // gate OFF on runq_depth
        w1[18][4] = -0.95; // gate OFF on recent_lat
        w1[18][12] = -1.05; // gate OFF on parallel tgid_par
        w1[18][18] = -0.80; // gate OFF on ALU cpu_bound
        b1[18] = 1.00;
        w2[0][6] = -0.45;
        w2[1][6] = 0.85;
        w2[2][6] = 0.25;
        w2[3][6] = -0.85;
        w2[4][6] = -0.25;

        // 7: IpcLocal — Same-core/LLC sync IPC with hot cache -> pack onto warm waker core + HIGH URGENCY!
        w1[7][10] = 1.15; // waker_aff
        w1[7][7] = 0.55; // sync_wake
        w1[7][13] = 0.35; // cache_hot
        b1[7] = -0.35;
        w1[19][1] = -0.95; // gate OFF when queue backs up
        w1[19][18] = -0.85; // gate OFF for CPU hogs
        b1[19] = 1.00;
        w2[0][7] = -0.10;
        w2[1][7] = 1.10;
        w2[2][7] = -0.55;
        w2[3][7] = -0.90;
        w2[4][7] = 0.95; // crisp IPC virtual deadline!

        // 8: ParAllCore — Multi-thread parallel launch (tgid_par) + sustained normal-prio compute -> FULL CLUSTER!
        w1[8][12] = 1.35; // tgid_par (microsecond 1!)
        w1[8][11] = 1.05; // burst_stab
        w1[8][5] = 0.55; // active_cpu
        w1[8][18] = 0.55; // cpu_bound
        b1[8] = -0.35;
        w1[20][16] = 0.30; // gate: boosts on util_vel ramp-up
        w1[20][9] = 1.40; // gate: requires normal+ priority (nice+19 batch stays packed!)
        b1[20] = 0.00; // 0.0 + 1.40*0.5 + 0.30*0.5 = 0.85 at normal prio; ~0.19 at nice+19!
        w2[0][8] = 0.65;
        w2[1][8] = -1.25;
        w2[2][8] = 1.05;
        w2[3][8] = 1.45;
        w2[4][8] = -0.10;

        // 9: PeriodicUI — Clockwork periodic timer (60/144/240Hz UI/audio) -> coalesce on warm golden core!
        w1[9][14] = 1.05; // periodic
        w1[9][13] = 0.35; // cache_hot
        b1[9] = -0.25;
        w1[21][11] = -0.95; // gate OFF for sustained compute
        w1[21][1] = -0.85; // gate OFF under queue buildup
        w1[21][12] = -0.90; // gate OFF for parallel jobs
        w1[21][18] = -0.85; // gate OFF for ALU hogs
        b1[21] = 1.00;
        w2[0][9] = -0.20;
        w2[1][9] = 0.85;
        w2[2][9] = -0.20;
        w2[3][9] = -0.75;
        w2[4][9] = 0.15; // gentle urgency (high urgency comes from sync/lat/outcome-recurrence!)

        // 10: HighPrio — Nice < 0 / audio / compositor sprint -> boost, spread, max urgency!
        w1[10][9] = 1.30; // task_prio (>0.5)
        w1[10][7] = 0.40; // sync_wake
        b1[10] = -0.70;
        w1[22][4] = 0.45; // gate: 0.80 baseline -> 1.0 under any latency
        b1[22] = 0.80;
        w2[0][10] = 0.75;
        w2[1][10] = -0.85;
        w2[2][10] = -0.60;
        w2[3][10] = 0.65;
        w2[4][10] = 1.15;

        // 11: RecurMem — Per-task outcome-feedback recurrence!
        //     Fires when this specific task suffered >200us delay on its previous dispatch
        //     (task_recur > 0.65) or sustained compute -> self-heals per-task p99!
        w1[11][19] = 1.25; // task_recur (outcome-feedback memory!)
        w1[11][11] = 0.35; // burst_stab
        w1[11][18] = 0.35; // cpu_bound
        b1[11] = -0.70; // silent when task_recur <= 0.56 and calm
        w1[23][9] = 1.20; // gate: normal+ priority only
        b1[23] = 0.40;
        w2[0][11] = 0.50;
        w2[1][11] = -0.55;
        w2[2][11] = 0.20;
        w2[3][11] = 0.60;
        w2[4][11] = 0.75; // self-healing per-task urgency boost when delayed!

        // Direct linear residual skip highway (W_skip: 20 -> 5) for crisp physical baseline laws
        // out[0]: perf_delta
        w_skip[0][0] = 0.20; // +cpu_util
        w_skip[0][1] = 0.30; // +runq_depth
        w_skip[0][4] = 0.25; // +recent_lat
        w_skip[0][8] = -0.18; // -pwr_press
        w_skip[0][12] = 0.25; // +tgid_par
        w_skip[0][16] = 0.28; // +util_vel
        w_skip[0][17] = 0.30; // +runq_vel
        w_skip[0][18] = 0.18; // +cpu_bound
        // out[1]: pack_bias
        w_skip[1][1] = -0.35; // -runq_depth
        w_skip[1][4] = -0.25; // -recent_lat
        w_skip[1][11] = -0.30; // -burst_stab
        w_skip[1][12] = -0.45; // -tgid_par
        w_skip[1][14] = 0.22; // +periodic
        w_skip[1][16] = -0.24; // -util_vel
        w_skip[1][17] = -0.34; // -runq_vel
        w_skip[1][18] = -0.28; // -cpu_bound (ALU compute spreads!)
        // out[2]: slice_delta
        w_skip[2][1] = -0.20; // -runq_depth
        w_skip[2][7] = -0.22; // -sync_wake
        w_skip[2][11] = 0.35; // +burst_stab
        w_skip[2][17] = -0.18; // -runq_vel
        w_skip[2][18] = 0.25; // +cpu_bound (longer compute slices!)
        // out[3]: cluster_width
        w_skip[3][1] = 0.35; // +runq_depth
        w_skip[3][5] = 0.25; // +active_cpu
        w_skip[3][8] = -0.18; // -pwr_press
        w_skip[3][11] = 0.35; // +burst_stab
        w_skip[3][12] = 0.50; // +tgid_par
        w_skip[3][16] = 0.30; // +util_vel
        w_skip[3][17] = 0.36; // +runq_vel
        w_skip[3][18] = 0.28; // +cpu_bound
        // out[4]: urgency (Neural Virtual Deadline!)
        w_skip[4][4] = 0.45; // +recent_lat
        w_skip[4][7] = 0.55; // +sync_wake
        w_skip[4][9] = 0.35; // +task_prio
        w_skip[4][14] = 0.14; // +periodic (gentle periodic UI nudge)
        w_skip[4][17] = 0.24; // +runq_vel
        w_skip[4][18] = -0.35; // -cpu_bound (batch ALU yields vdeadline to UI!)
        w_skip[4][19] = 0.30; // +task_recur (outcome-feedback self-healing urgency!)

        // Baseline bias compensated for steady-state centered features (vel=0.5, task_prio=0.5, recur=0.5)
        b2[0] = -0.47; // -0.18 - 0.5*(0.28 + 0.30)
        b2[1] = 0.44; //  0.15 + 0.5*(0.24 + 0.34)
        b2[2] = 0.04; // -0.05 + 0.5*(0.18)
        b2[3] = -0.58; // -0.25 - 0.5*(0.30 + 0.36)
        b2[4] = -0.45; // neutral/background bias until sync/UI/prio/lat/outcome-delay fires!

        Self {
            w1,
            b1,
            w2,
            b2,
            w_skip,
        }
    }

    pub fn to_vec(&self) -> Vec<f32> {
        let mut v = Vec::with_capacity(NN_PARAM_COUNT);
        for row in &self.w1 {
            v.extend_from_slice(row);
        }
        v.extend_from_slice(&self.b1);
        for row in &self.w2 {
            v.extend_from_slice(row);
        }
        v.extend_from_slice(&self.b2);
        for row in &self.w_skip {
            v.extend_from_slice(row);
        }
        v
    }

    pub fn from_vec(v: &[f32]) -> Self {
        assert_eq!(v.len(), NN_PARAM_COUNT);
        let mut idx = 0;
        let mut w1 = [[0.0f32; NN_IN]; NN_HIDDEN];
        for row in &mut w1 {
            for val in row.iter_mut() {
                *val = v[idx].clamp(-3.5, 3.5);
                idx += 1;
            }
        }
        let mut b1 = [0.0f32; NN_HIDDEN];
        for val in &mut b1 {
            *val = v[idx].clamp(-3.5, 3.5);
            idx += 1;
        }
        let mut w2 = [[0.0f32; NN_PAIRS]; NN_OUT];
        for row in &mut w2 {
            for val in row.iter_mut() {
                *val = v[idx].clamp(-3.5, 3.5);
                idx += 1;
            }
        }
        let mut b2 = [0.0f32; NN_OUT];
        for val in &mut b2 {
            *val = v[idx].clamp(-3.5, 3.5);
            idx += 1;
        }
        let mut w_skip = [[0.0f32; NN_IN]; NN_OUT];
        for row in &mut w_skip {
            for val in row.iter_mut() {
                *val = v[idx].clamp(-3.5, 3.5);
                idx += 1;
            }
        }
        Self {
            w1,
            b1,
            w2,
            b2,
            w_skip,
        }
    }

    /// Quantize float weights to Q10 fixed-point i32 layout matching `struct wattdog_nn_weights`.
    pub fn to_fixed_raw(&self) -> crate::bpf_intf::wattdog_nn_weights {
        let q = |x: f32| -> i32 { (x.clamp(-3.5, 3.5) * NN_SCALE).round() as i32 };
        let mut out = crate::bpf_intf::wattdog_nn_weights {
            w1: [[0; NN_IN]; NN_HIDDEN],
            b1: [0; NN_HIDDEN],
            w2: [[0; NN_PAIRS]; NN_OUT],
            b2: [0; NN_OUT],
            w_skip: [[0; NN_IN]; NN_OUT],
        };
        for j in 0..NN_HIDDEN {
            for i in 0..NN_IN {
                out.w1[j][i] = q(self.w1[j][i]);
            }
            out.b1[j] = q(self.b1[j]);
        }
        for k in 0..NN_OUT {
            for j in 0..NN_PAIRS {
                out.w2[k][j] = q(self.w2[k][j]);
            }
            out.b2[k] = q(self.b2[k]);
            for i in 0..NN_IN {
                out.w_skip[k][i] = q(self.w_skip[k][i]);
            }
        }
        out
    }

    /// Bit-exact Rust mirror of `wattdog_nn_infer()` (Recurrent SwiGLU-Q10 bilinear gated network).
    pub fn infer_detailed(&self, feat: [i32; NN_IN]) -> NnInferenceDetail {
        let raw = self.to_fixed_raw();
        let mut hidden = [0i32; NN_PAIRS];
        let mut gates = [0i32; NN_PAIRS];
        for j in 0..NN_PAIRS {
            let mut v_acc: i64 = (raw.b1[j] as i64) << NN_SHIFT;
            let mut g_acc: i64 = (raw.b1[j + NN_PAIRS] as i64) << NN_SHIFT;
            for i in 0..NN_IN {
                v_acc += (raw.w1[j][i] as i64) * (feat[i] as i64);
                g_acc += (raw.w1[j + NN_PAIRS][i] as i64) * (feat[i] as i64);
            }
            let vx = (v_acc >> NN_SHIFT) as i32;
            let v = vx & !(vx >> 31);
            let gx = (g_acc >> NN_SHIFT) as i32;
            let g = gx.clamp(0, 1024);
            gates[j] = g;
            hidden[j] = (((v as i64) * (g as i64)) >> NN_SHIFT) as i32;
        }

        let mut out = [0i32; NN_OUT];
        for k in 0..NN_OUT {
            let mut acc: i64 = (raw.b2[k] as i64) << NN_SHIFT;
            for i in 0..NN_IN {
                acc += (raw.w_skip[k][i] as i64) * (feat[i] as i64);
            }
            for j in 0..NN_PAIRS {
                acc += (raw.w2[k][j] as i64) * (hidden[j] as i64);
            }
            out[k] = ((acc >> NN_SHIFT) as i32).clamp(-2048, 2048);
        }
        NnInferenceDetail { hidden, gates, out }
    }

    #[allow(dead_code)]
    pub fn infer_fixed(&self, feat: [i32; NN_IN]) -> [i32; NN_OUT] {
        self.infer_detailed(feat).out
    }

    #[allow(dead_code)]
    pub fn save_profile(&self, path: &Path, generation: u32, best_loss: f64) -> Result<()> {
        self.save_profile_with_regimes(path, generation, best_loss, None)
    }

    pub fn save_profile_with_regimes(
        &self,
        path: &Path,
        generation: u32,
        best_loss: f64,
        regime_weights: Option<[NnWeights; 3]>,
    ) -> Result<()> {
        self.save_profile_full(path, generation, best_loss, regime_weights, None)
    }

    pub fn save_profile_full(
        &self,
        path: &Path,
        generation: u32,
        best_loss: f64,
        regime_weights: Option<[NnWeights; 3]>,
        calibrated_knee_pct: Option<f64>,
    ) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let prof = SavedProfile {
            version: PROFILE_VERSION,
            arch: default_arch(),
            generation,
            best_loss,
            weights: self.clone(),
            regime_weights,
            calibrated_knee_pct,
        };
        let json = serde_json::to_string_pretty(&prof)?;
        fs::write(path, json).with_context(|| format!("writing weights to {}", path.display()))
    }

    pub fn load_profile(path: &Path) -> Result<SavedProfile> {
        let text =
            fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let prof: SavedProfile = serde_json::from_str(&text).with_context(|| {
            format!(
                "parsing NN profile (expected {}->{}->{})",
                NN_IN, NN_HIDDEN, NN_OUT
            )
        })?;
        Ok(prof)
    }
}

/// Pure-Rust deterministic Xoshiro256** + Box-Muller Gaussian PRNG (zero extra deps).
#[derive(Debug, Clone)]
struct Rng {
    s: [u64; 4],
}

impl Rng {
    fn new(seed: u64) -> Self {
        let mut x = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut s = [0u64; 4];
        for slot in &mut s {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            *slot = z ^ (z >> 31);
        }
        Self { s }
    }

    fn next_u64(&mut self) -> u64 {
        let result = (self.s[1].wrapping_mul(5)).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    fn standard_normal(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

/// Online exponentially-weighted linear power model `P_hat(u) = intercept + slope * u`
/// mapping CPU active utilization fraction `u ∈ [0..1]` to expected Watts.
#[derive(Debug, Clone)]
pub struct WorkloadPowerModel {
    decay: f64,
    w_sum: f64,
    su: f64,
    sp: f64,
    suu: f64,
    sup: f64,
    pub samples: u64,
    pub intercept_w: f64,
    pub slope_w: f64,
    pub mean_u: f64,
    pub mean_w: f64,
}

impl WorkloadPowerModel {
    pub fn new() -> Self {
        Self {
            decay: 0.94,
            w_sum: 0.0,
            su: 0.0,
            sp: 0.0,
            suu: 0.0,
            sup: 0.0,
            samples: 0,
            intercept_w: 0.0,
            slope_w: 0.0,
            mean_u: 0.0,
            mean_w: 0.0,
        }
    }

    pub fn predict(&self, u: f64) -> Option<f64> {
        if self.samples < 4 {
            return None;
        }
        Some((self.intercept_w + self.slope_w * u.clamp(0.0, 1.0)).max(0.1))
    }

    pub fn update(&mut self, u_raw: f64, watts: f64) {
        if !watts.is_finite() || watts <= 0.0 || !u_raw.is_finite() {
            return;
        }
        let u = u_raw.clamp(0.0, 1.0);
        let d = self.decay;
        self.w_sum = self.w_sum * d + 1.0;
        self.su = self.su * d + u;
        self.sp = self.sp * d + watts;
        self.suu = self.suu * d + u * u;
        self.sup = self.sup * d + u * watts;
        self.samples += 1;

        self.mean_u = self.su / self.w_sum;
        self.mean_w = self.sp / self.w_sum;
        let var_u = (self.suu / self.w_sum) - self.mean_u * self.mean_u;
        let cov_up = (self.sup / self.w_sum) - self.mean_u * self.mean_w;

        if var_u > 1e-4 {
            self.slope_w = (cov_up / var_u).clamp(0.0, 200.0);
        } else {
            self.slope_w = 0.0;
        }
        self.intercept_w = (self.mean_w - self.slope_w * self.mean_u).max(0.1);
    }
}

/// Evaluation sample collected over one measurement window in the live kernel.
#[derive(Debug, Clone, Copy)]
pub struct EvalMetrics {
    pub avg_watts: f64,
    pub p99_lat_us: f64,
    pub guard_trips: u64,
    pub c3_pct: f64,
    pub active_util_frac: f64,
    /// Optional explicit Energy-Delay Product (`Joules * wall_secs`) for fixed-work compute
    /// training so CMA-ES never cheats by throttling compute wall time!
    pub edp_score: Option<f64>,
}

/// Two-Stage Fast-Converging EDP-Aware Antithetic Separable CMA-ES over 669 parameters.
/// - Stage 1 (gens 0–2): prioritizes the 165 output-head + residual skip weights (`1.65x` std
///   vs `0.15x` input layer) for rapid 2–3 generation silicon adaptation.
/// - Stage 2 (gens 3+): smoothly unlocks balanced full-network refinement across all 669 params.
#[derive(Debug, Clone)]
pub struct OnlineCmaEs {
    dim: usize,
    lambda: usize,
    mu: usize,
    recomb_weights: Vec<f64>,
    mu_eff: f64,
    mean: Vec<f64>,
    diag_std: Vec<f64>,
    p_sigma: Vec<f64>,
    p_c: Vec<f64>,
    sigma: f64,
    sigma_min: f64,
    sigma_max: f64,
    chi_n: f64,

    pub generation: u32,
    pub candidate_idx: usize,
    pub best_loss: f64,
    pub best_weights: NnWeights,
    pub last_loss: f64,
    pub last_residual_w: f64,
    pub lat_budget_us: f64,
    pub loss_history: Vec<f64>,
    pub power_model: WorkloadPowerModel,

    candidates: Vec<Vec<f64>>,
    candidate_losses: Vec<f64>,
    rng: Rng,
}

impl OnlineCmaEs {
    pub fn new(initial: NnWeights, lat_budget_us: f64, seed: u64) -> Self {
        let dim = NN_PARAM_COUNT;
        let lambda = 7usize;
        let mu = 3usize;

        let raw_w: Vec<f64> = (0..mu)
            .map(|i| ((mu as f64) + 0.5).ln() - ((i + 1) as f64).ln())
            .collect();
        let w_sum: f64 = raw_w.iter().sum();
        let recomb_weights: Vec<f64> = raw_w.iter().map(|w| w / w_sum).collect();
        let mu_eff = 1.0 / recomb_weights.iter().map(|w| w * w).sum::<f64>();

        let d = dim as f64;
        let chi_n = d.sqrt() * (1.0 - 1.0 / (4.0 * d) + 1.0 / (21.0 * d * d));

        // Stage 1 structured covariance: fast adaptation on the 156 output-head + residual skip
        // weights (w2, b2, w_skip) while holding the 380 input-layer feature detectors steady.
        let mut diag_std = vec![0.15; dim];
        for s in diag_std.iter_mut().skip(OUTPUT_HEAD_OFFSET) {
            *s = 1.65;
        }

        let mean: Vec<f64> = initial.to_vec().into_iter().map(|x| x as f64).collect();
        let mut trainer = Self {
            dim,
            lambda,
            mu,
            recomb_weights,
            mu_eff,
            mean,
            diag_std,
            p_sigma: vec![0.0; dim],
            p_c: vec![0.0; dim],
            sigma: 0.09,
            sigma_min: 0.015,
            sigma_max: 0.30,
            chi_n,
            generation: 0,
            candidate_idx: 0,
            best_loss: f64::INFINITY,
            best_weights: initial,
            last_loss: 0.0,
            last_residual_w: 0.0,
            lat_budget_us,
            loss_history: Vec::with_capacity(256),
            power_model: WorkloadPowerModel::new(),
            candidates: Vec::with_capacity(lambda),
            candidate_losses: Vec::with_capacity(lambda),
            rng: Rng::new(seed),
        };
        trainer.sample_generation();
        trainer
    }

    pub fn lambda(&self) -> usize {
        self.lambda
    }

    pub fn compute_loss(&self, m: EvalMetrics) -> (f64, f64) {
        let excess = ((m.p99_lat_us - self.lat_budget_us) / self.lat_budget_us.max(100.0)).max(0.0);
        // Smooth sub-budget tail-latency gradient (+0.0008/us = 0.08W per 100us) teaches CMA-ES
        // to keep p99 razor-low even below the hard budget, without overriding real Watt savings!
        let smooth_lat = 0.0008 * m.p99_lat_us.min(self.lat_budget_us);
        let lat_penalty =
            smooth_lat + 25.0 * excess * excess + if excess > 0.0 { 4.0 * excess } else { 0.0 };
        let guard_penalty = (m.guard_trips as f64) * 2.5;
        let c3_bonus = 0.012 * m.c3_pct.clamp(0.0, 100.0);

        if let Some(edp) = m.edp_score {
            // Fixed-work compute mode: directly minimize Energy-Delay Product (Joules * wall_secs)
            return (edp + lat_penalty + guard_penalty - c3_bonus, 0.0);
        }

        let u = m.active_util_frac.clamp(0.0, 1.0);
        let (eff_watts, residual_w) = if let Some(pred) = self.power_model.predict(u) {
            let resid = m.avg_watts - pred;
            ((self.power_model.mean_w + resid).max(0.0), resid)
        } else {
            (m.avg_watts, 0.0)
        };

        (
            eff_watts + lat_penalty + guard_penalty - c3_bonus,
            residual_w,
        )
    }

    pub fn current_candidate(&self) -> NnWeights {
        let vec_f32: Vec<f32> = self.candidates[self.candidate_idx]
            .iter()
            .map(|&x| x as f32)
            .collect();
        NnWeights::from_vec(&vec_f32)
    }

    pub fn report_and_next(&mut self, metrics: EvalMetrics) -> (NnWeights, bool, bool) {
        let (loss, residual_w) = self.compute_loss(metrics);
        self.power_model
            .update(metrics.active_util_frac, metrics.avg_watts);

        self.last_loss = loss;
        self.last_residual_w = residual_w;
        self.loss_history.push(loss);
        if self.loss_history.len() > 240 {
            self.loss_history.remove(0);
        }

        let guard_limit = if metrics.edp_score.is_some() { 32 } else { 4 };
        let safety_rejected =
            metrics.p99_lat_us > self.lat_budget_us * 1.5 || metrics.guard_trips > guard_limit;

        if !safety_rejected {
            if self.candidate_idx == 0 && self.best_loss.is_finite() {
                self.best_loss = 0.70 * self.best_loss + 0.30 * loss;
            } else if loss < self.best_loss {
                self.best_loss = loss;
                self.best_weights = self.current_candidate();
            }
        }

        self.candidate_losses.push(loss);
        self.candidate_idx += 1;

        let mut gen_done = false;
        if self.candidate_idx >= self.lambda {
            self.update_distribution();
            self.generation += 1;
            // Stage 2 unlock: after 3 rapid output+skip generations, allow full-network refinement
            if self.generation == 3 {
                for s in self.diag_std.iter_mut().take(OUTPUT_HEAD_OFFSET) {
                    *s = s.max(0.55);
                }
            }
            self.candidate_idx = 0;
            self.candidate_losses.clear();
            self.sample_generation();
            gen_done = true;
        }

        if safety_rejected {
            self.sigma = (self.sigma * 0.85).max(self.sigma_min);
        }

        (self.current_candidate(), gen_done, safety_rejected)
    }

    fn sample_generation(&mut self) {
        self.candidates.clear();
        let incumbent: Vec<f64> = self
            .best_weights
            .to_vec()
            .into_iter()
            .map(|x| x as f64)
            .collect();
        self.candidates.push(incumbent);

        let pairs = (self.lambda - 1) / 2;
        for _ in 0..pairs {
            let mut pos = Vec::with_capacity(self.dim);
            let mut neg = Vec::with_capacity(self.dim);
            for i in 0..self.dim {
                let delta = self.sigma * self.diag_std[i] * self.rng.standard_normal();
                pos.push((self.mean[i] + delta).clamp(-3.5, 3.5));
                neg.push((self.mean[i] - delta).clamp(-3.5, 3.5));
            }
            self.candidates.push(pos);
            self.candidates.push(neg);
        }

        while self.candidates.len() < self.lambda {
            let mut x = Vec::with_capacity(self.dim);
            for i in 0..self.dim {
                let delta = self.sigma * self.diag_std[i] * self.rng.standard_normal();
                x.push((self.mean[i] + delta).clamp(-3.5, 3.5));
            }
            self.candidates.push(x);
        }
    }

    fn update_distribution(&mut self) {
        // Paired-Antithetic Noise Cancellation:
        // Candidates are [0=incumbent, (1=+z1, 2=-z1), (3=+z2, 4=-z2), ...].
        // Blending 45% pair-relative differential removes inter-pair background desktop
        // load/thermal drift while preserving exact intra-pair gradients and safety penalties!
        let mut adj_losses = self.candidate_losses.clone();
        let gen_ref = self.candidate_losses[0];
        let pairs = (self.lambda - 1) / 2;
        if gen_ref.is_finite() {
            for k in 0..pairs {
                let p = 1 + 2 * k;
                let n = p + 1;
                let lp = self.candidate_losses[p];
                let ln = self.candidate_losses[n];
                if lp.is_finite() && ln.is_finite() && lp < 100.0 && ln < 100.0 {
                    let pair_mean = 0.5 * (lp + ln);
                    adj_losses[p] = 0.55 * lp + 0.45 * (gen_ref + (lp - pair_mean));
                    adj_losses[n] = 0.55 * ln + 0.45 * (gen_ref + (ln - pair_mean));
                }
            }
        }

        let mut order: Vec<usize> = (0..self.lambda).collect();
        order.sort_by(|&a, &b| {
            adj_losses[a]
                .partial_cmp(&adj_losses[b])
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let old_mean = self.mean.clone();

        for i in 0..self.dim {
            let mut m = 0.0;
            for (rank, &idx) in order.iter().take(self.mu).enumerate() {
                m += self.recomb_weights[rank] * self.candidates[idx][i];
            }
            self.mean[i] = m.clamp(-3.5, 3.5);
        }

        let d = self.dim as f64;
        let c_sigma = (self.mu_eff + 2.0) / (d + self.mu_eff + 5.0);
        let d_sigma =
            1.0 + 2.0 * (((self.mu_eff - 1.0) / (d + 1.0)).sqrt() - 1.0).max(0.0) + c_sigma;
        let c_c = (4.0 + self.mu_eff / d) / (d + 4.0 + 2.0 * self.mu_eff / d);
        let c_1 = 2.0 / ((d + 1.3).powi(2) + self.mu_eff);
        let c_mu = (2.0 * (self.mu_eff - 2.0 + 1.0 / self.mu_eff)
            / ((d + 2.0).powi(2) + self.mu_eff))
            .min(1.0 - c_1);

        let mut p_sigma_norm_sq = 0.0;
        let s_factor = (c_sigma * (2.0 - c_sigma) * self.mu_eff).sqrt();
        let c_factor = (c_c * (2.0 - c_c) * self.mu_eff).sqrt();

        for i in 0..self.dim {
            let step = (self.mean[i] - old_mean[i]) / self.sigma.max(1e-8);
            self.p_sigma[i] =
                (1.0 - c_sigma) * self.p_sigma[i] + s_factor * (step / self.diag_std[i].max(1e-6));
            p_sigma_norm_sq += self.p_sigma[i] * self.p_sigma[i];
            self.p_c[i] = (1.0 - c_c) * self.p_c[i] + c_factor * step;
        }

        for i in 0..self.dim {
            let mut rank_mu = 0.0;
            for (rank, &idx) in order.iter().take(self.mu).enumerate() {
                let y = (self.candidates[idx][i] - old_mean[i]) / self.sigma.max(1e-8);
                rank_mu += self.recomb_weights[rank] * y * y;
            }
            let c_old = self.diag_std[i] * self.diag_std[i];
            let c_new =
                (1.0 - c_1 - c_mu) * c_old + c_1 * self.p_c[i] * self.p_c[i] + c_mu * rank_mu;
            self.diag_std[i] = c_new.clamp(0.05, 4.0).sqrt();
        }

        let p_sigma_norm = p_sigma_norm_sq.sqrt();
        let exponent = (c_sigma / d_sigma) * (p_sigma_norm / self.chi_n - 1.0);
        self.sigma =
            (self.sigma * exponent.clamp(-0.5, 0.5).exp()).clamp(self.sigma_min, self.sigma_max);
    }

    pub fn sigma(&self) -> f64 {
        self.sigma
    }
}

/// Multi-regime CMA-ES bank maintaining 3 independent `OnlineCmaEs` trainers
/// (`IdleLight`, `InteractiveMixed`, `ComputeHeavy`) with 2-sample hysteresis.
#[derive(Debug, Clone)]
pub struct RegimeCmaBank {
    pub trainers: [OnlineCmaEs; 3],
    pub active_regime: WorkloadRegime,
    pending_regime: Option<WorkloadRegime>,
    pending_ticks: u8,
}

impl RegimeCmaBank {
    pub fn new(initial: [NnWeights; 3], lat_budget_us: f64, seed: u64) -> Self {
        let [w0, w1, w2] = initial;
        Self {
            trainers: [
                OnlineCmaEs::new(w0, lat_budget_us, seed),
                OnlineCmaEs::new(w1, lat_budget_us, seed.wrapping_add(0x1001)),
                OnlineCmaEs::new(w2, lat_budget_us, seed.wrapping_add(0x2002)),
            ],
            active_regime: WorkloadRegime::IdleLight,
            pending_regime: None,
            pending_ticks: 0,
        }
    }

    pub fn from_single(initial: NnWeights, lat_budget_us: f64, seed: u64) -> Self {
        Self::new(
            [initial.clone(), initial.clone(), initial],
            lat_budget_us,
            seed,
        )
    }

    pub fn active(&self) -> &OnlineCmaEs {
        &self.trainers[self.active_regime.index()]
    }

    pub fn active_mut(&mut self) -> &mut OnlineCmaEs {
        &mut self.trainers[self.active_regime.index()]
    }

    pub fn observe_regime(&mut self, c0_active_pct: f64) -> Option<NnWeights> {
        let detected = WorkloadRegime::classify(c0_active_pct);
        if detected == self.active_regime {
            self.pending_regime = None;
            self.pending_ticks = 0;
            return None;
        }
        if self.pending_regime == Some(detected) {
            self.pending_ticks = self.pending_ticks.saturating_add(1);
            if self.pending_ticks >= 2 {
                self.active_regime = detected;
                self.pending_regime = None;
                self.pending_ticks = 0;
                return Some(self.active().best_weights.clone());
            }
        } else {
            self.pending_regime = Some(detected);
            self.pending_ticks = 1;
        }
        None
    }

    pub fn set_lat_budget_us(&mut self, budget_us: f64) {
        for t in &mut self.trainers {
            t.lat_budget_us = budget_us;
        }
    }

    pub fn total_generations(&self) -> u32 {
        self.trainers.iter().map(|t| t.generation).sum()
    }

    pub fn best_weights_array(&self) -> [NnWeights; 3] {
        [
            self.trainers[0].best_weights.clone(),
            self.trainers[1].best_weights.clone(),
            self.trainers[2].best_weights.clone(),
        ]
    }

    pub fn save_to(&self, path: &Path) -> Result<()> {
        self.save_to_with_knee(path, None)
    }

    pub fn save_to_with_knee(&self, path: &Path, calibrated_knee_pct: Option<f64>) -> Result<()> {
        let cur = self.active();
        cur.best_weights.save_profile_full(
            path,
            self.total_generations(),
            cur.best_loss,
            Some(self.best_weights_array()),
            calibrated_knee_pct,
        )
    }
}

/// Canonical synthetic workload scenarios for `wattdog inspect` and unit testing.
/// Features: [util, runq, wake, duty, lat, active, smt, sync, pwr, prio, waker_aff, burst_stab, tgid_par, cache_hot, periodic, core_cap, util_vel, runq_vel, cpu_bound, task_recur]
pub fn canonical_scenarios() -> Vec<(&'static str, &'static str, [i32; NN_IN])> {
    vec![
        (
            "idle-daemon",
            "Quiet background daemon, low util, most cores asleep",
            [
                64, 0, 256, 64, 16, 64, 0, 0, 256, 512, 0, 0, 0, 256, 768, 1024, 512, 512, 0, 256,
            ],
        ),
        (
            "smt-pack-bg",
            "Chatty background task with SMT sibling already busy",
            [
                128, 0, 768, 128, 20, 128, 1024, 0, 384, 512, 0, 0, 0, 768, 896, 1024, 512, 512, 0,
                256,
            ],
        ),
        (
            "hybrid-ecore-bg",
            "Background worker on an efficiency E-core / LITTLE core",
            [
                192, 0, 512, 256, 24, 128, 0, 0, 512, 256, 0, 128, 0, 512, 768, 512, 512, 512, 0,
                256,
            ],
        ),
        (
            "ipc-pingpong",
            "Synchronous IPC/Wayland wake on warm waker core",
            [
                192, 0, 640, 96, 16, 128, 1024, 1024, 384, 512, 1024, 0, 0, 1024, 896, 1024, 512,
                512, 0, 512,
            ],
        ),
        (
            "nice19-batch",
            "Low-priority nice +19 indexer on battery",
            [
                384, 64, 192, 640, 32, 256, 1024, 0, 768, 32, 0, 512, 0, 512, 0, 1024, 512, 512,
                512, 256,
            ],
        ),
        (
            "interactive-ui",
            "Wayland/audio sync wakeup with elevated latency",
            [
                320, 256, 512, 96, 512, 320, 0, 1024, 256, 768, 0, 0, 0, 256, 512, 1024, 512, 512,
                0, 768,
            ],
        ),
        (
            "load-surge",
            "Sudden utilization & runqueue acceleration before latency builds!",
            [
                320, 256, 384, 512, 32, 256, 0, 0, 256, 512, 0, 256, 256, 256, 0, 1024, 1024, 1024,
                512, 640,
            ],
        ),
        (
            "parallel-spawn",
            "Freshly spawned 8-thread compute launch (tgid_par=1024!)",
            [
                256, 128, 128, 512, 32, 384, 0, 0, 512, 512, 0, 0, 1024, 0, 0, 1024, 768, 768, 768,
                512,
            ],
        ),
        (
            "sustained-compute",
            "Heavy sustained multi-ms ALU parallel compute burst",
            [
                960, 512, 128, 960, 128, 896, 0, 0, 128, 512, 0, 1024, 1024, 1024, 0, 1024, 512,
                512, 1024, 896,
            ],
        ),
        (
            "overloaded-contention",
            "Saturated runqueue + latency-sensitive sync wake",
            [
                960, 896, 384, 768, 700, 960, 0, 1024, 192, 640, 0, 768, 512, 256, 0, 1024, 896,
                896, 256, 896,
            ],
        ),
        (
            "battery-thermal",
            "Moderate load on battery at high CPU temperature",
            [
                384, 64, 320, 384, 48, 256, 1024, 0, 960, 512, 0, 128, 0, 512, 512, 1024, 512, 512,
                0, 256,
            ],
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prior_behaves_intelligently_across_regimes() {
        let nn = NnWeights::energy_aware_prior();

        let light_bg = [
            128, 0, 768, 128, 20, 128, 1024, 0, 384, 512, 0, 0, 0, 768, 896, 1024, 512, 512, 0, 256,
        ];
        let out_light = nn.infer_fixed(light_bg);

        let ipc_local = [
            192, 0, 640, 96, 16, 128, 1024, 1024, 384, 512, 1024, 0, 0, 1024, 896, 1024, 512, 512,
            0, 512,
        ];
        let out_ipc = nn.infer_fixed(ipc_local);

        let heavy_ui = [
            960, 768, 256, 320, 640, 896, 0, 1024, 128, 768, 0, 256, 0, 256, 0, 1024, 512, 512, 0,
            768,
        ];
        let out_ui = nn.infer_fixed(heavy_ui);

        let par_spawn = [
            256, 128, 128, 512, 32, 384, 0, 0, 512, 512, 0, 0, 1024, 0, 0, 1024, 768, 768, 768, 512,
        ];
        let out_par = nn.infer_fixed(par_spawn);

        let compute = [
            960, 384, 64, 960, 32, 768, 0, 0, 128, 512, 0, 1024, 1024, 1024, 0, 1024, 512, 512,
            1024, 896,
        ];
        let out_comp = nn.infer_fixed(compute);

        let nice_bg = [
            384, 64, 512, 192, 24, 192, 1024, 0, 768, 32, 0, 0, 0, 512, 0, 1024, 512, 512, 0, 256,
        ];
        let out_nice = nn.infer_fixed(nice_bg);

        let nice_batch = [
            384, 64, 192, 640, 32, 256, 1024, 0, 768, 32, 0, 512, 0, 512, 0, 1024, 512, 512, 512,
            256,
        ];
        let out_nice_batch = nn.infer_fixed(nice_batch);

        let surge = [
            320, 256, 384, 512, 32, 256, 0, 0, 256, 512, 0, 256, 256, 256, 0, 1024, 1024, 1024,
            512, 512,
        ];
        let cool = [
            320, 256, 384, 512, 32, 256, 0, 0, 256, 512, 0, 256, 256, 256, 0, 1024, 0, 0, 512, 512,
        ];
        let out_surge = nn.infer_fixed(surge);
        let out_cool = nn.infer_fixed(cool);

        assert!(
            out_nice_batch[1] > 0 && out_nice_batch[4] < 0,
            "expected nice+19 batch to stay packed ({}) with negative urgency ({})",
            out_nice_batch[1],
            out_nice_batch[4]
        );

        assert!(
            out_ui[0] > out_light[0],
            "expected higher perf for heavy UI ({}) than light bg ({})",
            out_ui[0],
            out_light[0]
        );
        assert!(
            out_light[1] > 0 && out_ipc[1] > 0,
            "expected positive pack bias for light bg ({}) and IPC local ({})",
            out_light[1],
            out_ipc[1]
        );
        assert!(
            out_ui[1] < 0 && out_comp[1] < 0 && out_par[1] < 0,
            "expected negative pack bias (spread) for heavy UI ({}), compute ({}), and parallel spawn ({})",
            out_ui[1],
            out_comp[1],
            out_par[1]
        );
        assert!(
            out_comp[2] > out_ui[2],
            "expected longer slice for compute ({}) than UI ({})",
            out_comp[2],
            out_ui[2]
        );
        assert!(
            out_comp[3] > out_light[3] && out_par[3] > out_light[3],
            "expected NN to dynamically expand cluster_width for compute ({}) & parallel spawn ({}) vs light bg ({})",
            out_comp[3],
            out_par[3],
            out_light[3]
        );
        assert!(
            out_ui[4] > out_comp[4] && out_ipc[4] > out_nice[4],
            "expected learned neural urgency (vdeadline) higher for UI ({}) & IPC ({}) than compute ({}) & nice+19 bg ({})",
            out_ui[4],
            out_ipc[4],
            out_comp[4],
            out_nice[4]
        );
        assert!(
            out_surge[0] > out_cool[0] && out_surge[3] > out_cool[3] && out_surge[1] < out_cool[1],
            "expected velocity surge (perf={}, pack={}, cluster={}) to proactively boost/spread/expand vs cool-down (perf={}, pack={}, cluster={})",
            out_surge[0],
            out_surge[1],
            out_surge[3],
            out_cool[0],
            out_cool[1],
            out_cool[3],
        );
    }

    #[test]
    fn workload_model_normalizes_nonstationary_load() {
        let mut model = WorkloadPowerModel::new();
        for i in 0..30 {
            let u = (i % 5) as f64 * 0.2;
            model.update(u, 5.0 + 25.0 * u);
        }
        let pred_idle = model.predict(0.0).unwrap();
        let pred_half = model.predict(0.5).unwrap();
        assert!((pred_idle - 5.0).abs() < 0.5, "pred_idle={pred_idle}");
        assert!((pred_half - 17.5).abs() < 0.5, "pred_half={pred_half}");
    }

    #[test]
    fn cma_es_converges_on_nonstationary_energy_latency_landscape() {
        let init = NnWeights::energy_aware_prior();
        let init_b20 = init.b2[0];
        let mut cma = OnlineCmaEs::new(init, 1500.0, 42);

        for step in 0..70 {
            let cand = cma.current_candidate();
            let u = 0.1 + 0.6 * ((step % 4) as f64 / 3.0);
            let perf_bias = cand.b2[0] as f64;
            let watts = 5.0 + 20.0 * u + 3.0 * (perf_bias + 0.9).powi(2);
            let p99 = if perf_bias < -1.3 { 2800.0 } else { 420.0 };
            let m = EvalMetrics {
                avg_watts: watts,
                p99_lat_us: p99,
                guard_trips: 0,
                c3_pct: (1.0 - u) * 85.0,
                active_util_frac: u,
                edp_score: None,
            };
            cma.report_and_next(m);
        }

        assert!(cma.generation >= 9);
        assert!(cma.best_loss.is_finite());
        assert!(
            cma.best_weights.b2[0] < init_b20,
            "expected CMA-ES to push b2[0] toward -0.9, got {} (init {init_b20})",
            cma.best_weights.b2[0]
        );
    }

    #[test]
    fn round_trip_weights_vector() {
        let nn = NnWeights::energy_aware_prior();
        let v = nn.to_vec();
        assert_eq!(v.len(), NN_PARAM_COUNT);
        let nn2 = NnWeights::from_vec(&v);
        assert_eq!(nn.to_vec(), nn2.to_vec());
    }

    #[test]
    fn regime_bank_switches_with_hysteresis_and_preserves_independent_banks() {
        let prior = NnWeights::energy_aware_prior();
        let mut bank = RegimeCmaBank::from_single(prior, 2000.0, 99);
        assert_eq!(bank.active_regime, WorkloadRegime::IdleLight);

        assert!(bank.observe_regime(65.0).is_none());
        assert_eq!(bank.active_regime, WorkloadRegime::IdleLight);

        assert!(bank.observe_regime(65.0).is_some());
        assert_eq!(bank.active_regime, WorkloadRegime::ComputeHeavy);

        bank.active_mut().report_and_next(EvalMetrics {
            avg_watts: 15.0,
            p99_lat_us: 300.0,
            guard_trips: 0,
            c3_pct: 20.0,
            active_util_frac: 0.7,
            edp_score: Some(28.0),
        });
        assert_eq!(
            bank.trainers[WorkloadRegime::IdleLight.index()].candidate_idx,
            0
        );
        assert_eq!(
            bank.trainers[WorkloadRegime::ComputeHeavy.index()].candidate_idx,
            1
        );
    }
}
