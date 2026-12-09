//! Fixed-point Q10 neural network (`10 -> 16 ReLU -> 3`) matching `src/bpf/wattdog.bpf.c`,
//! workload-normalized online power modeling, and pure-Rust Antithetic Separable CMA-ES
//! for zero-backprop live in-kernel optimization.

use anyhow::{Context, Result};
use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

pub const NN_IN: usize = 10;
pub const NN_HIDDEN: usize = 16;
pub const NN_OUT: usize = 3;
pub const NN_SCALE: f32 = 1024.0;
pub const NN_SHIFT: i32 = 10;
pub const NN_PARAM_COUNT: usize = NN_HIDDEN * NN_IN + NN_HIDDEN + NN_OUT * NN_HIDDEN + NN_OUT; // 227

pub const PROFILE_VERSION: u32 = 3;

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
];

pub const HIDDEN_NAMES: [&str; NN_HIDDEN] = [
    "HighUtil",
    "RunqPress",
    "LatSens",
    "SmtPack",
    "BgPack",
    "Compute",
    "KeepC3",
    "AllCore",
    "PwrSave",
    "HighPrio",
    "LowPrioBg",
    "BurstSlice",
    "CrossA",
    "CrossB",
    "CrossC",
    "CrossD",
];

#[allow(dead_code)]
pub const OUTPUT_NAMES: [&str; NN_OUT] = ["perf_delta", "pack_bias", "slice_delta"];

/// High-level scheduling/energy profile controlling bounds, core-parking, and DVFS policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum PowerProfile {
    /// Adapts automatically: Endurance/Eco on battery, Balanced on AC.
    Auto,
    /// Maximum battery hours: soft core-parking (2 cores), turbo OFF, EPP=power, low-power EC, ABM=3.
    Endurance,
    /// Aggressive deep-C3 packing & lower DVFS floor with on-demand turbo boost.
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
                640,
                (user_lat_budget_us as f64 * 1.6) as u64,
                2500,
                14_000,
            ),
            Self::Eco => (
                96,
                832,
                (user_lat_budget_us as f64 * 1.35) as u64,
                2000,
                12_000,
            ),
            Self::Auto | Self::Balanced => (160, 1024, user_lat_budget_us, 1500, 10_000),
            Self::Performance => (384, 1024, (user_lat_budget_us / 2).max(500), 1000, 8000),
        }
    }

    /// Soft core-parking ceiling (`active_cpu_cap` in BPF; 0 = unlimited).
    /// Keeps upper physical cores completely asleep in deep C3/C6 during light/moderate loads.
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
                    192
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
    pub w2: [[f32; NN_HIDDEN]; NN_OUT],
    pub b2: [f32; NN_OUT],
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
    /// Optional per-regime specialized weights (v3+): `[IdleLight, InteractiveMixed, ComputeHeavy]`.
    #[serde(default)]
    pub regime_weights: Option<[NnWeights; 3]>,
}

fn default_version() -> u32 {
    PROFILE_VERSION
}

fn default_arch() -> String {
    format!("{NN_IN}->{NN_HIDDEN}->{NN_OUT}")
}

#[derive(Debug, Clone, Copy)]
pub struct NnInferenceDetail {
    pub hidden: [i32; NN_HIDDEN],
    pub out: [i32; NN_OUT],
}

impl Default for NnWeights {
    fn default() -> Self {
        Self::energy_aware_prior()
    }
}

impl NnWeights {
    /// Physically grounded energy-aware prior so the kernel NN starts out smart
    /// immediately on boot (instead of random weights causing latency spikes)
    /// and then online Antithetic CMA-ES specializes it to the exact CPU & workload.
    pub fn energy_aware_prior() -> Self {
        let mut w1 = [[0.0f32; NN_IN]; NN_HIDDEN];
        let mut b1 = [0.0f32; NN_HIDDEN];
        let mut w2 = [[0.0f32; NN_HIDDEN]; NN_OUT];
        let mut b2 = [0.0f32; NN_OUT];

        // 0: HighUtil — High CPU utilization detector -> boost perf, spread, slightly longer slice
        w1[0][0] = 1.00;
        b1[0] = -0.15;
        w2[0][0] = 0.70;
        w2[1][0] = -0.55;
        w2[2][0] = 0.25;

        // 1: RunqPress — Shared runqueue pressure -> strong boost, strong spread, shorter fair slice
        w1[1][1] = 1.40;
        b1[1] = -0.05;
        w2[0][1] = 0.85;
        w2[1][1] = -0.95;
        w2[2][1] = -0.65;

        // 2: LatSens — Latency sensitivity (recent_lat + sync wake) -> boost, spread, short crisp slice
        w1[2][4] = 1.20;
        w1[2][7] = 0.65;
        b1[2] = -0.10;
        w2[0][2] = 0.75;
        w2[1][2] = -0.80;
        w2[2][2] = -0.75;

        // 3: SmtPack — Light-load SMT packing opportunity (sibling busy, low util/queue/lat)
        w1[3][6] = 0.95;
        w1[3][0] = -0.55;
        w1[3][1] = -0.90;
        w1[3][4] = -0.60;
        b1[3] = 0.05;
        w2[0][3] = -0.22;
        w2[1][3] = 0.95;
        w2[2][3] = -0.10;

        // 4: BgPack — Chatty low-duty background task -> pack & stay low perf
        w1[4][2] = 0.75;
        w1[4][3] = -0.60;
        w1[4][7] = -0.50;
        b1[4] = 0.05;
        w2[0][4] = -0.40;
        w2[1][4] = 0.80;
        w2[2][4] = -0.15;

        // 5: Compute — Sustained compute burst -> race-to-idle boost, spread, long slice (less ctxsw!)
        w1[5][3] = 0.95;
        w1[5][0] = 0.45;
        b1[5] = -0.35;
        w2[0][5] = 0.65;
        w2[1][5] = -0.45;
        w2[2][5] = 0.85;

        // 6: KeepC3 — Most cores idle & low pressure -> pack to keep upper cores in deep C3
        w1[6][5] = -0.80;
        w1[6][1] = -0.70;
        w1[6][4] = -0.50;
        b1[6] = 0.70;
        w2[0][6] = -0.30;
        w2[1][6] = 0.65;
        w2[2][6] = 0.05;

        // 7: AllCore — Heavy all-core load -> spread + boost + long throughput slice
        w1[7][5] = 1.00;
        w1[7][0] = 0.50;
        b1[7] = -0.55;
        w2[0][7] = 0.55;
        w2[1][7] = -0.60;
        w2[2][7] = 0.55;

        // 8: PwrSave — Battery / thermal pressure (when latency & queue are calm) -> trim perf, pack harder
        w1[8][8] = 1.05;
        w1[8][4] = -0.75;
        w1[8][1] = -0.55;
        b1[8] = -0.10;
        w2[0][8] = -0.32;
        w2[1][8] = 0.70;
        w2[2][8] = 0.15;

        // 9: HighPrio — Nice < 0 / high-weight task -> boost + spread + responsive slice
        w1[9][9] = 1.25;
        b1[9] = -0.65;
        w2[0][9] = 0.65;
        w2[1][9] = -0.75;
        w2[2][9] = -0.50;

        // 10: LowPrioBg — Nice > 0 background batch task -> downclock + pack + long coalesced slice
        w1[10][9] = -1.25;
        w1[10][4] = -0.45;
        b1[10] = 0.55;
        w2[0][10] = -0.55;
        w2[1][10] = 0.85;
        w2[2][10] = 0.45;

        // 11: BurstSlice — Short interactive sync wakeup -> crisp short slice + spread
        w1[11][7] = 0.90;
        w1[11][3] = -0.65;
        b1[11] = -0.10;
        w2[0][11] = 0.25;
        w2[1][11] = -0.45;
        w2[2][11] = -0.70;

        // 12..15: Diverse cross-feature units for online CMA-ES specialization
        w1[12][0] = 0.35;
        w1[12][3] = -0.35;
        w1[12][8] = 0.25;
        b1[12] = 0.05;
        w2[0][12] = -0.15;
        w2[1][12] = 0.20;
        w2[2][12] = -0.10;

        w1[13][4] = 0.80;
        w1[13][1] = 0.40;
        b1[13] = -0.15;
        w2[0][13] = 0.45;
        w2[1][13] = -0.45;
        w2[2][13] = -0.35;

        w1[14][6] = 0.50;
        w1[14][7] = -0.50;
        w1[14][8] = 0.30;
        b1[14] = 0.05;
        w2[0][14] = -0.15;
        w2[1][14] = 0.35;
        w2[2][14] = 0.10;

        w1[15][2] = 0.40;
        w1[15][5] = -0.40;
        w1[15][9] = -0.25;
        b1[15] = 0.15;
        w2[0][15] = -0.10;
        w2[1][15] = 0.25;
        w2[2][15] = 0.05;

        // Mild baseline bias toward efficiency when everything is quiet
        b2[0] = -0.10;
        b2[1] = 0.10;
        b2[2] = -0.05;

        Self { w1, b1, w2, b2 }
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
        let mut w2 = [[0.0f32; NN_HIDDEN]; NN_OUT];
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
        Self { w1, b1, w2, b2 }
    }

    /// Quantize float weights to Q10 fixed-point i32 layout matching `struct wattdog_nn_weights`.
    pub fn to_fixed_raw(&self) -> crate::bpf_intf::wattdog_nn_weights {
        let q = |x: f32| -> i32 { (x.clamp(-3.5, 3.5) * NN_SCALE).round() as i32 };
        let mut out = crate::bpf_intf::wattdog_nn_weights {
            w1: [[0; NN_IN]; NN_HIDDEN],
            b1: [0; NN_HIDDEN],
            w2: [[0; NN_HIDDEN]; NN_OUT],
            b2: [0; NN_OUT],
        };
        for j in 0..NN_HIDDEN {
            for i in 0..NN_IN {
                out.w1[j][i] = q(self.w1[j][i]);
            }
            out.b1[j] = q(self.b1[j]);
        }
        for k in 0..NN_OUT {
            for j in 0..NN_HIDDEN {
                out.w2[k][j] = q(self.w2[k][j]);
            }
            out.b2[k] = q(self.b2[k]);
        }
        out
    }

    /// Bit-exact Rust mirror of `wattdog_nn_infer()` returning hidden activations and outputs.
    pub fn infer_detailed(&self, feat: [i32; NN_IN]) -> NnInferenceDetail {
        let raw = self.to_fixed_raw();
        let mut hidden = [0i32; NN_HIDDEN];
        for j in 0..NN_HIDDEN {
            let mut acc: i64 = (raw.b1[j] as i64) << NN_SHIFT;
            for i in 0..NN_IN {
                acc += (raw.w1[j][i] as i64) * (feat[i] as i64);
            }
            let x = (acc >> NN_SHIFT) as i32;
            hidden[j] = x & !(x >> 31);
        }

        let mut out = [0i32; NN_OUT];
        for k in 0..NN_OUT {
            let mut acc: i64 = (raw.b2[k] as i64) << NN_SHIFT;
            for j in 0..NN_HIDDEN {
                acc += (raw.w2[k][j] as i64) * (hidden[j] as i64);
            }
            out[k] = ((acc >> NN_SHIFT) as i32).clamp(-2048, 2048);
        }
        NnInferenceDetail { hidden, out }
    }

    /// Bit-exact Rust mirror of the in-kernel `wattdog_nn_infer()` in `wattdog.bpf.c`.
    #[allow(dead_code)]
    pub fn infer_fixed(&self, feat: [i32; NN_IN]) -> [i32; NN_OUT] {
        self.infer_detailed(feat).out
    }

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
        };
        let json = serde_json::to_string_pretty(&prof)?;
        fs::write(path, json).with_context(|| format!("writing weights to {}", path.display()))
    }

    pub fn load_profile(path: &Path) -> Result<SavedProfile> {
        let text =
            fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let prof: SavedProfile = serde_json::from_str(&text)
            .with_context(|| format!("parsing NN profile (expected {}->{}->{})", NN_IN, NN_HIDDEN, NN_OUT))?;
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
/// Allows CMA-ES to separate genuine scheduling energy savings from user workload shifts!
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

    /// Predict expected watts at active CPU utilization fraction `u` [0..1].
    pub fn predict(&self, u: f64) -> Option<f64> {
        if self.samples < 4 {
            return None;
        }
        Some((self.intercept_w + self.slope_w * u.clamp(0.0, 1.0)).max(0.1))
    }

    /// Update the online regression with an observed `(u, watts)` pair.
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

        // Only fit a non-zero slope once we have genuine utilization spread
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
    /// Fraction of system CPU capacity actively executing (`C0% / 100.0`, in `0.0..=1.0`).
    pub active_util_frac: f64,
}

/// Online Antithetic Separable CMA-ES (sep-CMA-ES) trainer for the 227-parameter in-kernel NN.
///
/// Optimizes workload-normalized energy + strict latency guardrail:
///   eff_watts = avg_watts - slope * (active_util - mean_util)   (removes user workload swings)
///   loss      = eff_watts
///             + 25 * excess^2 + 4 * excess     (when p99 > lat_budget_us)
///             + 2.5 * guard_trips
///             - 0.008 * c3_pct
///
/// Features:
///   - Antithetic (mirrored) pairs `(m + σDz, m - σDz)` cut gradient variance in half.
///   - Candidate 0 is always the best incumbent with EWMA re-calibration so a single
///     lucky idle dip can never permanently freeze `best_loss`.
///   - Safety rejection immediately restores the incumbent and tightens `σ`.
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
        // 1 incumbent + 3 mirrored antithetic pairs = 7 candidates per generation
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

        let mean: Vec<f64> = initial.to_vec().into_iter().map(|x| x as f64).collect();
        let mut trainer = Self {
            dim,
            lambda,
            mu,
            recomb_weights,
            mu_eff,
            mean,
            diag_std: vec![1.0; dim],
            p_sigma: vec![0.0; dim],
            p_c: vec![0.0; dim],
            sigma: 0.08,
            sigma_min: 0.015,
            sigma_max: 0.28,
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
        let u = m.active_util_frac.clamp(0.0, 1.0);
        let (eff_watts, residual_w) = if let Some(pred) = self.power_model.predict(u) {
            let resid = m.avg_watts - pred;
            // Anchor around model's mean watts so the loss stays on an intuitive positive Watt scale
            ((self.power_model.mean_w + resid).max(0.0), resid)
        } else {
            (m.avg_watts, 0.0)
        };

        let excess =
            ((m.p99_lat_us - self.lat_budget_us) / self.lat_budget_us.max(100.0)).max(0.0);
        let lat_penalty = 25.0 * excess * excess + if excess > 0.0 { 4.0 * excess } else { 0.0 };
        let guard_penalty = (m.guard_trips as f64) * 2.5;
        let c3_bonus = 0.008 * m.c3_pct.clamp(0.0, 100.0);
        (eff_watts + lat_penalty + guard_penalty - c3_bonus, residual_w)
    }

    /// Returns the candidate weights currently under evaluation in the kernel.
    pub fn current_candidate(&self) -> NnWeights {
        let vec_f32: Vec<f32> = self.candidates[self.candidate_idx]
            .iter()
            .map(|&x| x as f32)
            .collect();
        NnWeights::from_vec(&vec_f32)
    }

    /// Record real hardware metrics for the current candidate and return the next
    /// weight vector to hot-swap into the kernel.
    ///
    /// Returns `(next_weights, generation_completed, safety_rejected)`.
    pub fn report_and_next(&mut self, metrics: EvalMetrics) -> (NnWeights, bool, bool) {
        let (loss, residual_w) = self.compute_loss(metrics);
        // Update workload baseline AFTER scoring this candidate so we don't leak self into baseline
        self.power_model
            .update(metrics.active_util_frac, metrics.avg_watts);

        self.last_loss = loss;
        self.last_residual_w = residual_w;
        self.loss_history.push(loss);
        if self.loss_history.len() > 240 {
            self.loss_history.remove(0);
        }

        let safety_rejected =
            metrics.p99_lat_us > self.lat_budget_us * 1.5 || metrics.guard_trips > 4;

        if !safety_rejected {
            if self.candidate_idx == 0 && self.best_loss.is_finite() {
                // EWMA re-calibration of the incumbent prevents stale lucky-idle lock-in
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
        // Candidate 0 is always the current best incumbent (elitism + drift calibration)
        let incumbent: Vec<f64> = self
            .best_weights
            .to_vec()
            .into_iter()
            .map(|x| x as f64)
            .collect();
        self.candidates.push(incumbent);

        // Remaining candidates come in exact antithetic (mirrored) pairs: (+z, -z)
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

        // Handle odd tail if lambda is ever even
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
        let mut order: Vec<usize> = (0..self.lambda).collect();
        order.sort_by(|&a, &b| {
            self.candidate_losses[a]
                .partial_cmp(&self.candidate_losses[b])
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
            self.p_sigma[i] = (1.0 - c_sigma) * self.p_sigma[i]
                + s_factor * (step / self.diag_std[i].max(1e-6));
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
/// (`IdleLight`, `InteractiveMixed`, `ComputeHeavy`) with 2-sample hysteresis
/// so training on heavy compiles never overwrites idle/browsing weights.
#[derive(Debug, Clone)]
pub struct RegimeCmaBank {
    trainers: [OnlineCmaEs; 3],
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
        Self::new([initial.clone(), initial.clone(), initial], lat_budget_us, seed)
    }

    pub fn active(&self) -> &OnlineCmaEs {
        &self.trainers[self.active_regime.index()]
    }

    pub fn active_mut(&mut self) -> &mut OnlineCmaEs {
        &mut self.trainers[self.active_regime.index()]
    }

    /// Update active regime with 2-tick hysteresis; returns `Some(new_weights)` if regime switched.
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
        let cur = self.active();
        cur.best_weights.save_profile_with_regimes(
            path,
            self.total_generations(),
            cur.best_loss,
            Some(self.best_weights_array()),
        )
    }
}

/// Canonical synthetic workload scenarios for `wattdog inspect` and unit testing.
pub fn canonical_scenarios() -> Vec<(&'static str, &'static str, [i32; NN_IN])> {
    vec![
        (
            "idle-daemon",
            "Quiet background daemon, low util, most cores asleep",
            [64, 0, 256, 64, 16, 64, 0, 0, 256, 512],
        ),
        (
            "smt-pack-bg",
            "Chatty background task with SMT sibling already busy",
            [128, 0, 768, 128, 20, 128, 1024, 0, 384, 512],
        ),
        (
            "nice19-batch",
            "Low-priority nice +19 indexer on battery",
            [384, 64, 192, 640, 32, 256, 1024, 0, 768, 32],
        ),
        (
            "interactive-ui",
            "Wayland/audio sync wakeup with elevated latency",
            [320, 256, 512, 96, 512, 320, 0, 1024, 256, 768],
        ),
        (
            "sustained-compute",
            "Heavy sustained parallel compute burst on AC",
            [960, 512, 128, 960, 128, 896, 0, 0, 128, 512],
        ),
        (
            "overloaded-contention",
            "Saturated runqueue + latency-sensitive sync wake",
            [960, 896, 384, 768, 700, 960, 0, 1024, 192, 640],
        ),
        (
            "battery-thermal",
            "Moderate load on battery at high CPU temperature",
            [384, 64, 320, 384, 48, 256, 1024, 0, 960, 512],
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prior_behaves_intelligently_across_regimes() {
        let nn = NnWeights::energy_aware_prior();

        // Light background with busy SMT sibling -> pack & low perf
        let light_bg = [128, 0, 768, 128, 20, 128, 1024, 0, 384, 512];
        let out_light = nn.infer_fixed(light_bg);

        // Heavy latency-sensitive burst -> high perf, spread, short slice
        let heavy_ui = [960, 768, 256, 320, 640, 896, 0, 1024, 128, 768];
        let out_ui = nn.infer_fixed(heavy_ui);

        // Pure sustained compute -> high perf, spread, LONGER slice than interactive UI
        let compute = [960, 128, 64, 960, 32, 768, 0, 0, 128, 512];
        let out_comp = nn.infer_fixed(compute);

        // Nice +19 batch on battery -> lower perf & stronger pack than compute
        let nice_bg = [320, 0, 256, 512, 16, 192, 1024, 0, 896, 32];
        let out_nice = nn.infer_fixed(nice_bg);

        assert!(
            out_ui[0] > out_light[0],
            "expected higher perf for heavy UI ({}) than light bg ({})",
            out_ui[0],
            out_light[0]
        );
        assert!(
            out_light[1] > 0,
            "expected positive pack bias for light bg, got {}",
            out_light[1]
        );
        assert!(
            out_ui[1] < 0,
            "expected negative pack bias (spread) for heavy UI, got {}",
            out_ui[1]
        );
        assert!(
            out_comp[2] > out_ui[2],
            "expected longer slice for sustained compute ({}) than interactive UI ({})",
            out_comp[2],
            out_ui[2]
        );
        assert!(
            out_nice[1] > 0 && out_nice[0] < out_comp[0],
            "expected nice+19 battery batch to pack & downclock: out_nice={out_nice:?}, out_comp={out_comp:?}"
        );
    }

    #[test]
    fn workload_model_normalizes_nonstationary_load() {
        let mut model = WorkloadPowerModel::new();
        // True system: P(u) = 5.0 + 25.0 * u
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
        let mut cma = OnlineCmaEs::new(init, 1500.0, 42);

        // Non-stationary workload utilization fluctuating between 10% and 70%
        let mut best_eff = f64::INFINITY;
        for step in 0..70 {
            let cand = cma.current_candidate();
            let u = 0.1 + 0.6 * ((step % 4) as f64 / 3.0);
            let perf_bias = cand.b2[0] as f64;
            let watts = 5.0 + 20.0 * u + 3.0 * (perf_bias + 0.8).powi(2);
            let p99 = if perf_bias < -1.2 { 2800.0 } else { 420.0 };
            let m = EvalMetrics {
                avg_watts: watts,
                p99_lat_us: p99,
                guard_trips: 0,
                c3_pct: (1.0 - u) * 85.0,
                active_util_frac: u,
            };
            let (loss, _) = cma.compute_loss(m);
            if loss < best_eff {
                best_eff = loss;
            }
            cma.report_and_next(m);
        }

        assert!(cma.generation >= 9);
        assert!(cma.best_loss.is_finite());
        assert!(
            cma.best_weights.b2[0] < init_b20(),
            "expected CMA-ES to push b2[0] toward optimum -0.8, got {}",
            cma.best_weights.b2[0]
        );
    }

    fn init_b20() -> f32 {
        NnWeights::energy_aware_prior().b2[0]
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

        // Single spike does not thrash regime
        assert!(bank.observe_regime(65.0).is_none());
        assert_eq!(bank.active_regime, WorkloadRegime::IdleLight);

        // Second consecutive high-util sample transitions cleanly to ComputeHeavy
        assert!(bank.observe_regime(65.0).is_some());
        assert_eq!(bank.active_regime, WorkloadRegime::ComputeHeavy);

        // Training in ComputeHeavy leaves IdleLight generation untouched
        bank.active_mut().report_and_next(EvalMetrics {
            avg_watts: 15.0,
            p99_lat_us: 300.0,
            guard_trips: 0,
            c3_pct: 20.0,
            active_util_frac: 0.7,
        });
        assert_eq!(bank.trainers[WorkloadRegime::IdleLight.index()].candidate_idx, 0);
        assert_eq!(bank.trainers[WorkloadRegime::ComputeHeavy.index()].candidate_idx, 1);
    }
}
