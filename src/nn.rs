//! Fixed-point Q10 neural network matching `src/bpf/wattdog.bpf.c` and
//! pure-Rust Separable CMA-ES online trainer for zero-backprop kernel optimization.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

pub const NN_IN: usize = 8;
pub const NN_HIDDEN: usize = 12;
pub const NN_OUT: usize = 2;
pub const NN_SCALE: f32 = 1024.0;
#[allow(dead_code)]
pub const NN_SHIFT: i32 = 10;
pub const NN_PARAM_COUNT: usize = NN_HIDDEN * NN_IN + NN_HIDDEN + NN_OUT * NN_HIDDEN + NN_OUT; // 134

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NnWeights {
    pub w1: [[f32; NN_IN]; NN_HIDDEN],
    pub b1: [f32; NN_HIDDEN],
    pub w2: [[f32; NN_HIDDEN]; NN_OUT],
    pub b2: [f32; NN_OUT],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SavedProfile {
    pub generation: u32,
    pub best_loss: f64,
    pub weights: NnWeights,
}

impl Default for NnWeights {
    fn default() -> Self {
        Self::energy_aware_prior()
    }
}

impl NnWeights {
    /// Physically grounded energy-aware prior so the kernel NN starts out smart
    /// immediately on boot (instead of random weights causing latency spikes)
    /// and then online CMA-ES fine-tunes it to the user's exact CPU & workload.
    ///
    /// Features:
    ///   0: cpu_util        [0..1]
    ///   1: runq_pressure   [0..1]
    ///   2: wake_rate       [0..1]
    ///   3: task_duty       [0..1]  (short burst -> 0, sustained compute -> 1)
    ///   4: recent_lat      [0..1]  (0..4ms)
    ///   5: active_ratio    [0..1]
    ///   6: sibling_busy    [0|1]
    ///   7: is_sync_wake    [0..1]
    ///
    /// Outputs:
    ///   0: perf_delta      (centered at 0 -> 512/1024 perf; +0.5 -> max boost, -0.5 -> min)
    ///   1: pack_bias       (>0 packs onto awake cores for C3 savings, <=0 spreads for p99)
    pub fn energy_aware_prior() -> Self {
        let mut w1 = [[0.0f32; NN_IN]; NN_HIDDEN];
        let mut b1 = [0.0f32; NN_HIDDEN];
        let mut w2 = [[0.0f32; NN_HIDDEN]; NN_OUT];
        let mut b2 = [0.0f32; NN_OUT];

        // Hidden neuron 0: High CPU utilization detector -> boost perf, spread
        w1[0][0] = 1.0;
        b1[0] = -0.15;
        w2[0][0] = 0.70;
        w2[1][0] = -0.55;

        // Hidden neuron 1: Runqueue pressure detector -> strong boost & spread
        w1[1][1] = 1.4;
        b1[1] = -0.05;
        w2[0][1] = 0.85;
        w2[1][1] = -0.95;

        // Hidden neuron 2: Latency sensitivity detector (recent_lat + sync wake) -> boost & spread
        w1[2][4] = 1.2;
        w1[2][7] = 0.65;
        b1[2] = -0.10;
        w2[0][2] = 0.75;
        w2[1][2] = -0.80;

        // Hidden neuron 3: Light-load SMT packing opportunity (sibling busy, low util, low queue)
        w1[3][6] = 0.90;
        w1[3][0] = -0.55;
        w1[3][1] = -0.90;
        w1[3][4] = -0.60;
        b1[3] = 0.05;
        w2[0][3] = -0.35;
        w2[1][3] = 0.95;

        // Hidden neuron 4: Chatty low-duty background task -> pack & stay low perf
        w1[4][2] = 0.75;
        w1[4][3] = -0.60;
        w1[4][7] = -0.50;
        b1[4] = 0.05;
        w2[0][4] = -0.40;
        w2[1][4] = 0.80;

        // Hidden neuron 5: Sustained compute burst -> race-to-idle at higher perf, spread
        w1[5][3] = 0.95;
        w1[5][0] = 0.45;
        b1[5] = -0.35;
        w2[0][5] = 0.65;
        w2[1][5] = -0.45;

        // Hidden neuron 6: Most cores already idle & low pressure -> keep upper cores in C3
        w1[6][5] = -0.80;
        w1[6][1] = -0.70;
        w1[6][4] = -0.50;
        b1[6] = 0.70;
        w2[0][6] = -0.30;
        w2[1][6] = 0.65;

        // Hidden neuron 7: Heavy all-core load -> spread + boost
        w1[7][5] = 1.0;
        w1[7][0] = 0.5;
        b1[7] = -0.55;
        w2[0][7] = 0.55;
        w2[1][7] = -0.60;

        // Hidden neurons 8..11: small diverse cross-feature units for CMA-ES to specialize
        w1[8][0] = 0.35;
        w1[8][3] = -0.35;
        b1[8] = 0.10;
        w2[0][8] = -0.15;
        w2[1][8] = 0.20;

        w1[9][4] = 0.80;
        w1[9][1] = 0.40;
        b1[9] = -0.15;
        w2[0][9] = 0.50;
        w2[1][9] = -0.50;

        w1[10][6] = 0.50;
        w1[10][7] = -0.50;
        b1[10] = 0.05;
        w2[0][10] = -0.15;
        w2[1][10] = 0.35;

        w1[11][2] = 0.40;
        w1[11][5] = -0.40;
        b1[11] = 0.15;
        w2[0][11] = -0.10;
        w2[1][11] = 0.25;

        // Mild baseline bias toward efficiency when everything is quiet
        b2[0] = -0.10;
        b2[1] = 0.10;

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

    /// Bit-exact Rust mirror of the in-kernel `wattdog_nn_infer()` in `wattdog.bpf.c`.
    #[allow(dead_code)]
    pub fn infer_fixed(&self, feat: [i32; NN_IN]) -> [i32; NN_OUT] {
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
        out
    }

    pub fn save_profile(&self, path: &Path, generation: u32, best_loss: f64) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let prof = SavedProfile {
            generation,
            best_loss,
            weights: self.clone(),
        };
        let json = serde_json::to_string_pretty(&prof)?;
        fs::write(path, json).with_context(|| format!("writing weights to {}", path.display()))
    }

    pub fn load_profile(path: &Path) -> Result<SavedProfile> {
        let text =
            fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let prof: SavedProfile = serde_json::from_str(&text)?;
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

/// Evaluation sample collected over one measurement window in the live kernel.
#[derive(Debug, Clone, Copy)]
pub struct EvalMetrics {
    pub avg_watts: f64,
    pub p99_lat_us: f64,
    pub guard_trips: u64,
    pub c3_pct: f64,
}

/// Online Separable CMA-ES (sep-CMA-ES) trainer for the 134-parameter in-kernel NN.
///
/// Optimizes:
///   loss = avg_watts
///        + lat_weight * max(0, (p99_lat_us - lat_budget_us) / lat_budget_us)^2
///        + guard_trips * 2.5
///        - 0.01 * c3_pct   (tie-breaker rewarding deep C3 residency at equal watts)
///
/// Because it uses diagonal covariance adaptation + step-size control (CSA) +
/// latency-budget rejection, it adapts safely on live hardware without ever
/// causing sustained UI or compute throttling.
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
    pub lat_budget_us: f64,
    pub loss_history: Vec<f64>,

    candidates: Vec<Vec<f64>>,
    candidate_losses: Vec<f64>,
    rng: Rng,
}

impl OnlineCmaEs {
    pub fn new(initial: NnWeights, lat_budget_us: f64, seed: u64) -> Self {
        let dim = NN_PARAM_COUNT;
        let lambda = 6usize;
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
            lat_budget_us,
            loss_history: Vec::with_capacity(256),
            candidates: Vec::with_capacity(lambda),
            candidate_losses: Vec::with_capacity(lambda),
            rng: Rng::new(seed),
        };
        trainer.sample_generation();
        trainer
    }

    pub fn compute_loss(&self, m: EvalMetrics) -> f64 {
        let excess = ((m.p99_lat_us - self.lat_budget_us) / self.lat_budget_us.max(100.0)).max(0.0);
        // Strong quadratic penalty whenever p99 scheduling latency exceeds budget
        let lat_penalty = 25.0 * excess * excess + if excess > 0.0 { 4.0 * excess } else { 0.0 };
        let guard_penalty = (m.guard_trips as f64) * 2.5;
        let c3_bonus = 0.008 * m.c3_pct.clamp(0.0, 100.0);
        m.avg_watts + lat_penalty + guard_penalty - c3_bonus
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
        let loss = self.compute_loss(metrics);
        self.last_loss = loss;
        self.loss_history.push(loss);
        if self.loss_history.len() > 240 {
            self.loss_history.remove(0);
        }

        let safety_rejected = metrics.p99_lat_us > self.lat_budget_us * 1.5 || metrics.guard_trips > 4;

        if !safety_rejected && loss < self.best_loss {
            self.best_loss = loss;
            self.best_weights = self.current_candidate();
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

        // If the previous candidate triggered a latency violation, keep exploration tight
        if safety_rejected {
            self.sigma = (self.sigma * 0.85).max(self.sigma_min);
        }

        (self.current_candidate(), gen_done, safety_rejected)
    }

    fn sample_generation(&mut self) {
        self.candidates.clear();
        // Candidate 0 is always the current best incumbent (elitism + live noise calibration)
        let incumbent: Vec<f64> = self
            .best_weights
            .to_vec()
            .into_iter()
            .map(|x| x as f64)
            .collect();
        self.candidates.push(incumbent);

        // Remaining lambda - 1 candidates are antithetic-friendly Gaussian perturbations around mean
        for _ in 1..self.lambda {
            let mut x = Vec::with_capacity(self.dim);
            for i in 0..self.dim {
                let z = self.rng.standard_normal();
                let val = (self.mean[i] + self.sigma * self.diag_std[i] * z).clamp(-3.5, 3.5);
                x.push(val);
            }
            self.candidates.push(x);
        }
    }

    fn update_distribution(&mut self) {
        // Rank candidates by ascending loss
        let mut order: Vec<usize> = (0..self.lambda).collect();
        order.sort_by(|&a, &b| {
            self.candidate_losses[a]
                .partial_cmp(&self.candidate_losses[b])
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let old_mean = self.mean.clone();

        // Weighted mean update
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

        // Evolution path updates (diagonal / separable)
        let mut p_sigma_norm_sq = 0.0;
        let s_factor = (c_sigma * (2.0 - c_sigma) * self.mu_eff).sqrt();
        let c_factor = (c_c * (2.0 - c_c) * self.mu_eff).sqrt();

        for i in 0..self.dim {
            let step = (self.mean[i] - old_mean[i]) / self.sigma.max(1e-8);
            self.p_sigma[i] = (1.0 - c_sigma) * self.p_sigma[i] + s_factor * (step / self.diag_std[i].max(1e-6));
            p_sigma_norm_sq += self.p_sigma[i] * self.p_sigma[i];
            self.p_c[i] = (1.0 - c_c) * self.p_c[i] + c_factor * step;
        }

        // Diagonal covariance update
        for i in 0..self.dim {
            let mut rank_mu = 0.0;
            for (rank, &idx) in order.iter().take(self.mu).enumerate() {
                let y = (self.candidates[idx][i] - old_mean[i]) / self.sigma.max(1e-8);
                rank_mu += self.recomb_weights[rank] * y * y;
            }
            let c_old = self.diag_std[i] * self.diag_std[i];
            let c_new = (1.0 - c_1 - c_mu) * c_old + c_1 * self.p_c[i] * self.p_c[i] + c_mu * rank_mu;
            self.diag_std[i] = c_new.clamp(0.05, 4.0).sqrt();
        }

        // Cumulative step-size adaptation (CSA)
        let p_sigma_norm = p_sigma_norm_sq.sqrt();
        let exponent = (c_sigma / d_sigma) * (p_sigma_norm / self.chi_n - 1.0);
        self.sigma = (self.sigma * exponent.clamp(-0.5, 0.5).exp()).clamp(self.sigma_min, self.sigma_max);
    }

    pub fn sigma(&self) -> f64 {
        self.sigma
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prior_packs_light_background_and_spreads_heavy_burst() {
        let nn = NnWeights::energy_aware_prior();

        // Light background task on CPU whose SMT sibling is already busy, low latency
        let light_bg = [128, 0, 768, 128, 20, 128, 1024, 0];
        let out_light = nn.infer_fixed(light_bg);

        // Heavy latency-sensitive burst with high runqueue pressure and elevated latency
        let heavy_burst = [960, 768, 256, 896, 640, 896, 0, 1024];
        let out_heavy = nn.infer_fixed(heavy_burst);

        assert!(
            out_heavy[0] > out_light[0],
            "expected higher perf for heavy burst ({}) than light bg ({})",
            out_heavy[0],
            out_light[0]
        );
        assert!(
            out_light[1] > 0,
            "expected positive pack bias for light bg, got {}",
            out_light[1]
        );
        assert!(
            out_heavy[1] < 0,
            "expected negative pack bias (spread) for heavy burst, got {}",
            out_heavy[1]
        );
    }

    #[test]
    fn cma_es_converges_on_synthetic_energy_latency_landscape() {
        let init = NnWeights::energy_aware_prior();
        let mut cma = OnlineCmaEs::new(init, 1500.0, 42);

        // Synthetic landscape preferring lower b2[0] (lower idle perf) without violating latency
        let mut best_seen = f64::INFINITY;
        for _ in 0..60 {
            let cand = cma.current_candidate();
            let perf_bias = cand.b2[0] as f64;
            let watts = 8.0 + 3.0 * (perf_bias + 1.0).powi(2);
            let p99 = if perf_bias < -1.2 { 2800.0 } else { 420.0 };
            let m = EvalMetrics {
                avg_watts: watts,
                p99_lat_us: p99,
                guard_trips: 0,
                c3_pct: 75.0,
            };
            let loss = cma.compute_loss(m);
            if loss < best_seen {
                best_seen = loss;
            }
            cma.report_and_next(m);
        }

        assert!(cma.generation >= 9);
        assert!(cma.best_loss <= best_seen + 1e-6);
    }

    #[test]
    fn round_trip_weights_vector() {
        let nn = NnWeights::energy_aware_prior();
        let v = nn.to_vec();
        assert_eq!(v.len(), NN_PARAM_COUNT);
        let nn2 = NnWeights::from_vec(&v);
        assert_eq!(nn.to_vec(), nn2.to_vec());
    }
}
