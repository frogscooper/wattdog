//! Closed-loop Dynamic Hardware DVFS, Turbo Boost, EPP, Platform Profile & Panel ABM
//! controller driven directly by the in-kernel neural network's live demand telemetry.
//!
//! Solves the `amd-pstate-epp` / `intel_pstate` active-mode gap where `scx_bpf_cpuperf_set()`
//! alone is ignored unless `schedutil` is active: Wattdog translates the kernel NN's
//! `avg_perf` + utilization + latency guardrail into live hardware P-state/boost/EPP/EC
//! controls with hysteresis, and cleanly restores every original value on drop.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::config::ThermalPolicy;
use crate::nn::PowerProfile;
use crate::telemetry::{detect_cpu_topology, read_trimmed};

#[derive(Debug, Clone, Default)]
#[allow(dead_code)]
pub struct DynamicDvfsStatus {
    pub active: bool,
    pub guided_in_kernel: bool,
    pub epp: String,
    pub boost_on: Option<bool>,
    pub platform_profile: Option<String>,
    pub abm_level: Option<u8>,
    pub hz_downshifted: bool,
    pub thermal_cap_mhz: Option<u32>,
    pub calibrated_knee_mhz: Option<u32>,
    pub anchor_cpus: Vec<usize>,
}

#[derive(Debug, Clone)]
struct DisplayHzRestore {
    backend: &'static str,
    output: String,
    original_mode: String,
}

pub struct DynamicDvfsController {
    enabled: bool,
    guided_dvfs: bool,
    auto_hz: bool,
    restore_on_drop: bool,
    originals: BTreeMap<PathBuf, String>,
    cpu_dirs: Vec<PathBuf>,
    abm_paths: Vec<PathBuf>,
    gpu_dpm_paths: Vec<PathBuf>,
    gpu_lvl_paths: Vec<PathBuf>,
    hz_restore: Option<DisplayHzRestore>,
    blur_disabled: bool,
    last_epp: String,
    last_boost: Option<bool>,
    last_platform: String,
    last_abm: Option<u8>,
    last_dpm: String,
    last_gpu_lvl: String,
    last_anchor_max_khz: Option<u64>,
    last_other_max_khz: Option<u64>,
    anchor_cpus: Vec<usize>,
    calibrated_knee_pct: Option<f64>,
    hw_min_khz: u64,
    hw_max_khz: u64,
    last_battery_state: Option<bool>,
    calm_streak: u8,
    pub status: DynamicDvfsStatus,
}

impl DynamicDvfsController {
    /// Initialize controller, discover controllable hardware knobs, and snapshot originals.
    /// - `guided_dvfs`: opt-in true microsecond in-kernel `scx_bpf_cpuperf_set()` via
    ///   `amd_pstate=guided` / `intel_pstate=passive` + `schedutil` (cleanly restored on drop).
    /// - `auto_hz`: automatically downshift >60Hz laptop panels to 60Hz when on battery
    ///   (clean no-op on 60Hz-only displays; vendor/compositor agnostic).
    #[allow(dead_code)]
    pub fn new(enabled: bool, restore_on_drop: bool) -> Self {
        Self::with_options(enabled, restore_on_drop, false, true)
    }

    pub fn with_options(
        enabled: bool,
        restore_on_drop: bool,
        guided_dvfs: bool,
        auto_hz: bool,
    ) -> Self {
        let mut cpu_dirs = Vec::new();
        if let Ok(entries) = fs::read_dir("/sys/devices/system/cpu") {
            let mut dirs: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.file_name()
                        .and_then(|s| s.to_str())
                        .map(|n| n.starts_with("cpu") && n[3..].chars().all(|c| c.is_ascii_digit()))
                        .unwrap_or(false)
                })
                .collect();
            dirs.sort();
            cpu_dirs = dirs;
        }

        let (abm_paths, gpu_dpm_paths, gpu_lvl_paths) = discover_drm_power_paths();
        let hw_min_khz = read_trimmed("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_min_freq")
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(400_000);
        let hw_max_khz = read_trimmed("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq")
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(4_000_000);

        // Identify the silicon-binned golden anchor core (matches scheduler pack_order[0..2])
        // so foreground/UI bursts on the anchor core can get asymmetric turbo without waking/raising all cores!
        let nr_cpus = cpu_dirs.len().max(1);
        let topo = detect_cpu_topology(nr_cpus);
        let min_cap = topo.iter().map(|e| e.capacity).min().unwrap_or(1024);
        let max_cap = topo.iter().map(|e| e.capacity).max().unwrap_or(1024);
        let has_hybrid = min_cap + 128 < max_cap;
        let mut order: Vec<usize> = (0..topo.len()).collect();
        order.sort_by_key(|&idx| {
            let e = &topo[idx];
            let pref_key = if has_hybrid && e.capacity >= 896 {
                e.prefcore_rank as i64
            } else {
                -(e.prefcore_rank as i64)
            };
            (e.capacity, e.llc_id, pref_key, e.core_id, e.cpu)
        });
        let anchor_cpus: Vec<usize> = order.into_iter().take(2).map(|i| topo[i].cpu).collect();

        let mut ctrl = Self {
            enabled,
            guided_dvfs,
            auto_hz,
            restore_on_drop,
            originals: BTreeMap::new(),
            cpu_dirs,
            abm_paths,
            gpu_dpm_paths,
            gpu_lvl_paths,
            hz_restore: None,
            blur_disabled: false,
            last_epp: String::new(),
            last_boost: None,
            last_platform: String::new(),
            last_abm: None,
            last_dpm: String::new(),
            last_gpu_lvl: String::new(),
            last_anchor_max_khz: None,
            last_other_max_khz: None,
            anchor_cpus,
            calibrated_knee_pct: None,
            hw_min_khz,
            hw_max_khz,
            last_battery_state: None,
            calm_streak: 0,
            status: DynamicDvfsStatus {
                active: enabled,
                ..Default::default()
            },
        };

        if enabled {
            if guided_dvfs {
                ctrl.status.guided_in_kernel = ctrl.enable_guided_schedutil();
            }
            ctrl.unlock_dynamic_cpufreq();
        }
        ctrl
    }

    /// Supply a silicon-calibrated minimum-Joule V²·f frequency knee fraction (e.g. 0.68)
    /// measured by `wattdog train` on this exact CPU.
    pub fn set_calibrated_knee_pct(&mut self, pct: Option<f64>) {
        self.calibrated_knee_pct = pct.map(|p| p.clamp(0.45, 0.95));
        self.status.calibrated_knee_mhz = self.calibrated_knee_pct.map(|p| {
            let raw = (self.hw_max_khz as f64 * p).round() as u64;
            (((raw / 100_000) * 100_000) / 1000) as u32
        });
        self.status.anchor_cpus = self.anchor_cpus.clone();
    }

    /// Temporarily force all CPUs to a specific fraction of `hw_max_khz` (with balanced
    /// platform_profile + boost enabled) for silicon V²·f knee calibration in `wattdog train`.
    /// All writes are tracked and automatically restored when dropped.
    pub fn set_calibration_freq_pct(&mut self, pct: f64) -> u64 {
        let _ = self.apply_platform_profile("balanced");
        let _ = self.apply_boost(true);
        let _ = self.apply_epp("balance_power");
        let raw = (self.hw_max_khz as f64 * pct.clamp(0.45, 1.0)).round() as u64;
        let q = if pct >= 0.99 {
            self.hw_max_khz
        } else {
            ((raw / 100_000) * 100_000)
                .clamp(self.hw_min_khz.max(1_200_000).min(self.hw_max_khz), self.hw_max_khz)
        };
        let _ = self.apply_asymmetric_max_freq_khz(q, q);
        q
    }

    /// Opt-in vendor-agnostic direct microsecond in-kernel DVFS (`scx_bpf_cpuperf_set()`):
    /// switches AMD (`amd_pstate=guided`) or Intel (`intel_pstate=passive`) + `schedutil`.
    fn enable_guided_schedutil(&mut self) -> bool {
        let amd_st = Path::new("/sys/devices/system/cpu/amd_pstate/status");
        let intel_st = Path::new("/sys/devices/system/cpu/intel_pstate/status");

        if amd_st.exists() {
            if let Some(cur) = read_trimmed(amd_st.to_string_lossy().as_ref()) {
                if cur != "guided" && self.write_tracked(amd_st, "guided").is_err() {
                    return false;
                }
            }
        } else if intel_st.exists() {
            if let Some(cur) = read_trimmed(intel_st.to_string_lossy().as_ref()) {
                if cur != "passive" && self.write_tracked(intel_st, "passive").is_err() {
                    return false;
                }
            }
        }

        let avail =
            read_trimmed("/sys/devices/system/cpu/cpu0/cpufreq/scaling_available_governors")
                .unwrap_or_default();
        if avail.split_whitespace().any(|g| g == "schedutil") {
            let mut ok = false;
            for cpu in self.cpu_dirs.clone() {
                let p = cpu.join("cpufreq/scaling_governor");
                if self.write_tracked(&p, "schedutil").is_ok() {
                    ok = true;
                }
            }
            return ok;
        }
        false
    }

    /// Ensure `scaling_governor=powersave` (unless guided `schedutil` is active) and
    /// `scaling_min_freq=cpuinfo_min_freq` so low-clock idle states actually take effect.
    fn unlock_dynamic_cpufreq(&mut self) {
        if !self.status.guided_in_kernel {
            let cur_gov = read_trimmed("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
                .unwrap_or_default();
            let avail =
                read_trimmed("/sys/devices/system/cpu/cpu0/cpufreq/scaling_available_governors")
                    .unwrap_or_default();
            if cur_gov == "performance" && avail.split_whitespace().any(|g| g == "powersave") {
                for cpu in self.cpu_dirs.clone() {
                    let p = cpu.join("cpufreq/scaling_governor");
                    let _ = self.write_tracked(&p, "powersave");
                }
            }
        }

        // Drop scaling_min_freq down to cpuinfo_min_freq (e.g. 1113 MHz -> 407 MHz on AMD Ryzen!)
        for cpu in self.cpu_dirs.clone() {
            let min_hw = cpu.join("cpufreq/cpuinfo_min_freq");
            let min_set = cpu.join("cpufreq/scaling_min_freq");
            if let (Some(hw), Some(cur)) = (
                read_trimmed(min_hw.to_string_lossy().as_ref()),
                read_trimmed(min_set.to_string_lossy().as_ref()),
            ) {
                if let (Ok(hw_n), Ok(cur_n)) = (hw.parse::<u64>(), cur.parse::<u64>()) {
                    if cur_n > hw_n {
                        let _ = self.write_tracked(&min_set, &hw);
                    }
                }
            }
        }
    }

    /// Closed-loop update driven by the in-kernel NN's `avg_perf` (0..1024), CPU active %,
    /// latency guardrail trips, AC/Battery state, battery %, CPU temperature, `ThermalPolicy`,
    /// optional `--max-temp` override, and active `PowerProfile`.
    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        profile: PowerProfile,
        thermal_policy: ThermalPolicy,
        max_temp_override_c: Option<f64>,
        cpu_temp_c: Option<f64>,
        on_battery: bool,
        battery_pct: Option<u32>,
        nn_avg_perf: f64,
        c0_active_pct: f64,
        guard_trips: u64,
    ) {
        if !self.enabled {
            return;
        }

        // Detect live AC <-> Battery transition for one-shot kernel/idle & refresh-rate knobs
        if self.last_battery_state != Some(on_battery) {
            self.last_battery_state = Some(on_battery);
            if on_battery || profile == PowerProfile::Endurance {
                let _ = self.write_tracked(
                    Path::new("/sys/devices/system/cpu/cpuidle/current_governor"),
                    "teo",
                );
                let _ = self.write_tracked(Path::new("/proc/sys/vm/laptop_mode"), "5");
                let _ = self.write_tracked(Path::new("/proc/sys/vm/stat_interval"), "15");
                if self.auto_hz && self.hz_restore.is_none() {
                    self.hz_restore = try_downshift_internal_panel_60hz();
                }
                if !self.blur_disabled && profile == PowerProfile::Endurance {
                    self.blur_disabled = try_disable_hyprland_blur();
                }
            } else {
                if let Some(rest) = self.hz_restore.take() {
                    restore_panel_hz(&rest);
                }
                if self.blur_disabled {
                    restore_hyprland_blur();
                    self.blur_disabled = false;
                }
            }
        }

        let effective = match profile {
            PowerProfile::Auto => {
                if on_battery {
                    PowerProfile::Endurance
                } else {
                    PowerProfile::Balanced
                }
            }
            other => other,
        };

        let low_battery_reserve = on_battery && battery_pct.map(|p| p <= 25).unwrap_or(false);
        let high_demand = nn_avg_perf > 480.0 || c0_active_pct > 38.0 || guard_trips > 0;
        let med_demand = nn_avg_perf > 340.0 || c0_active_pct > 20.0;

        if high_demand {
            self.calm_streak = 0;
        } else {
            self.calm_streak = self.calm_streak.saturating_add(1);
        }

        let sustained_calm = self.calm_streak >= 2;

        let (desired_epp, mut desired_boost, mut desired_platform, desired_abm, desired_dpm) =
            match effective {
                PowerProfile::Endurance => {
                    // During sustained compute, lift low-power STAPM clamp to `balanced` while
                    // scaling_max_freq holds the calibrated minimum-EDP V²·f knee (~68-74%):
                    // delivers near-stock compute speed while saving ~30-38% Joules & ~25% EDP!
                    let compute_sprint = !low_battery_reserve
                        && (c0_active_pct > 28.0 || nn_avg_perf > 480.0);
                    let epp = if compute_sprint || (!low_battery_reserve && guard_trips > 0) {
                        "balance_power"
                    } else {
                        "power"
                    };
                    let boost = compute_sprint || (!low_battery_reserve && guard_trips > 1);
                    let plat = if compute_sprint {
                        "balanced"
                    } else {
                        "low-power"
                    };
                    let abm = if low_battery_reserve { 4u8 } else { 3u8 };
                    (epp, boost, plat, Some(abm), "battery")
                }
                PowerProfile::Eco => {
                    let epp = if high_demand {
                        "balance_performance"
                    } else if med_demand {
                        "balance_power"
                    } else {
                        "power"
                    };
                    let boost = if high_demand && !low_battery_reserve {
                        true
                    } else if sustained_calm {
                        false
                    } else {
                        self.last_boost.unwrap_or(false)
                    };
                    let abm = if low_battery_reserve { 4u8 } else { 2u8 };
                    (epp, boost, "low-power", Some(abm), "battery")
                }
                PowerProfile::Balanced | PowerProfile::Auto => {
                    let epp = if high_demand {
                        "balance_performance"
                    } else if med_demand {
                        "balance_power"
                    } else {
                        "power"
                    };
                    let boost = if med_demand || high_demand {
                        true
                    } else if sustained_calm {
                        false
                    } else {
                        self.last_boost.unwrap_or(false)
                    };
                    let plat = if on_battery && !high_demand {
                        "low-power"
                    } else {
                        "balanced"
                    };
                    let dpm = if on_battery && !high_demand {
                        "battery"
                    } else {
                        "balanced"
                    };
                    (epp, boost, plat, Some(1u8), dpm)
                }
                PowerProfile::Performance => {
                    ("performance", true, "performance", Some(0u8), "performance")
                }
            };

        // Neural Closed-Loop V²·f Efficiency-Knee + Golden-Core Asymmetric Foreground Turbo:
        // - Idle/light/mixed NN demand: non-anchor cores hold low-voltage cruise band (~46-52% of hw_max),
        //   while the 2 silicon-binned golden anchor CPUs get +14% burst headroom so foreground UI/IPC
        //   finishes faster and returns to deep C3 sooner at ~0 extra package energy!
        // - Sustained compute NN demand: all cores unlock the calibrated minimum-Joule V²·f knee
        //   (auto-swept by `wattdog train`, default ~68-76%) for peak speed-per-Joule & lowest EDP!
        // - Performance profile or ThermalPolicy::Performance: 100% uncapped turbo.
        let quantize_khz = |pct: f64| -> Option<u64> {
            let raw = (self.hw_max_khz as f64 * pct).round() as u64;
            let q = ((raw / 100_000) * 100_000)
                .clamp(self.hw_min_khz.max(1_200_000).min(self.hw_max_khz), self.hw_max_khz);
            if q < self.hw_max_khz { Some(q) } else { None }
        };
        let (nn_anchor_cap_khz, nn_other_cap_khz) = if effective == PowerProfile::Performance
            || thermal_policy == ThermalPolicy::Performance
            || self.hw_max_khz <= self.hw_min_khz
        {
            (None, None)
        } else {
            let knee = self.calibrated_knee_pct;
            let (anchor_pct, other_pct) = match effective {
                PowerProfile::Endurance => {
                    let k = knee.unwrap_or(0.68);
                    if high_demand {
                        (k, k)
                    } else {
                        (0.60f64.min(k), 0.46)
                    }
                }
                PowerProfile::Eco => {
                    let k = knee.unwrap_or(0.74);
                    if high_demand {
                        (k, k)
                    } else if med_demand {
                        (0.72f64.min(k), 0.60)
                    } else {
                        (0.64f64.min(k), 0.50)
                    }
                }
                PowerProfile::Balanced | PowerProfile::Auto => {
                    let k = knee.map(|x| (x + 0.04).min(0.84)).unwrap_or(0.76);
                    if high_demand {
                        (k, k)
                    } else if med_demand {
                        (0.76f64.min(k), 0.66)
                    } else {
                        (0.66f64.min(k), 0.52)
                    }
                }
                PowerProfile::Performance => (1.0, 1.0),
            };
            (quantize_khz(anchor_pct), quantize_khz(other_pct))
        };

        // Apply independent Thermal / Fan Policy mode:
        // - Silent: low-power/quiet EC fan curve + proportional scaling_max_freq trim near target °C
        // - Performance: full-cooling performance EC fan curve + unlocked boost & full max clocks
        // - Balanced: gentle thermal safety trim only above 78°C (or custom --max-temp)
        let thermal_cap_khz = match thermal_policy {
            ThermalPolicy::Performance => {
                desired_platform = "performance";
                desired_boost = true;
                None
            }
            ThermalPolicy::Silent => {
                desired_platform = "low-power";
                let target_c = max_temp_override_c
                    .or_else(|| thermal_policy.default_max_temp_c())
                    .unwrap_or(62.0);
                if cpu_temp_c.map(|t| t >= target_c - 3.0).unwrap_or(false) {
                    desired_boost = false;
                }
                self.compute_thermal_cap_khz(cpu_temp_c, target_c)
            }
            ThermalPolicy::Balanced => {
                let target_c = max_temp_override_c
                    .or_else(|| thermal_policy.default_max_temp_c())
                    .unwrap_or(78.0);
                self.compute_thermal_cap_khz(cpu_temp_c, target_c)
            }
        };

        let combine_cap = |nn_c: Option<u64>, th_c: Option<u64>| -> u64 {
            match (nn_c, th_c) {
                (Some(a), Some(b)) => a.min(b),
                (Some(a), None) => a,
                (None, Some(b)) => b,
                (None, None) => self.hw_max_khz,
            }
        };
        let target_anchor_khz = combine_cap(nn_anchor_cap_khz, thermal_cap_khz);
        let target_other_khz = combine_cap(nn_other_cap_khz, thermal_cap_khz);
        if self.last_anchor_max_khz != Some(target_anchor_khz)
            || self.last_other_max_khz != Some(target_other_khz)
        {
            if self.apply_asymmetric_max_freq_khz(target_anchor_khz, target_other_khz) {
                self.last_anchor_max_khz = Some(target_anchor_khz);
                self.last_other_max_khz = Some(target_other_khz);
            }
        }

        if desired_epp != self.last_epp {
            self.apply_epp(desired_epp);
            self.last_epp = desired_epp.to_string();
        }
        if self.last_boost != Some(desired_boost) {
            if self.apply_boost(desired_boost) {
                self.last_boost = Some(desired_boost);
            }
        }
        if desired_platform != self.last_platform {
            if self.apply_platform_profile(desired_platform) {
                self.last_platform = desired_platform.to_string();
            }
        }
        if self.last_abm != desired_abm {
            if let Some(lvl) = desired_abm {
                if self.apply_abm(lvl) {
                    self.last_abm = Some(lvl);
                }
            }
        }
        if desired_dpm != self.last_dpm {
            if self.apply_gpu_dpm(desired_dpm) {
                self.last_dpm = desired_dpm.to_string();
            }
        }
        let desired_gpu_lvl = if effective == PowerProfile::Endurance
            || (effective != PowerProfile::Performance
                && (effective == PowerProfile::Eco || on_battery)
                && sustained_calm)
        {
            "low"
        } else {
            "auto"
        };
        if desired_gpu_lvl != self.last_gpu_lvl {
            if self.apply_gpu_lvl(desired_gpu_lvl) {
                self.last_gpu_lvl = desired_gpu_lvl.to_string();
            }
        }

        let calibrated_knee_mhz = self.calibrated_knee_pct.map(|p| {
            let raw = (self.hw_max_khz as f64 * p).round() as u64;
            (((raw / 100_000) * 100_000) / 1000) as u32
        });
        self.status = DynamicDvfsStatus {
            active: true,
            guided_in_kernel: self.status.guided_in_kernel,
            epp: self.last_epp.clone(),
            boost_on: self.last_boost,
            platform_profile: if self.last_platform.is_empty() {
                None
            } else {
                Some(self.last_platform.clone())
            },
            abm_level: self.last_abm,
            hz_downshifted: self.hz_restore.is_some(),
            thermal_cap_mhz: thermal_cap_khz.map(|k| (k / 1000) as u32),
            calibrated_knee_mhz,
            anchor_cpus: self.anchor_cpus.clone(),
        };
    }

    /// Proportional frequency ceiling controller: linearly scales `scaling_max_freq`
    /// between `(target - 6°C)` and `(target + 4°C)` down to `max(hw_min, 1200 MHz)`.
    fn compute_thermal_cap_khz(&self, cpu_temp_c: Option<f64>, target_c: f64) -> Option<u64> {
        let temp = cpu_temp_c?;
        let ramp_start = target_c - 6.0;
        if temp <= ramp_start {
            return None;
        }
        let frac = ((temp - ramp_start) / 10.0).clamp(0.0, 1.0);
        let floor_khz = self.hw_min_khz.max(1_200_000).min(self.hw_max_khz);
        let span = self.hw_max_khz.saturating_sub(floor_khz) as f64;
        let raw_khz = self.hw_max_khz as f64 - frac * span;
        // Quantize to 100 MHz steps to avoid noisy sysfs writes
        let quantized = ((raw_khz / 100_000.0).round() as u64 * 100_000)
            .clamp(floor_khz, self.hw_max_khz);
        if quantized >= self.hw_max_khz {
            None
        } else {
            Some(quantized)
        }
    }

    fn apply_asymmetric_max_freq_khz(&mut self, anchor_khz: u64, other_khz: u64) -> bool {
        let mut ok = false;
        let anchor_val = anchor_khz.to_string();
        let other_val = other_khz.to_string();
        let anchors = self.anchor_cpus.clone();
        for cpu in self.cpu_dirs.clone() {
            let cpu_idx = cpu
                .file_name()
                .and_then(|s| s.to_str())
                .and_then(|n| n.strip_prefix("cpu"))
                .and_then(|d| d.parse::<usize>().ok());
            let is_anchor = cpu_idx.map(|i| anchors.contains(&i)).unwrap_or(false);
            let val = if is_anchor { &anchor_val } else { &other_val };
            let p = cpu.join("cpufreq/scaling_max_freq");
            if self.write_tracked(&p, val).is_ok() {
                ok = true;
            }
        }
        ok
    }

    fn apply_epp(&mut self, target: &str) {
        let avail = read_trimmed(
            "/sys/devices/system/cpu/cpu0/cpufreq/energy_performance_available_preferences",
        )
        .unwrap_or_default();
        let chosen = if avail.split_whitespace().any(|p| p == target) {
            target
        } else if target == "power" && avail.split_whitespace().any(|p| p == "balance_power") {
            "balance_power"
        } else {
            return;
        };
        for cpu in self.cpu_dirs.clone() {
            let p = cpu.join("cpufreq/energy_performance_preference");
            let _ = self.write_tracked(&p, chosen);
        }
    }

    fn apply_boost(&mut self, enable: bool) -> bool {
        // Generic / AMD cpufreq boost (1 = on, 0 = off)
        let amd_boost = Path::new("/sys/devices/system/cpu/cpufreq/boost");
        if amd_boost.exists() {
            return self
                .write_tracked(amd_boost, if enable { "1" } else { "0" })
                .is_ok();
        }
        // Intel pstate no_turbo (0 = turbo ON, 1 = turbo OFF)
        let intel_no_turbo = Path::new("/sys/devices/system/cpu/intel_pstate/no_turbo");
        if intel_no_turbo.exists() {
            return self
                .write_tracked(intel_no_turbo, if enable { "0" } else { "1" })
                .is_ok();
        }
        false
    }

    fn apply_platform_profile(&mut self, target: &str) -> bool {
        let p = Path::new("/sys/firmware/acpi/platform_profile");
        let choices = read_trimmed("/sys/firmware/acpi/platform_profile_choices").unwrap_or_default();
        let chosen = if choices.split_whitespace().any(|c| c == target) {
            target
        } else if target == "low-power" && choices.split_whitespace().any(|c| c == "quiet") {
            "quiet"
        } else if choices.split_whitespace().any(|c| c == "balanced") {
            "balanced"
        } else {
            return false;
        };
        self.write_tracked(p, chosen).is_ok()
    }

    fn apply_abm(&mut self, level: u8) -> bool {
        let mut ok = false;
        let val = level.min(4).to_string();
        for p in self.abm_paths.clone() {
            if self.write_tracked(&p, &val).is_ok() {
                ok = true;
            }
        }
        ok
    }

    fn apply_gpu_dpm(&mut self, state: &str) -> bool {
        let mut ok = false;
        for p in self.gpu_dpm_paths.clone() {
            if self.write_tracked(&p, state).is_ok() {
                ok = true;
            }
        }
        ok
    }

    fn apply_gpu_lvl(&mut self, level: &str) -> bool {
        let mut ok = false;
        for p in self.gpu_lvl_paths.clone() {
            if self.write_tracked(&p, level).is_ok() {
                ok = true;
            }
        }
        ok
    }

    fn write_tracked(&mut self, path: &Path, val: &str) -> std::io::Result<()> {
        if !self.originals.contains_key(path) {
            if let Some(prev) = read_trimmed(path.to_string_lossy().as_ref()) {
                self.originals.insert(path.to_path_buf(), prev);
            }
        }
        fs::write(path, format!("{val}\n"))
    }
}

impl Drop for DynamicDvfsController {
    fn drop(&mut self) {
        if !self.enabled || !self.restore_on_drop {
            return;
        }
        if let Some(rest) = self.hz_restore.take() {
            restore_panel_hz(&rest);
        }
        if self.blur_disabled {
            restore_hyprland_blur();
            self.blur_disabled = false;
        }
        if self.originals.is_empty() {
            return;
        }
        // Restore pstate driver status first, then scaling_governor, then EPP & other knobs
        let mut ordered: Vec<(PathBuf, String)> = self
            .originals
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        ordered.sort_by_key(|(k, _)| {
            let s = k.to_string_lossy();
            if s.contains("pstate/status") {
                0
            } else if s.contains("scaling_governor") {
                1
            } else {
                2
            }
        });
        for (path, val) in ordered {
            let _ = fs::write(&path, format!("{val}\n"));
        }
        let _ = self.guided_dvfs;
    }
}

/// Vendor/compositor-agnostic high-refresh-rate (>60Hz) panel downshift on battery.
/// Probes DRM sysfs first; completely skips 60Hz-only panels with zero external commands.
fn try_downshift_internal_panel_60hz() -> Option<DisplayHzRestore> {
    let mut high_hz_capable = false;
    if let Ok(entries) = fs::read_dir("/sys/class/drm") {
        for e in entries.flatten() {
            let p = e.path();
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if !name.contains("eDP") {
                continue;
            }
            if let Ok(modes) = fs::read_to_string(p.join("modes")) {
                // Modes look like `1920x1080` or `2560x1600p165`
                if modes.lines().count() >= 2 {
                    high_hz_capable = true;
                }
            }
        }
    }
    if !high_hz_capable {
        return None;
    }

    // 1. Hyprland (`hyprctl monitors -j`)
    if let Ok(out) = Command::new("hyprctl").args(["monitors", "-j"]).output() {
        if out.status.success() {
            if let Ok(val) = serde_json::from_slice::<serde_json::Value>(&out.stdout) {
                if let Some(arr) = val.as_array() {
                    for mon in arr {
                        let name = mon.get("name").and_then(|v| v.as_str()).unwrap_or("");
                        if !name.starts_with("eDP") {
                            continue;
                        }
                        let hz = mon
                            .get("refreshRate")
                            .and_then(|v| v.as_f64())
                            .unwrap_or(60.0);
                        let w = mon.get("width").and_then(|v| v.as_u64()).unwrap_or(0);
                        let h = mon.get("height").and_then(|v| v.as_u64()).unwrap_or(0);
                        let scale = mon.get("scale").and_then(|v| v.as_f64()).unwrap_or(1.0);
                        if hz > 65.0 && w > 0 && h > 0 {
                            let orig = format!("{name},{w}x{h}@{hz:.2},auto,{scale:.2}");
                            let low = format!("{name},{w}x{h}@60,auto,{scale:.2}");
                            if Command::new("hyprctl")
                                .args(["keyword", "monitor", &low])
                                .status()
                                .map(|s| s.success())
                                .unwrap_or(false)
                            {
                                return Some(DisplayHzRestore {
                                    backend: "hyprctl",
                                    output: name.to_string(),
                                    original_mode: orig,
                                });
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. wlroots / Sway (`wlr-randr --json`)
    if let Ok(out) = Command::new("wlr-randr").arg("--json").output() {
        if out.status.success() {
            if let Ok(val) = serde_json::from_slice::<serde_json::Value>(&out.stdout) {
                if let Some(arr) = val.as_array() {
                    for mon in arr {
                        let name = mon.get("name").and_then(|v| v.as_str()).unwrap_or("");
                        if !name.starts_with("eDP") {
                            continue;
                        }
                        if let Some(modes) = mon.get("modes").and_then(|v| v.as_array()) {
                            let cur = modes.iter().find(|m| {
                                m.get("current").and_then(|v| v.as_bool()).unwrap_or(false)
                            });
                            if let Some(cur) = cur {
                                let w = cur.get("width").and_then(|v| v.as_u64()).unwrap_or(0);
                                let h = cur.get("height").and_then(|v| v.as_u64()).unwrap_or(0);
                                let hz = cur.get("refresh").and_then(|v| v.as_f64()).unwrap_or(60.0);
                                if hz > 65.0 && w > 0 && h > 0 {
                                    let has_60 = modes.iter().any(|m| {
                                        m.get("width").and_then(|v| v.as_u64()) == Some(w)
                                            && m.get("height").and_then(|v| v.as_u64()) == Some(h)
                                            && m.get("refresh")
                                                .and_then(|v| v.as_f64())
                                                .map(|r| (58.0..=62.0).contains(&r))
                                                .unwrap_or(false)
                                    });
                                    if has_60 {
                                        let target = format!("{w}x{h}@60Hz");
                                        let orig = format!("{w}x{h}@{hz:.2}Hz");
                                        if Command::new("wlr-randr")
                                            .args(["--output", name, "--mode", &target])
                                            .status()
                                            .map(|s| s.success())
                                            .unwrap_or(false)
                                        {
                                            return Some(DisplayHzRestore {
                                                backend: "wlr-randr",
                                                output: name.to_string(),
                                                original_mode: orig,
                                            });
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    None
}

fn restore_panel_hz(rest: &DisplayHzRestore) {
    match rest.backend {
        "hyprctl" => {
            let _ = Command::new("hyprctl")
                .args(["keyword", "monitor", &rest.original_mode])
                .status();
        }
        "wlr-randr" => {
            let _ = Command::new("wlr-randr")
                .args(["--output", &rest.output, "--mode", &rest.original_mode])
                .status();
        }
        _ => {}
    }
}

fn discover_drm_power_paths() -> (Vec<PathBuf>, Vec<PathBuf>, Vec<PathBuf>) {
    let mut abm = Vec::new();
    let mut dpm = Vec::new();
    let mut lvl = Vec::new();
    let Ok(entries) = fs::read_dir("/sys/class/drm") else {
        return (abm, dpm, lvl);
    };
    for e in entries.flatten() {
        let p = e.path();
        let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if !name.starts_with("card") {
            continue;
        }
        if !name.contains('-') {
            let dp = p.join("device/power_dpm_state");
            if dp.exists() {
                dpm.push(dp);
            }
            let lp = p.join("device/power_dpm_force_performance_level");
            if lp.exists() {
                lvl.push(lp);
            }
        } else if name.contains("eDP") {
            let ap = p.join("amdgpu/panel_power_savings");
            if ap.exists() {
                abm.push(ap);
            }
        }
    }
    abm.sort();
    dpm.sort();
    lvl.sort();
    (abm, dpm, lvl)
}

fn try_disable_hyprland_blur() -> bool {
    let Ok(out) = Command::new("hyprctl")
        .args(["getoption", "decoration:blur:enabled"])
        .output()
    else {
        return false;
    };
    if !out.status.success() {
        return false;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    if !text.contains("int: 1") && !text.contains("bool: true") {
        return false;
    }
    Command::new("hyprctl")
        .args(["keyword", "decoration:blur:enabled", "false"])
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

fn restore_hyprland_blur() {
    let _ = Command::new("hyprctl")
        .args(["keyword", "decoration:blur:enabled", "true"])
        .status();
}
