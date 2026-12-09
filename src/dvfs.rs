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

use crate::nn::PowerProfile;
use crate::telemetry::read_trimmed;

#[derive(Debug, Clone, Default)]
#[allow(dead_code)]
pub struct DynamicDvfsStatus {
    pub active: bool,
    pub epp: String,
    pub boost_on: Option<bool>,
    pub platform_profile: Option<String>,
    pub abm_level: Option<u8>,
}

pub struct DynamicDvfsController {
    enabled: bool,
    restore_on_drop: bool,
    originals: BTreeMap<PathBuf, String>,
    cpu_dirs: Vec<PathBuf>,
    abm_paths: Vec<PathBuf>,
    gpu_dpm_paths: Vec<PathBuf>,
    last_epp: String,
    last_boost: Option<bool>,
    last_platform: String,
    last_abm: Option<u8>,
    last_dpm: String,
    last_battery_state: Option<bool>,
    calm_streak: u8,
    pub status: DynamicDvfsStatus,
}

impl DynamicDvfsController {
    /// Initialize controller, discover controllable hardware knobs, and snapshot originals.
    /// If `restore_on_drop` is true, all touched sysfs knobs are restored when dropped.
    pub fn new(enabled: bool, restore_on_drop: bool) -> Self {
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

        let (abm_paths, gpu_dpm_paths) = discover_drm_power_paths();

        let mut ctrl = Self {
            enabled,
            restore_on_drop,
            originals: BTreeMap::new(),
            cpu_dirs,
            abm_paths,
            gpu_dpm_paths,
            last_epp: String::new(),
            last_boost: None,
            last_platform: String::new(),
            last_abm: None,
            last_dpm: String::new(),
            last_battery_state: None,
            calm_streak: 0,
            status: DynamicDvfsStatus {
                active: enabled,
                ..Default::default()
            },
        };

        if enabled {
            ctrl.unlock_dynamic_cpufreq();
        }
        ctrl
    }

    /// Ensure `scaling_governor=powersave` and `scaling_min_freq=cpuinfo_min_freq` so
    /// hardware EPP and low-clock idle states actually take effect.
    fn unlock_dynamic_cpufreq(&mut self) {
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
    /// latency guardrail trips, AC/Battery state, battery %, and active `PowerProfile`.
    /// Automatically adapts on live AC <-> Battery transitions and activates ultra-Endurance
    /// reserve mode (ABM level 4) when battery drops below 25%.
    pub fn update(
        &mut self,
        profile: PowerProfile,
        on_battery: bool,
        battery_pct: Option<u32>,
        nn_avg_perf: f64,
        c0_active_pct: f64,
        guard_trips: u64,
    ) {
        if !self.enabled {
            return;
        }

        // Detect live AC <-> Battery transition for one-shot kernel/idle knobs
        if self.last_battery_state != Some(on_battery) {
            self.last_battery_state = Some(on_battery);
            if on_battery || profile == PowerProfile::Endurance {
                let _ = self.write_tracked(
                    Path::new("/sys/devices/system/cpu/cpuidle/current_governor"),
                    "teo",
                );
                let _ = self.write_tracked(Path::new("/proc/sys/vm/laptop_mode"), "5");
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
        let high_demand = nn_avg_perf > 760.0 || c0_active_pct > 55.0 || guard_trips > 0;
        let med_demand = nn_avg_perf > 420.0 || c0_active_pct > 25.0;

        if high_demand {
            self.calm_streak = 0;
        } else {
            self.calm_streak = self.calm_streak.saturating_add(1);
        }

        let sustained_calm = self.calm_streak >= 3;

        let (desired_epp, desired_boost, desired_platform, desired_abm, desired_dpm) =
            match effective {
                PowerProfile::Endurance => {
                    let epp = if !low_battery_reserve && (guard_trips > 0 || c0_active_pct > 75.0) {
                        "balance_power"
                    } else {
                        "power"
                    };
                    let boost = !low_battery_reserve && guard_trips > 2;
                    let abm = if low_battery_reserve { 4u8 } else { 3u8 };
                    (epp, boost, "low-power", Some(abm), "battery")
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
                        self.last_boost.unwrap_or(true)
                    };
                    (epp, boost, "balanced", Some(1u8), "balanced")
                }
                PowerProfile::Performance => {
                    ("performance", true, "performance", Some(0u8), "performance")
                }
            };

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

        self.status = DynamicDvfsStatus {
            active: true,
            epp: self.last_epp.clone(),
            boost_on: self.last_boost,
            platform_profile: if self.last_platform.is_empty() {
                None
            } else {
                Some(self.last_platform.clone())
            },
            abm_level: self.last_abm,
        };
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
        if !self.enabled || !self.restore_on_drop || self.originals.is_empty() {
            return;
        }
        // Restore scaling_governor first so EPP restores cleanly if returning to `performance`
        let mut ordered: Vec<(PathBuf, String)> = self
            .originals
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        ordered.sort_by_key(|(k, _)| {
            if k.to_string_lossy().contains("scaling_governor") {
                0
            } else {
                1
            }
        });
        for (path, val) in ordered {
            let _ = fs::write(&path, format!("{val}\n"));
        }
    }
}

fn discover_drm_power_paths() -> (Vec<PathBuf>, Vec<PathBuf>) {
    let mut abm = Vec::new();
    let mut dpm = Vec::new();
    let Ok(entries) = fs::read_dir("/sys/class/drm") else {
        return (abm, dpm);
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
        } else if name.contains("eDP") {
            let ap = p.join("amdgpu/panel_power_savings");
            if ap.exists() {
                abm.push(ap);
            }
        }
    }
    abm.sort();
    dpm.sort();
    (abm, dpm)
}
