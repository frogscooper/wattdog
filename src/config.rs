//! Optional persistent configuration (`~/.config/wattdog/config.json`),
//! per-app kernel policy auto-matching (exempt vs quarantine), and automatic
//! game/media/compiler boost detection.

use anyhow::{Context, Result};
use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use crate::nn::PowerProfile;
use crate::scheduler::{PidPolicy, WattdogScheduler};
use crate::telemetry::resolve_config_dir;

/// Thermal / Fan policy mode independent of CPU scheduling profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum ThermalPolicy {
    /// Balanced: full clocks up to 78°C, gentle frequency trim only if running hot.
    Balanced,
    /// Silent / Cool-Lap: targets ~62°C (or --max-temp), smoothly trims max MHz & uses low-power EC so fans stay near 0 RPM.
    Silent,
    /// Performance Fan: never artificially caps max MHz, unlocks full turbo + performance EC fan curve for sustained max TDP.
    Performance,
}

impl ThermalPolicy {
    pub fn label(self) -> &'static str {
        match self {
            Self::Balanced => "THERM:BAL",
            Self::Silent => "FAN:SILENT",
            Self::Performance => "FAN:PERF",
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::Balanced => Self::Silent,
            Self::Silent => Self::Performance,
            Self::Performance => Self::Balanced,
        }
    }

    /// Default temperature ceiling in °C before proportional frequency trimming kicks in.
    pub fn default_max_temp_c(self) -> Option<f64> {
        match self {
            Self::Silent => Some(62.0),
            Self::Balanced => Some(78.0),
            Self::Performance => None, // never artificially cap clocks
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WattdogConfig {
    #[serde(default = "default_profile")]
    pub profile: PowerProfile,
    #[serde(default = "default_thermal")]
    pub thermal_policy: ThermalPolicy,
    #[serde(default)]
    pub max_temp_c: Option<f64>,
    #[serde(default = "default_lat_budget")]
    pub lat_budget_us: u64,
    #[serde(default)]
    pub guided_dvfs: bool,
    #[serde(default = "default_true")]
    pub auto_hz: bool,
    #[serde(default = "default_true")]
    pub auto_boost_heavy_apps: bool,
    #[serde(default = "default_exempt_apps")]
    pub exempt_apps: Vec<String>,
    #[serde(default = "default_quarantine_apps")]
    pub quarantine_apps: Vec<String>,
    #[serde(default = "default_heavy_boost_apps")]
    pub heavy_boost_apps: Vec<String>,
}

fn default_profile() -> PowerProfile {
    PowerProfile::Auto
}
fn default_thermal() -> ThermalPolicy {
    ThermalPolicy::Balanced
}
fn default_lat_budget() -> u64 {
    2000
}
fn default_true() -> bool {
    true
}

fn default_exempt_apps() -> Vec<String> {
    vec![
        "mpv",
        "obs",
        "steam",
        "gamescope",
        "wine",
        "proton",
        "blender",
        "ffmpeg",
        "Hyprland",
        "sway",
        "kwin_wayland",
        "gnome-shell",
        "pipewire",
        "pipewire-pulse",
    ]
    .into_iter()
    .map(String::from)
    .collect()
}

fn default_quarantine_apps() -> Vec<String> {
    vec![
        "discord",
        "slack",
        "teams",
        "spotify",
        "telegram",
        "element",
        "signal-desktop",
    ]
    .into_iter()
    .map(String::from)
    .collect()
}

fn default_heavy_boost_apps() -> Vec<String> {
    vec![
        "gamescope",
        "wine64-preloader",
        "wineserver",
        "proton",
        "blender",
        "ffmpeg",
        "rustc",
        "cc1plus",
        "clang",
        "kdenlive",
        "obs",
    ]
    .into_iter()
    .map(String::from)
    .collect()
}

impl Default for WattdogConfig {
    fn default() -> Self {
        Self {
            profile: default_profile(),
            thermal_policy: default_thermal(),
            max_temp_c: None,
            lat_budget_us: default_lat_budget(),
            guided_dvfs: false,
            auto_hz: true,
            auto_boost_heavy_apps: true,
            exempt_apps: default_exempt_apps(),
            quarantine_apps: default_quarantine_apps(),
            heavy_boost_apps: default_heavy_boost_apps(),
        }
    }
}

pub fn default_config_path() -> PathBuf {
    resolve_config_dir().join("config.json")
}

impl WattdogConfig {
    pub fn load_or_default(path: &Path) -> Self {
        if path.exists() {
            if let Ok(text) = fs::read_to_string(path) {
                if let Ok(cfg) = serde_json::from_str::<Self>(&text) {
                    return cfg;
                }
            }
        }
        Self::default()
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let json = serde_json::to_string_pretty(self)?;
        fs::write(path, json).with_context(|| format!("writing config to {}", path.display()))
    }
}

/// Default timer coalescing slack applied to quarantined/demoted noisy background apps
/// (25 ms lets Linux's timer wheel align Electron/chat/telemetry wakeups into shared bursts
/// so sleeping CPU cores stay uninterrupted in deep C3/C6).
pub const QUARANTINE_TIMER_SLACK_NS: u64 = 25_000_000;

/// Coalesce timers across every thread of `pid` by writing `/proc/<pid>/task/<tid>/timerslack_ns`.
/// Returns how many threads were updated (gracefully returns 0 if permissions/procfs unavailable).
pub fn set_process_timerslack_ns(pid: u32, slack_ns: u64) -> usize {
    let val = slack_ns.to_string();
    let mut updated = 0usize;
    let task_dir = format!("/proc/{pid}/task");
    if let Ok(entries) = fs::read_dir(&task_dir) {
        for e in entries.flatten() {
            let p = e.path().join("timerslack_ns");
            if fs::write(&p, &val).is_ok() {
                updated += 1;
            }
        }
    }
    if updated == 0 && fs::write(format!("/proc/{pid}/timerslack_ns"), &val).is_ok() {
        updated = 1;
    }
    updated
}

/// Restore every thread of `pid` back to the Linux kernel's default 50 µs timer slack (`0` resets).
pub fn restore_process_timerslack(pid: u32) -> usize {
    set_process_timerslack_ns(pid, 0)
}

/// Lightweight `/proc/<pid>/comm` matcher that syncs user `exempt_apps` & `quarantine_apps`
/// into the kernel `pid_policy_map`, applies reversible timer-slack coalescing to quarantined
/// noisy pollers, and detects active heavy games/builds.
pub struct AppPolicySync {
    exempt_lower: Vec<String>,
    quarantine_lower: Vec<String>,
    heavy_lower: Vec<String>,
    auto_boost: bool,
    applied: HashMap<u32, PidPolicy>,
    coalesced_pids: HashSet<u32>,
    pub heavy_app_active: Option<String>,
}

impl AppPolicySync {
    pub fn new(cfg: &WattdogConfig) -> Self {
        Self {
            exempt_lower: cfg.exempt_apps.iter().map(|s| s.to_lowercase()).collect(),
            quarantine_lower: cfg
                .quarantine_apps
                .iter()
                .map(|s| s.to_lowercase())
                .collect(),
            heavy_lower: cfg
                .heavy_boost_apps
                .iter()
                .map(|s| s.to_lowercase())
                .collect(),
            auto_boost: cfg.auto_boost_heavy_apps,
            applied: HashMap::new(),
            coalesced_pids: HashSet::new(),
            heavy_app_active: None,
        }
    }

    #[allow(dead_code)]
    pub fn coalesced_count(&self) -> usize {
        self.coalesced_pids.len()
    }

    /// Scan `/proc/*/comm` (~0.3ms), update `pid_policy_map` for newly matched/exited PIDs,
    /// and return `Some(app_name)` if an auto-boost game/compiler/media app is running.
    pub fn sync(&mut self, sched: Option<&mut WattdogScheduler<'_>>) -> Option<String> {
        let Ok(entries) = fs::read_dir("/proc") else {
            return None;
        };

        let mut seen_pids = HashSet::new();
        let mut desired: HashMap<u32, PidPolicy> = HashMap::new();
        let mut active_heavy: Option<String> = None;

        for e in entries.flatten() {
            let Some(pid) = e
                .file_name()
                .to_str()
                .and_then(|s| s.parse::<u32>().ok())
            else {
                continue;
            };
            let Ok(comm_raw) = fs::read_to_string(e.path().join("comm")) else {
                continue;
            };
            let comm = comm_raw.trim();
            if comm.is_empty() {
                continue;
            }
            let lower = comm.to_lowercase();
            seen_pids.insert(pid);

            if self.auto_boost
                && active_heavy.is_none()
                && self.heavy_lower.iter().any(|p| lower.starts_with(p))
            {
                active_heavy = Some(comm.to_string());
            }

            if self.exempt_lower.iter().any(|p| lower.starts_with(p)) {
                desired.insert(pid, PidPolicy::Exempt);
            } else if self.quarantine_lower.iter().any(|p| lower.starts_with(p)) {
                desired.insert(pid, PidPolicy::Quarantine);
            }
        }

        if let Some(s) = sched {
            // Remove exited or no-longer-matching PIDs from kernel map & restore timer slack
            let stale: Vec<u32> = self
                .applied
                .keys()
                .copied()
                .filter(|pid| !seen_pids.contains(pid) || !desired.contains_key(pid))
                .collect();
            for pid in stale {
                let _ = s.set_pid_policy(pid, PidPolicy::Normal);
                self.applied.remove(&pid);
                if self.coalesced_pids.remove(&pid) && seen_pids.contains(&pid) {
                    let _ = restore_process_timerslack(pid);
                }
            }
            // Push new/changed policies and coalesce timers on quarantined background apps
            for (pid, pol) in desired {
                if self.applied.get(&pid) != Some(&pol) {
                    if s.set_pid_policy(pid, pol).is_ok() {
                        self.applied.insert(pid, pol);
                    }
                    if pol == PidPolicy::Quarantine {
                        if set_process_timerslack_ns(pid, QUARANTINE_TIMER_SLACK_NS) > 0 {
                            self.coalesced_pids.insert(pid);
                        }
                    } else if self.coalesced_pids.remove(&pid) {
                        let _ = restore_process_timerslack(pid);
                    }
                }
            }
        }

        self.heavy_app_active = active_heavy.clone();
        active_heavy
    }
}

impl Drop for AppPolicySync {
    fn drop(&mut self) {
        for pid in self.coalesced_pids.drain() {
            let _ = restore_process_timerslack(pid);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timerslack_roundtrip_on_current_process() {
        let pid = std::process::id();
        let before = fs::read_to_string(format!("/proc/{pid}/timerslack_ns"))
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok());
        let Some(orig) = before else {
            return; // skip cleanly on systems without procfs timerslack_ns
        };
        let n = set_process_timerslack_ns(pid, QUARANTINE_TIMER_SLACK_NS);
        assert!(n >= 1, "expected at least 1 thread updated");
        let after = fs::read_to_string(format!("/proc/{pid}/timerslack_ns"))
            .unwrap()
            .trim()
            .parse::<u64>()
            .unwrap();
        assert_eq!(after, QUARANTINE_TIMER_SLACK_NS);
        let _ = set_process_timerslack_ns(pid, orig);
        let restored = fs::read_to_string(format!("/proc/{pid}/timerslack_ns"))
            .unwrap()
            .trim()
            .parse::<u64>()
            .unwrap();
        assert_eq!(restored, orig);
    }
}
