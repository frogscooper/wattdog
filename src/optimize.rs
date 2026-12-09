//! Hardware sysfs & radio power auditor, HID-safe optimizer (Balanced & Endurance modes),
//! covering CPU governor/min-freq/EPP/boost, cpuidle `teo`, ACPI `platform_profile`,
//! AMD GPU DPM & Panel ABM, Wi-Fi power save, PCIe ASPM, PCI runtime PM, USB autosuspend,
//! HD Audio, VM laptop_mode/writeback, and SATA ALPM, with atomic snapshot/rollback and
//! persistent systemd/udev export.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::telemetry::{read_trimmed, resolve_config_dir};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptimizeMode {
    /// Balanced savings: preserves full peak turbo boost while eliminating idle/bus waste.
    Balanced,
    /// Maximum battery hours: disables turbo spikes, sets EPP=power, EC=low-power,
    /// GPU=battery, Panel ABM=3, Wi-Fi PS=on, min-freq=hw_min, cpuidle=teo, laptop_mode=5.
    Endurance,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum TweakCategory {
    Cpu,
    Platform,
    Gpu,
    Display,
    Wifi,
    Bluetooth,
    Pcie,
    Usb,
    Audio,
    Kernel,
    Storage,
}

impl TweakCategory {
    pub fn tag(self) -> &'static str {
        match self {
            Self::Cpu => "CPU",
            Self::Platform => "ACPI",
            Self::Gpu => "GPU",
            Self::Display => "DISP",
            Self::Wifi => "WIFI",
            Self::Bluetooth => "BT",
            Self::Pcie => "PCIe",
            Self::Usb => "USB",
            Self::Audio => "AUDIO",
            Self::Kernel => "KERN",
            Self::Storage => "DISK",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareTweak {
    pub id: String,
    pub category: TweakCategory,
    pub label: String,
    pub path: PathBuf,
    pub current: String,
    pub target: String,
    pub is_optimal: bool,
    pub safe: bool,
    pub note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TweakSnapshot {
    pub values: BTreeMap<String, String>,
}

pub fn default_snapshot_path() -> PathBuf {
    resolve_config_dir().join("sysfs_snapshot.json")
}

/// Audit all hardware power-saving knobs in Balanced mode (backwards-compatible default).
pub fn audit_hardware() -> Vec<HardwareTweak> {
    audit_hardware_for_mode(OptimizeMode::Balanced)
}

/// Audit all hardware power-saving knobs for the requested optimization mode.
pub fn audit_hardware_for_mode(mode: OptimizeMode) -> Vec<HardwareTweak> {
    let endurance = mode == OptimizeMode::Endurance;
    let mut tweaks = Vec::new();

    // 1. CPU scaling governor
    if let Some(avail) =
        read_trimmed("/sys/devices/system/cpu/cpu0/cpufreq/scaling_available_governors")
    {
        if avail.split_whitespace().any(|g| g == "powersave") {
            let cur = read_trimmed("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
                .unwrap_or_default();
            tweaks.push(HardwareTweak {
                id: "cpu-governor".into(),
                category: TweakCategory::Cpu,
                label: "CPU scaling governor (all cores)".into(),
                path: PathBuf::from("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
                is_optimal: cur == "powersave" || cur == "schedutil",
                current: cur,
                target: "powersave".into(),
                safe: true,
                note: "Unlocks hardware EPP & dynamic frequency scaling without capping boost"
                    .into(),
            });
        }
    }

    // 2. CPU Scaling Min Frequency (on amd-pstate-epp, often pinned to ~1113 MHz instead of 407 MHz!)
    if let (Some(cur_s), Some(hw_min_s)) = (
        read_trimmed("/sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq"),
        read_trimmed("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_min_freq"),
    ) {
        if let (Ok(cur), Ok(hw_min)) = (cur_s.parse::<u64>(), hw_min_s.parse::<u64>()) {
            if hw_min > 0 && cur > hw_min + 50_000 {
                tweaks.push(HardwareTweak {
                    id: "cpu-min-freq".into(),
                    category: TweakCategory::Cpu,
                    label: "CPU min frequency floor (all cores)".into(),
                    path: PathBuf::from("/sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq"),
                    is_optimal: cur <= hw_min + 50_000,
                    current: format!("{} MHz", cur / 1000),
                    target: format!("{} MHz", hw_min / 1000),
                    safe: true,
                    note: "Unlocks lowest hardware P-state (~400 MHz) for lower idle/light voltage"
                        .into(),
                });
            } else {
                tweaks.push(HardwareTweak {
                    id: "cpu-min-freq".into(),
                    category: TweakCategory::Cpu,
                    label: "CPU min frequency floor (all cores)".into(),
                    path: PathBuf::from("/sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq"),
                    is_optimal: true,
                    current: format!("{} MHz", cur / 1000),
                    target: format!("{} MHz", hw_min / 1000),
                    safe: true,
                    note: "Lowest hardware idle frequency floor already active".into(),
                });
            }
        }
    }

    // 3. CPU Energy Performance Preference (EPP) — audited independently of governor!
    if let (Some(cur), Some(avail)) = (
        read_trimmed("/sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference"),
        read_trimmed(
            "/sys/devices/system/cpu/cpu0/cpufreq/energy_performance_available_preferences",
        ),
    ) {
        let gov = read_trimmed("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
            .unwrap_or_default();
        let can_powersave =
            read_trimmed("/sys/devices/system/cpu/cpu0/cpufreq/scaling_available_governors")
                .map(|g| g.split_whitespace().any(|x| x == "powersave"))
                .unwrap_or(false);
        let desired = if endurance {
            if avail.split_whitespace().any(|p| p == "power")
                || (gov == "performance" && can_powersave)
            {
                Some("power")
            } else if avail.split_whitespace().any(|p| p == "balance_power") {
                Some("balance_power")
            } else {
                None
            }
        } else if avail.split_whitespace().any(|p| p == "balance_power")
            || (gov == "performance" && can_powersave)
        {
            Some("balance_power")
        } else if avail.split_whitespace().any(|p| p == "balance_performance") {
            Some("balance_performance")
        } else {
            None
        };

        if let Some(target) = desired {
            let is_opt = if endurance {
                cur == "power"
            } else {
                matches!(
                    cur.as_str(),
                    "balance_power" | "power" | "balance_performance"
                )
            };
            tweaks.push(HardwareTweak {
                id: "cpu-epp".into(),
                category: TweakCategory::Cpu,
                label: "CPU Energy-Performance Preference (EPP)".into(),
                path: PathBuf::from(
                    "/sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference",
                ),
                is_optimal: is_opt,
                current: cur,
                target: target.into(),
                safe: true,
                note: if endurance {
                    "Biases hardware CPPC/HWP firmly toward minimum voltage & maximum battery hours"
                        .into()
                } else {
                    "Guides hardware CPPC/HWP P-state ramp rate without sacrificing peak boost"
                        .into()
                },
            });
        }
    }

    // 4. CPU Turbo Boost (AMD cpufreq/boost or Intel intel_pstate/no_turbo) — Endurance mode lever!
    let amd_boost = PathBuf::from("/sys/devices/system/cpu/cpufreq/boost");
    let intel_no_turbo = PathBuf::from("/sys/devices/system/cpu/intel_pstate/no_turbo");
    if let Some(cur) = read_trimmed(amd_boost.to_string_lossy().as_ref()) {
        let boost_on = cur == "1";
        tweaks.push(HardwareTweak {
            id: "cpu-boost".into(),
            category: TweakCategory::Cpu,
            label: "CPU turbo boost (eliminates 1.4V spikes)".into(),
            path: amd_boost,
            is_optimal: if endurance { !boost_on } else { true },
            current: if boost_on { "on".into() } else { "off".into() },
            target: if endurance { "off".into() } else { "on".into() },
            safe: true,
            note: "Disabling turbo in Endurance cuts 3-8W voltage spikes while keeping base clocks snappy"
                .into(),
        });
    } else if let Some(cur) = read_trimmed(intel_no_turbo.to_string_lossy().as_ref()) {
        let boost_on = cur == "0";
        tweaks.push(HardwareTweak {
            id: "cpu-boost-intel".into(),
            category: TweakCategory::Cpu,
            label: "Intel turbo boost (eliminates high-V spikes)".into(),
            path: intel_no_turbo,
            is_optimal: if endurance { !boost_on } else { true },
            current: if boost_on { "on".into() } else { "off".into() },
            target: if endurance { "off".into() } else { "on".into() },
            safe: true,
            note: "Disabling turbo in Endurance cuts high-voltage spikes for hours of extra battery"
                .into(),
        });
    }

    // 5. CPUIDLE Governor (`menu` -> `teo` Timer Events Oriented)
    let idle_gov_path = PathBuf::from("/sys/devices/system/cpu/cpuidle/current_governor");
    if let (Some(cur), Some(avail)) = (
        read_trimmed(idle_gov_path.to_string_lossy().as_ref()),
        read_trimmed("/sys/devices/system/cpu/cpuidle/available_governors"),
    ) {
        if avail.split_whitespace().any(|g| g == "teo") {
            tweaks.push(HardwareTweak {
                id: "cpuidle-governor".into(),
                category: TweakCategory::Cpu,
                label: "CPU idle C-state governor".into(),
                path: idle_gov_path,
                is_optimal: cur == "teo",
                current: cur,
                target: "teo".into(),
                safe: true,
                note: "Timer Events Oriented governor enters deep C3/C6 faster on tickless laptops"
                    .into(),
            });
        }
    }

    // 6. ACPI platform profile (ThinkPad, Framework, Dell, Lenovo, HP, ASUS)
    let plat_path = PathBuf::from("/sys/firmware/acpi/platform_profile");
    if let (Some(cur), Some(choices)) = (
        read_trimmed(plat_path.to_string_lossy().as_ref()),
        read_trimmed("/sys/firmware/acpi/platform_profile_choices"),
    ) {
        let desired = if endurance {
            if choices.split_whitespace().any(|c| c == "low-power") {
                Some("low-power")
            } else if choices.split_whitespace().any(|c| c == "quiet") {
                Some("quiet")
            } else if choices.split_whitespace().any(|c| c == "balanced") {
                Some("balanced")
            } else {
                None
            }
        } else if choices.split_whitespace().any(|c| c == "balanced") {
            Some("balanced")
        } else {
            None
        };
        if let Some(target) = desired {
            let is_opt = if endurance {
                cur == "low-power" || cur == "quiet"
            } else {
                cur == "balanced" || cur == "low-power" || cur == "quiet"
            };
            tweaks.push(HardwareTweak {
                id: "acpi-platform-profile".into(),
                category: TweakCategory::Platform,
                label: "ACPI firmware platform profile".into(),
                path: plat_path,
                is_optimal: is_opt,
                current: cur,
                target: target.into(),
                safe: true,
                note: if endurance {
                    "Drops EC STAPM/PPT power envelope & keeps chassis fan at 0 RPM".into()
                } else {
                    "Sets EC thermal/power envelope to balanced instead of max-fan performance"
                        .into()
                },
            });
        }
    }

    // 7. AMD GPU DPM & Panel Power Savings (ABM — huge display backlight savings!)
    if let Ok(entries) = fs::read_dir("/sys/class/drm") {
        let mut items: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        items.sort();
        for item in items {
            let Some(name) = item.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if !name.starts_with("card") {
                continue;
            }
            if !name.contains('-') {
                let dpm_state = item.join("device/power_dpm_state");
                if let Some(cur) = read_trimmed(dpm_state.to_string_lossy().as_ref()) {
                    let target = if endurance { "battery" } else { "balanced" };
                    let is_opt = if endurance {
                        cur == "battery"
                    } else {
                        cur == "balanced" || cur == "battery"
                    };
                    tweaks.push(HardwareTweak {
                        id: format!("gpu-dpm-state-{name}"),
                        category: TweakCategory::Gpu,
                        label: format!("GPU DPM power state ({name})"),
                        path: dpm_state,
                        is_optimal: is_opt,
                        current: cur,
                        target: target.into(),
                        safe: true,
                        note: "Lowers GPU clock/voltage table and enables deep display-off idle"
                            .into(),
                    });
                }
                let dpm_lvl = item.join("device/power_dpm_force_performance_level");
                if let Some(cur) = read_trimmed(dpm_lvl.to_string_lossy().as_ref()) {
                    let target = if endurance { "low" } else { "auto" };
                    let is_opt = if endurance {
                        cur == "low"
                    } else {
                        cur == "auto" || cur == "low"
                    };
                    tweaks.push(HardwareTweak {
                        id: format!("gpu-dpm-level-{name}"),
                        category: TweakCategory::Gpu,
                        label: format!("GPU DPM performance level ({name})"),
                        path: dpm_lvl,
                        is_optimal: is_opt,
                        current: cur,
                        target: target.into(),
                        safe: true,
                        note: if endurance {
                            "Locks GPU SCLK/MCLK/FCLK/SOCCLK to lowest idle floor (saves 1-2.5W)"
                                .into()
                        } else {
                            "Prevents GPU from being pinned at high clock/voltage levels".into()
                        },
                    });
                }

                // Intel i915 iGPU boost frequency cap in Endurance mode (vendor-agnostic)
                let i915_boost = item.join("gt_boost_freq_mhz");
                let i915_rp1 = item.join("gt_RP1_freq_mhz");
                if endurance {
                    if let (Some(cur_s), Some(rp1_s)) = (
                        read_trimmed(i915_boost.to_string_lossy().as_ref()),
                        read_trimmed(i915_rp1.to_string_lossy().as_ref()),
                    ) {
                        if let (Ok(cur_n), Ok(rp1_n)) = (cur_s.parse::<u64>(), rp1_s.parse::<u64>()) {
                            if rp1_n > 0 {
                                tweaks.push(HardwareTweak {
                                    id: format!("gpu-i915-boost-{name}"),
                                    category: TweakCategory::Gpu,
                                    label: format!("Intel iGPU boost freq cap ({name})"),
                                    path: i915_boost,
                                    is_optimal: cur_n <= rp1_n,
                                    current: format!("{cur_n} MHz"),
                                    target: format!("{rp1_n} MHz"),
                                    safe: true,
                                    note: "Caps Intel iGPU idle boost spikes to efficient RP1 frequency"
                                        .into(),
                                });
                            }
                        }
                    }
                }
            } else if name.contains("eDP") {
                let abm_path = item.join("amdgpu/panel_power_savings");
                if let Some(cur) = read_trimmed(abm_path.to_string_lossy().as_ref()) {
                    let cur_lvl = cur.parse::<u8>().unwrap_or(0);
                    let target_lvl: u8 = if endurance { 3 } else { 2 };
                    tweaks.push(HardwareTweak {
                        id: format!("display-abm-{name}"),
                        category: TweakCategory::Display,
                        label: format!("Panel Adaptive Backlight ABM ({name})"),
                        path: abm_path,
                        is_optimal: cur_lvl >= target_lvl,
                        current: format!("level {cur_lvl}"),
                        target: format!("level {target_lvl}"),
                        safe: true,
                        note: "AMD ABM trims 0.8-1.8W display backlight power with minimal visual change"
                            .into(),
                    });
                }
            }
        }
    }

    // 8. Wi-Fi Radio Power Save (`iw dev <iface> set power_save on`) — saves ~0.8-1.5W!
    if let Ok(entries) = fs::read_dir("/sys/class/net") {
        let mut ifaces: Vec<String> = entries
            .flatten()
            .filter(|e| e.path().join("wireless").exists())
            .filter_map(|e| e.file_name().to_str().map(|s| s.to_string()))
            .collect();
        ifaces.sort();
        for iface in ifaces {
            if let Some(cur) = query_wifi_power_save(&iface) {
                tweaks.push(HardwareTweak {
                    id: format!("wifi-ps-{iface}"),
                    category: TweakCategory::Wifi,
                    label: format!("Wi-Fi radio power_save ({iface})"),
                    path: PathBuf::from(format!("iw:{iface}")),
                    is_optimal: cur == "on",
                    current: cur,
                    target: "on".into(),
                    safe: true,
                    note: "Allows Wi-Fi radio to sleep between beacons (saves ~0.8-1.5W idle)"
                        .into(),
                });
            }
        }
    }

    // 8b. Idle Bluetooth radio soft-block across ALL bluetooth rfkill nodes (ONLY when 0 devices connected!)
    if endurance {
        let bt_nodes = detect_all_bluetooth_rfkills();
        if !bt_nodes.is_empty() {
            let all_blocked = bt_nodes.iter().all(|(_, _, blocked)| *blocked);
            let has_connected = bluetooth_has_connected_devices();
            let names: Vec<&str> = bt_nodes.iter().map(|(_, n, _)| n.as_str()).collect();
            let primary_path = bt_nodes[0].0.clone();
            tweaks.push(HardwareTweak {
                id: "bt-idle-all".into(),
                category: TweakCategory::Bluetooth,
                label: format!("Idle Bluetooth radio ({})", names.join("+")),
                path: primary_path,
                is_optimal: all_blocked || has_connected,
                current: if all_blocked {
                    "off".into()
                } else if has_connected {
                    "in-use".into()
                } else {
                    "on (idle)".into()
                },
                target: if has_connected {
                    "on".into()
                } else {
                    "off".into()
                },
                safe: !has_connected,
                note: if has_connected {
                    "Active Bluetooth device connected — protected from power-off".into()
                } else {
                    "Soft-blocks all idle Bluetooth rfkill switches when 0 devices connected (~0.3-0.6W)"
                        .into()
                },
            });
        }
    }

    // 9. PCIe ASPM policy
    let aspm_path = PathBuf::from("/sys/module/pcie_aspm/parameters/policy");
    if let Some(raw) = read_trimmed(aspm_path.to_string_lossy().as_ref()) {
        let cur = parse_bracketed(&raw).unwrap_or_else(|| raw.clone());
        let preferred = if raw.contains("powersupersave") {
            "powersupersave"
        } else {
            "powersave"
        };
        tweaks.push(HardwareTweak {
            id: "pcie-aspm".into(),
            category: TweakCategory::Pcie,
            label: "PCIe Active State Power Management (ASPM)".into(),
            path: aspm_path,
            is_optimal: cur == "powersave" || cur == "powersupersave",
            current: cur,
            target: preferred.into(),
            safe: true,
            note: "Allows PCIe links to enter L1/L1ss so SoC can reach deep package C-states"
                .into(),
        });
    }

    // 10. Kernel NMI & softlockup watchdogs + VM stat_interval (massive idle IRQ reduction!)
    let nmi_path = PathBuf::from("/proc/sys/kernel/nmi_watchdog");
    if let Some(cur) = read_trimmed(nmi_path.to_string_lossy().as_ref()) {
        tweaks.push(HardwareTweak {
            id: "nmi-watchdog".into(),
            category: TweakCategory::Kernel,
            label: "Kernel NMI watchdog".into(),
            path: nmi_path,
            is_optimal: cur == "0",
            current: cur,
            target: "0".into(),
            safe: true,
            note: "Stops periodic NMI hardware counter interrupts across every core".into(),
        });
    }

    if endurance {
        let wd_path = PathBuf::from("/proc/sys/kernel/watchdog");
        if let Some(cur) = read_trimmed(wd_path.to_string_lossy().as_ref()) {
            tweaks.push(HardwareTweak {
                id: "softlockup-watchdog".into(),
                category: TweakCategory::Kernel,
                label: "Kernel softlockup watchdog timer".into(),
                path: wd_path,
                is_optimal: cur == "0",
                current: cur,
                target: "0".into(),
                safe: true,
                note: "Stops periodic per-CPU softlockup timer wakeups in deep idle".into(),
            });
        }
    }

    let stat_iv = PathBuf::from("/proc/sys/vm/stat_interval");
    if let Some(cur) = read_trimmed(stat_iv.to_string_lossy().as_ref()) {
        let cur_num = cur.parse::<u64>().unwrap_or(1);
        let target_num = if endurance { 15 } else { 10 };
        tweaks.push(HardwareTweak {
            id: "vm-stat-interval".into(),
            category: TweakCategory::Kernel,
            label: "VM per-CPU stat sync interval (sec)".into(),
            path: stat_iv,
            is_optimal: cur_num >= target_num,
            current: cur,
            target: target_num.to_string(),
            safe: true,
            note: "Cuts 1 Hz per-CPU vmstat timer wakeups by 10-15x across all cores".into(),
        });
    }

    // 11. VM laptop_mode + dirty writeback & expire intervals
    let lm_path = PathBuf::from("/proc/sys/vm/laptop_mode");
    if let Some(cur) = read_trimmed(lm_path.to_string_lossy().as_ref()) {
        let cur_num = cur.parse::<u64>().unwrap_or(0);
        tweaks.push(HardwareTweak {
            id: "vm-laptop-mode".into(),
            category: TweakCategory::Kernel,
            label: "VM laptop_mode disk write coalescing".into(),
            path: lm_path,
            is_optimal: cur_num >= 5,
            current: cur,
            target: "5".into(),
            safe: true,
            note: "Coalesces storage writes so NVMe stays in deep APST sleep (PS3/PS4)".into(),
        });
    }

    let wb_path = PathBuf::from("/proc/sys/vm/dirty_writeback_centisecs");
    if let Some(cur) = read_trimmed(wb_path.to_string_lossy().as_ref()) {
        let cur_num = cur.parse::<u64>().unwrap_or(500);
        let target_num = if endurance { 3000 } else { 1500 };
        tweaks.push(HardwareTweak {
            id: "vm-dirty-writeback".into(),
            category: TweakCategory::Kernel,
            label: "VM dirty writeback interval (cs)".into(),
            path: wb_path,
            is_optimal: cur_num >= target_num,
            current: cur,
            target: target_num.to_string(),
            safe: true,
            note: "Batches background disk flushes to cut NVMe & CPU wakeups".into(),
        });
    }

    let exp_path = PathBuf::from("/proc/sys/vm/dirty_expire_centisecs");
    if let Some(cur) = read_trimmed(exp_path.to_string_lossy().as_ref()) {
        let cur_num = cur.parse::<u64>().unwrap_or(3000);
        tweaks.push(HardwareTweak {
            id: "vm-dirty-expire".into(),
            category: TweakCategory::Kernel,
            label: "VM dirty page expire (cs)".into(),
            path: exp_path,
            is_optimal: cur_num >= 6000,
            current: cur,
            target: "6000".into(),
            safe: true,
            note: "Allows dirty pages to coalesce longer before waking storage".into(),
        });
    }

    // 12. Audio codec powersave (snd_hda_intel)
    let hda_path = PathBuf::from("/sys/module/snd_hda_intel/parameters/power_save");
    if let Some(cur) = read_trimmed(hda_path.to_string_lossy().as_ref()) {
        let cur_num = cur.parse::<i64>().unwrap_or(0);
        tweaks.push(HardwareTweak {
            id: "audio-hda-powersave".into(),
            category: TweakCategory::Audio,
            label: "HD Audio codec power_save (sec)".into(),
            path: hda_path,
            is_optimal: cur_num > 0,
            current: cur,
            target: "1".into(),
            safe: true,
            note: "Powers down audio DSP 1s after playback ends".into(),
        });
    }

    let hda_ctrl = PathBuf::from("/sys/module/snd_hda_intel/parameters/power_save_controller");
    if let Some(cur) = read_trimmed(hda_ctrl.to_string_lossy().as_ref()) {
        tweaks.push(HardwareTweak {
            id: "audio-hda-controller".into(),
            category: TweakCategory::Audio,
            label: "HD Audio controller power_save".into(),
            path: hda_ctrl,
            is_optimal: cur.eq_ignore_ascii_case("Y") || cur == "1",
            current: cur,
            target: "Y".into(),
            safe: true,
            note: "Allows the HD Audio PCIe controller to enter low-power D3 when silent".into(),
        });
    }

    // 13. PCI runtime PM (skips host/ISA bridges 0x0600/0x0601, INCLUDES pcieport root ports 0x0604!)
    if let Ok(entries) = fs::read_dir("/sys/bus/pci/devices") {
        let mut pci_paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        pci_paths.sort();
        for dev in pci_paths {
            let ctrl_path = dev.join("power/control");
            let Some(cur) = read_trimmed(ctrl_path.to_string_lossy().as_ref()) else {
                continue;
            };
            let class =
                read_trimmed(dev.join("class").to_string_lossy().as_ref()).unwrap_or_default();
            let driver = fs::read_link(dev.join("driver"))
                .ok()
                .and_then(|p| p.file_name().map(|n| n.to_string_lossy().to_string()))
                .unwrap_or_else(|| class.clone());
            // Skip non-pcieport bridges (host bridge 0x0600, ISA bridge 0x0601, etc.)
            if class.starts_with("0x06") && driver != "pcieport" {
                continue;
            }
            let addr = dev
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("pci")
                .to_string();
            tweaks.push(HardwareTweak {
                id: format!("pci-pm-{addr}"),
                category: TweakCategory::Pcie,
                label: format!("PCI runtime PM {addr} ({driver})"),
                path: ctrl_path,
                is_optimal: cur == "auto",
                current: cur,
                target: "auto".into(),
                safe: true,
                note: "Allows idle PCIe function to enter D3hot/D3cold".into(),
            });
        }
    }

    // 14. USB autosuspend — strictly skips HID input devices (mice, keyboards, touchpads!)
    if let Ok(entries) = fs::read_dir("/sys/bus/usb/devices") {
        let mut usb_paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        usb_paths.sort();
        for dev in usb_paths {
            let Some(name) = dev.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if name.contains(':') {
                continue;
            }
            let ctrl_path = dev.join("power/control");
            let Some(cur) = read_trimmed(ctrl_path.to_string_lossy().as_ref()) else {
                continue;
            };
            let is_hid = usb_device_is_hid(&dev);
            let prod = read_trimmed(dev.join("product").to_string_lossy().as_ref())
                .unwrap_or_else(|| format!("USB {name}"));
            tweaks.push(HardwareTweak {
                id: format!("usb-pm-{name}"),
                category: TweakCategory::Usb,
                label: format!("USB autosuspend {name} ({prod})"),
                path: ctrl_path,
                is_optimal: cur == "auto" || is_hid,
                current: cur,
                target: if is_hid { "on".into() } else { "auto".into() },
                safe: !is_hid,
                note: if is_hid {
                    "HID input device protected (never autosuspended to avoid mouse/kb lag)".into()
                } else {
                    "Suspends idle USB device to save bus & root-hub wakeups".into()
                },
            });
        }
    }

    // 15. SATA link power management
    if let Ok(entries) = fs::read_dir("/sys/class/scsi_host") {
        for e in entries.flatten() {
            let p = e.path().join("link_power_management_policy");
            if let Some(cur) = read_trimmed(p.to_string_lossy().as_ref()) {
                let host = e.file_name().to_string_lossy().to_string();
                tweaks.push(HardwareTweak {
                    id: format!("sata-alpm-{host}"),
                    category: TweakCategory::Storage,
                    label: format!("SATA ALPM ({host})"),
                    path: p,
                    is_optimal: cur == "med_power_with_dipm" || cur == "min_power",
                    current: cur,
                    target: "med_power_with_dipm".into(),
                    safe: true,
                    note: "Enables SATA link sleep with Device Initiated Power Management".into(),
                });
            }
        }
    }

    tweaks
}

fn query_wifi_power_save(iface: &str) -> Option<String> {
    let out = Command::new("iw")
        .args(["dev", iface, "get", "power_save"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    for line in text.lines() {
        if let Some(rest) = line.trim().strip_prefix("Power save:") {
            return Some(rest.trim().to_lowercase());
        }
    }
    None
}

fn set_wifi_power_save(iface: &str, state: &str) -> Result<(), String> {
    let out = Command::new("iw")
        .args(["dev", iface, "set", "power_save", state])
        .output()
        .map_err(|e| format!("iw {iface}: {e}"))?;
    if out.status.success() {
        Ok(())
    } else {
        let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
        Err(format!("iw {iface}: {err}"))
    }
}

/// Discover ALL Bluetooth rfkill soft-block paths (platform switch + HCI controller),
/// vendor-agnostic across ThinkPad, Dell, ASUS, Intel, Qualcomm, Realtek, MediaTek.
fn detect_all_bluetooth_rfkills() -> Vec<(PathBuf, String, bool)> {
    let mut out = Vec::new();
    let Ok(entries) = fs::read_dir("/sys/class/rfkill") else {
        return out;
    };
    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    paths.sort();
    for p in paths {
        if read_trimmed(p.join("type").to_string_lossy().as_ref()).as_deref() != Some("bluetooth") {
            continue;
        }
        let soft_path = p.join("soft");
        let Some(soft_val) = read_trimmed(soft_path.to_string_lossy().as_ref()) else {
            continue;
        };
        let hard_val = read_trimmed(p.join("hard").to_string_lossy().as_ref()).unwrap_or_default();
        let name = read_trimmed(p.join("name").to_string_lossy().as_ref())
            .unwrap_or_else(|| p.file_name().unwrap_or_default().to_string_lossy().to_string());
        let is_blocked = soft_val == "1" || hard_val == "1";
        out.push((soft_path, name, is_blocked));
    }
    out
}

/// Returns true if ANY Bluetooth device is actively connected (checks kernel sysfs ACL links first,
/// then falls back to `bluetoothctl devices Connected`).
fn bluetooth_has_connected_devices() -> bool {
    if let Ok(entries) = fs::read_dir("/sys/class/bluetooth") {
        for e in entries.flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            // Active ACL/SCO/LE links show up as `hci0:256`, `hci0:3585`, etc.
            if name.contains(':') {
                return true;
            }
        }
    }
    if let Ok(out) = Command::new("bluetoothctl")
        .args(["devices", "Connected"])
        .output()
    {
        if out.status.success() {
            let text = String::from_utf8_lossy(&out.stdout);
            if text.lines().any(|l| l.trim_start().starts_with("Device ")) {
                return true;
            }
        }
    }
    false
}

fn load_or_empty_snapshot(snapshot_path: &Path) -> TweakSnapshot {
    if snapshot_path.exists() {
        if let Ok(text) = fs::read_to_string(snapshot_path) {
            if let Ok(snap) = serde_json::from_str::<TweakSnapshot>(&text) {
                return snap;
            }
        }
    }
    TweakSnapshot {
        values: BTreeMap::new(),
    }
}

fn save_snapshot(snapshot_path: &Path, snapshot: &TweakSnapshot) -> Result<()> {
    if let Some(parent) = snapshot_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    fs::write(snapshot_path, serde_json::to_string_pretty(snapshot)?)
        .with_context(|| format!("saving sysfs snapshot to {}", snapshot_path.display()))
}

fn apply_one_internal(tw: &HardwareTweak, snapshot: &mut TweakSnapshot) -> Result<(), String> {
    if tw.id == "cpu-governor" {
        return write_all_cpus_cpufreq("scaling_governor", &tw.target, snapshot);
    }
    if tw.id == "cpu-min-freq" {
        return write_all_cpus_min_freq(snapshot);
    }
    if tw.id == "cpu-epp" {
        let cur_gov = read_trimmed("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
            .unwrap_or_default();
        if cur_gov == "performance" {
            let _ = write_all_cpus_cpufreq("scaling_governor", "powersave", snapshot);
        }
        return write_all_cpus_cpufreq("energy_performance_preference", &tw.target, snapshot);
    }
    if tw.id == "cpu-boost" {
        let key = tw.path.to_string_lossy().to_string();
        let prev = read_trimmed(&key).unwrap_or_else(|| "1".into());
        snapshot.values.entry(key).or_insert(prev);
        let raw = if tw.target == "on" { "1" } else { "0" };
        return fs::write(&tw.path, format!("{raw}\n")).map_err(|e| format!("{}: {e}", tw.id));
    }
    if tw.id == "cpu-boost-intel" {
        let key = tw.path.to_string_lossy().to_string();
        let prev = read_trimmed(&key).unwrap_or_else(|| "0".into());
        snapshot.values.entry(key).or_insert(prev);
        let raw = if tw.target == "on" { "0" } else { "1" };
        return fs::write(&tw.path, format!("{raw}\n")).map_err(|e| format!("{}: {e}", tw.id));
    }
    if tw.id.starts_with("gpu-i915-boost-") {
        let key = tw.path.to_string_lossy().to_string();
        let prev = read_trimmed(&key).unwrap_or_default();
        let raw = tw.target.trim_end_matches(" MHz").trim();
        return match fs::write(&tw.path, format!("{raw}\n")) {
            Ok(()) => {
                if !prev.is_empty() {
                    snapshot.values.entry(key).or_insert(prev);
                }
                Ok(())
            }
            Err(e) => Err(format!("{}: {e}", tw.id)),
        };
    }
    if tw.id.starts_with("display-abm-") {
        let key = tw.path.to_string_lossy().to_string();
        let prev = read_trimmed(&key).unwrap_or_else(|| "0".into());
        snapshot.values.entry(key).or_insert(prev);
        let lvl = tw
            .target
            .strip_prefix("level ")
            .unwrap_or(&tw.target)
            .trim();
        return fs::write(&tw.path, format!("{lvl}\n")).map_err(|e| format!("{}: {e}", tw.id));
    }
    if let Some(iface) = tw.id.strip_prefix("wifi-ps-") {
        let key = format!("iw:{iface}");
        snapshot.values.entry(key).or_insert(tw.current.clone());
        return set_wifi_power_save(iface, &tw.target);
    }
    if tw.id == "bt-idle-all" || tw.id.starts_with("bt-idle-") {
        let nodes = detect_all_bluetooth_rfkills();
        let raw = if tw.target == "off" { "1" } else { "0" };
        let mut ok_any = false;
        let mut last_err = String::new();
        for (p, _, _) in nodes {
            let key = p.to_string_lossy().to_string();
            let prev = read_trimmed(&key).unwrap_or_else(|| "0".into());
            match fs::write(&p, format!("{raw}\n")) {
                Ok(()) => {
                    snapshot.values.entry(key).or_insert(prev);
                    ok_any = true;
                }
                Err(e) => last_err = format!("{}: {e}", tw.id),
            }
        }
        return if ok_any { Ok(()) } else { Err(last_err) };
    }

    let key = tw.path.to_string_lossy().to_string();
    match fs::write(&tw.path, format!("{}\n", tw.target)) {
        Ok(()) => {
            snapshot.values.entry(key).or_insert(tw.current.clone());
            Ok(())
        }
        Err(e) => {
            if tw.id == "pcie-aspm" && e.raw_os_error() == Some(libc::EPERM) {
                Err("pcie-aspm: BIOS-locked at runtime (unlock at boot via kernel cmdline `pcie_aspm.policy=powersupersave`)".into())
            } else {
                Err(format!("{}: {e}", tw.id))
            }
        }
    }
}

fn write_all_cpus_cpufreq(
    file: &str,
    target: &str,
    snapshot: &mut TweakSnapshot,
) -> Result<(), String> {
    let mut ok_any = false;
    if let Ok(entries) = fs::read_dir("/sys/devices/system/cpu") {
        for e in entries.flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            if !name.starts_with("cpu") || !name[3..].chars().all(|c| c.is_ascii_digit()) {
                continue;
            }
            let p = e.path().join("cpufreq").join(file);
            if let Some(prev) = read_trimmed(p.to_string_lossy().as_ref()) {
                snapshot
                    .values
                    .entry(p.to_string_lossy().to_string())
                    .or_insert(prev);
                if fs::write(&p, format!("{target}\n")).is_ok() {
                    ok_any = true;
                }
            }
        }
    }
    if ok_any {
        Ok(())
    } else {
        Err(format!("{file}: permission denied (need sudo)"))
    }
}

fn write_all_cpus_min_freq(snapshot: &mut TweakSnapshot) -> Result<(), String> {
    let mut ok_any = false;
    if let Ok(entries) = fs::read_dir("/sys/devices/system/cpu") {
        for e in entries.flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            if !name.starts_with("cpu") || !name[3..].chars().all(|c| c.is_ascii_digit()) {
                continue;
            }
            let hw_p = e.path().join("cpufreq/cpuinfo_min_freq");
            let set_p = e.path().join("cpufreq/scaling_min_freq");
            if let (Some(hw_min), Some(prev)) = (
                read_trimmed(hw_p.to_string_lossy().as_ref()),
                read_trimmed(set_p.to_string_lossy().as_ref()),
            ) {
                snapshot
                    .values
                    .entry(set_p.to_string_lossy().to_string())
                    .or_insert(prev);
                if fs::write(&set_p, format!("{hw_min}\n")).is_ok() {
                    ok_any = true;
                }
            }
        }
    }
    if ok_any {
        Ok(())
    } else {
        Err("scaling_min_freq: permission denied (need sudo)".into())
    }
}

/// Apply a single selected safe tweak after recording its original value in the snapshot.
pub fn apply_single_tweak(tw: &HardwareTweak, snapshot_path: &Path) -> Result<()> {
    if !tw.safe {
        anyhow::bail!("refusing to apply protected HID device tweak ({})", tw.label);
    }
    let mut snapshot = load_or_empty_snapshot(snapshot_path);
    apply_one_internal(tw, &mut snapshot).map_err(|e| anyhow::anyhow!(e))?;
    save_snapshot(snapshot_path, &snapshot)?;
    Ok(())
}

/// Apply all safe, non-optimal hardware tweaks in Balanced mode.
pub fn apply_safe_tweaks(snapshot_path: &Path) -> Result<(usize, Vec<String>)> {
    apply_safe_tweaks_for_mode(snapshot_path, OptimizeMode::Balanced)
}

/// Apply all safe, non-optimal hardware tweaks for the given mode (Balanced or Endurance).
pub fn apply_safe_tweaks_for_mode(
    snapshot_path: &Path,
    mode: OptimizeMode,
) -> Result<(usize, Vec<String>)> {
    let tweaks = audit_hardware_for_mode(mode);
    let mut snapshot = load_or_empty_snapshot(snapshot_path);

    let mut applied = 0usize;
    let mut notes = Vec::new();

    for tw in tweaks {
        if !tw.safe || tw.is_optimal {
            continue;
        }
        match apply_one_internal(&tw, &mut snapshot) {
            Ok(()) => applied += 1,
            Err(msg) => notes.push(msg),
        }
    }

    save_snapshot(snapshot_path, &snapshot)?;
    Ok((applied, notes))
}

/// Offline secondary SMT sibling threads (e.g. half the logical CPUs on any SMT/HT machine)
/// to cut kernel per-CPU timer, RCU, and TLB shootdown interrupts by ~50% in ultra-idle mode.
/// Snapshots every offlined CPU so `optimize --restore` brings them all cleanly back online.
pub fn park_smt_siblings(snapshot_path: &Path) -> Result<usize> {
    use crate::telemetry::{detect_cpu_topology, detect_online_cpus};
    let nr = detect_online_cpus();
    let topo = detect_cpu_topology(nr);
    let mut snapshot = load_or_empty_snapshot(snapshot_path);
    let mut parked = 0usize;

    for t in topo {
        // Offline only the higher-numbered sibling of each SMT pair (never CPU 0!)
        if t.smt_sibling >= 0 && t.cpu > t.smt_sibling as usize && t.cpu > 0 {
            let p = PathBuf::from(format!("/sys/devices/system/cpu/cpu{}/online", t.cpu));
            if let Some(prev) = read_trimmed(p.to_string_lossy().as_ref()) {
                if prev == "1" && fs::write(&p, "0\n").is_ok() {
                    snapshot
                        .values
                        .entry(p.to_string_lossy().to_string())
                        .or_insert("1".into());
                    parked += 1;
                }
            }
        }
    }
    save_snapshot(snapshot_path, &snapshot)?;
    Ok(parked)
}

/// Inspect `/proc/cmdline` and runtime state for vendor-agnostic boot-time power tips.
pub fn boot_cmdline_tips() -> Vec<String> {
    let mut tips = Vec::new();
    let cmdline = fs::read_to_string("/proc/cmdline").unwrap_or_default();

    if let Some(raw) = read_trimmed("/sys/module/pcie_aspm/parameters/policy") {
        let cur = parse_bracketed(&raw).unwrap_or(raw);
        if cur != "powersave" && cur != "powersupersave" && !cmdline.contains("pcie_aspm.policy=") {
            tips.push(
                "Add `pcie_aspm.policy=powersupersave` to kernel cmdline (unlocks BIOS-locked PCIe L1ss deep package C-states, ~0.5-1.5W idle)".into(),
            );
        }
    }
    if Path::new("/sys/module/nvme_core/parameters/default_ps_max_latency_us").exists()
        && !cmdline.contains("nvme_core.default_ps_max_latency_us=")
    {
        if let Some(cur) = read_trimmed("/sys/module/nvme_core/parameters/default_ps_max_latency_us")
        {
            if cur.parse::<u64>().unwrap_or(0) == 0 {
                tips.push(
                    "Add `nvme_core.default_ps_max_latency_us=100000` to enable NVMe APST sleep (~0.5-1W idle)".into(),
                );
            }
        }
    }
    if Path::new("/sys/class/drm/card0/device/vendor").exists()
        || Path::new("/sys/class/drm/card1/device/vendor").exists()
    {
        if !cmdline.contains("rcu_nocbs=") {
            tips.push(
                "Optional ultra-idle: add `rcu_nocbs=all` to offload RCU callbacks off sleeping cores".into(),
            );
        }
    }
    tips
}

/// Restore all sysfs & Wi-Fi knobs from a previously saved snapshot.
pub fn restore_snapshot(snapshot_path: &Path) -> Result<(usize, Vec<String>)> {
    let text = fs::read_to_string(snapshot_path)
        .with_context(|| format!("no snapshot found at {}", snapshot_path.display()))?;
    let snap: TweakSnapshot = serde_json::from_str(&text)?;

    let mut ordered: Vec<(String, String)> = snap.values.into_iter().collect();
    ordered.sort_by_key(|(k, _)| if k.contains("scaling_governor") { 0 } else { 1 });

    let mut restored = 0usize;
    let mut errs = Vec::new();
    for (path, val) in ordered {
        if let Some(iface) = path.strip_prefix("iw:") {
            match set_wifi_power_save(iface, &val) {
                Ok(_) => restored += 1,
                Err(e) => errs.push(e),
            }
            continue;
        }
        match fs::write(&path, format!("{val}\n")) {
            Ok(_) => restored += 1,
            Err(e) => errs.push(format!("{path}: {e}")),
        }
    }
    Ok((restored, errs))
}

/// Generate zero-daemon persistent systemd unit + udev rules for verified safe tweaks,
/// optionally including a `wattdog-sched.service` for the in-kernel sched_ext NN.
pub fn generate_systemd_export(with_sched: bool, endurance: bool) -> String {
    let exe_path = std::env::current_exe()
        .ok()
        .and_then(|p| p.to_str().map(|s| s.to_string()))
        .filter(|s| !s.contains("/target/debug/") && !s.contains("/target/release/"))
        .unwrap_or_else(|| "/usr/local/bin/wattdog".into());

    let tweaks = audit_hardware();
    let mut udev = String::from(
        "# /etc/udev/rules.d/99-wattdog.rules\n# Generated by wattdog (HID input devices excluded)\n",
    );
    for tw in &tweaks {
        if !tw.safe {
            continue;
        }
        if let Some(addr) = tw.id.strip_prefix("pci-pm-") {
            udev.push_str(&format!(
                "ACTION==\"add\", SUBSYSTEM==\"pci\", KERNEL==\"{addr}\", ATTR{{power/control}}=\"auto\"\n"
            ));
        } else if let Some(usb) = tw.id.strip_prefix("usb-pm-") {
            udev.push_str(&format!(
                "ACTION==\"add\", SUBSYSTEM==\"usb\", KERNEL==\"{usb}\", ATTR{{power/control}}=\"auto\"\n"
            ));
        }
    }

    let opt_flag = if endurance { " --endurance" } else { "" };
    let prof_flag = if endurance { "endurance" } else { "auto" };

    let tune_service = format!(
        r#"
# /etc/systemd/system/wattdog-tune.service
[Unit]
Description=Wattdog one-shot safe hardware power tuning
After=multi-user.target

[Service]
Type=oneshot
ExecStart={exe_path} optimize --apply{opt_flag}
RemainAfterExit=yes

[Install]
WantedBy=multi-user.target
"#
    );

    let sched_service = if with_sched {
        format!(
            r#"
# /etc/systemd/system/wattdog-sched.service
[Unit]
Description=Wattdog in-kernel sched_ext neural network scheduler
After=multi-user.target

[Service]
Type=simple
ExecStart={exe_path} run --profile {prof_flag}
Restart=on-failure
RestartSec=3
AmbientCapabilities=CAP_BPF CAP_SYS_ADMIN CAP_PERFMON
CapabilityBoundingSet=CAP_BPF CAP_SYS_ADMIN CAP_PERFMON

[Install]
WantedBy=multi-user.target
"#
        )
    } else {
        String::new()
    };

    format!("{udev}{tune_service}{sched_service}")
}

fn parse_bracketed(raw: &str) -> Option<String> {
    let s = raw.find('[')?;
    let e = raw[s + 1..].find(']')?;
    Some(raw[s + 1..s + 1 + e].to_string())
}

fn usb_device_is_hid(dev: &Path) -> bool {
    if read_trimmed(dev.join("bDeviceClass").to_string_lossy().as_ref()).as_deref() == Some("03") {
        return true;
    }
    if let Ok(entries) = fs::read_dir(dev) {
        for e in entries.flatten() {
            let p = e.path();
            if p.is_dir()
                && read_trimmed(p.join("bInterfaceClass").to_string_lossy().as_ref()).as_deref()
                    == Some("03")
            {
                return true;
            }
        }
    }
    false
}
