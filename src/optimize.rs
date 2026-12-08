//! Hardware sysfs power auditor, safe optimizer (with HID input protection),
//! atomic snapshot/rollback, and systemd/udev persistent rule exporter.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use crate::telemetry::read_trimmed;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum TweakCategory {
    Cpu,
    Pcie,
    Usb,
    Audio,
    Kernel,
    Storage,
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
    if let Ok(home) = std::env::var("HOME") {
        PathBuf::from(home).join(".config/wattdog/sysfs_snapshot.json")
    } else {
        PathBuf::from("/tmp/wattdog_sysfs_snapshot.json")
    }
}

/// Audit all hardware power-saving knobs on this Linux machine.
pub fn audit_hardware() -> Vec<HardwareTweak> {
    let mut tweaks = Vec::new();

    // 1. CPU scaling governor + EPP (avoid locking laptop to `performance` when on battery/idle)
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
                note: "Unlocks hardware EPP & dynamic frequency scaling without capping boost".into(),
            });
        }
    }

    // 2. PCIe ASPM policy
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
            note: "Allows PCIe links to enter L1/L1ss so SoC can reach deep package C-states".into(),
        });
    }

    // 3. Kernel NMI watchdog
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

    // 4. VM dirty writeback interval
    let wb_path = PathBuf::from("/proc/sys/vm/dirty_writeback_centisecs");
    if let Some(cur) = read_trimmed(wb_path.to_string_lossy().as_ref()) {
        let cur_num = cur.parse::<u64>().unwrap_or(500);
        tweaks.push(HardwareTweak {
            id: "vm-dirty-writeback".into(),
            category: TweakCategory::Kernel,
            label: "VM dirty writeback interval (cs)".into(),
            path: wb_path,
            is_optimal: cur_num >= 1500,
            current: cur,
            target: "1500".into(),
            safe: true,
            note: "Batches disk flushes (15s vs 5s) to cut NVMe & CPU wakeups".into(),
        });
    }

    // 5. Audio codec powersave (snd_hda_intel)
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

    // 6. PCI runtime PM (non-host-bridge devices)
    if let Ok(entries) = fs::read_dir("/sys/bus/pci/devices") {
        let mut pci_paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        pci_paths.sort();
        for dev in pci_paths {
            let ctrl_path = dev.join("power/control");
            let Some(cur) = read_trimmed(ctrl_path.to_string_lossy().as_ref()) else {
                continue;
            };
            // Skip PCI bridges (class 0x06xxxx) as they can be sensitive on some chipsets
            let class = read_trimmed(dev.join("class").to_string_lossy().as_ref())
                .unwrap_or_default();
            if class.starts_with("0x06") {
                continue;
            }
            let addr = dev
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("pci")
                .to_string();
            let driver = fs::read_link(dev.join("driver"))
                .ok()
                .and_then(|p| p.file_name().map(|n| n.to_string_lossy().to_string()))
                .unwrap_or_else(|| class.clone());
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

    // 7. USB autosuspend — strictly skips HID input devices (mice, keyboards, touchpads!)
    if let Ok(entries) = fs::read_dir("/sys/bus/usb/devices") {
        let mut usb_paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        usb_paths.sort();
        for dev in usb_paths {
            let Some(name) = dev.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            // Only top-level USB devices (skip interfaces containing ':')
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

    // 8. SATA link power management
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

/// Apply all safe, non-optimal hardware tweaks after snapshotting original values.
/// Returns `(applied_count, skipped_or_err_messages)`.
pub fn apply_safe_tweaks(snapshot_path: &Path) -> Result<(usize, Vec<String>)> {
    let tweaks = audit_hardware();
    let mut snapshot = if snapshot_path.exists() {
        serde_json::from_str::<TweakSnapshot>(&fs::read_to_string(snapshot_path)?)
            .unwrap_or(TweakSnapshot {
                values: BTreeMap::new(),
            })
    } else {
        TweakSnapshot {
            values: BTreeMap::new(),
        }
    };

    let mut applied = 0usize;
    let mut notes = Vec::new();

    for tw in tweaks {
        if !tw.safe || tw.is_optimal {
            continue;
        }

        // Special case: CPU governor applies across all online CPUs + sets balanced EPP
        if tw.id == "cpu-governor" {
            let mut ok_any = false;
            if let Ok(entries) = fs::read_dir("/sys/devices/system/cpu") {
                for e in entries.flatten() {
                    let name = e.file_name().to_string_lossy().to_string();
                    if !name.starts_with("cpu") || !name[3..].chars().all(|c| c.is_ascii_digit()) {
                        continue;
                    }
                    let gov_path = e.path().join("cpufreq/scaling_governor");
                    if let Some(prev) = read_trimmed(gov_path.to_string_lossy().as_ref()) {
                        snapshot
                            .values
                            .entry(gov_path.to_string_lossy().to_string())
                            .or_insert(prev);
                        if fs::write(&gov_path, format!("{}\n", tw.target)).is_ok() {
                            ok_any = true;
                        }
                    }
                    let epp_path = e.path().join("cpufreq/energy_performance_preference");
                    if let Some(avail) = read_trimmed(
                        e.path()
                            .join("cpufreq/energy_performance_available_preferences")
                            .to_string_lossy()
                            .as_ref(),
                    ) {
                        let desired_epp = if avail.contains("balance_power") {
                            Some("balance_power")
                        } else if avail.contains("balance_performance") {
                            Some("balance_performance")
                        } else {
                            None
                        };
                        if let Some(epp_val) = desired_epp {
                            if let Some(prev) = read_trimmed(epp_path.to_string_lossy().as_ref()) {
                                snapshot
                                    .values
                                    .entry(epp_path.to_string_lossy().to_string())
                                    .or_insert(prev);
                            }
                            let _ = fs::write(&epp_path, format!("{epp_val}\n"));
                        }
                    }
                }
            }
            if ok_any {
                applied += 1;
            } else {
                notes.push(format!("{}: permission denied (need sudo)", tw.id));
            }
            continue;
        }

        let key = tw.path.to_string_lossy().to_string();
        snapshot.values.entry(key).or_insert(tw.current.clone());
        match fs::write(&tw.path, format!("{}\n", tw.target)) {
            Ok(_) => applied += 1,
            Err(e) => notes.push(format!("{}: {e}", tw.id)),
        }
    }

    if let Some(parent) = snapshot_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    fs::write(snapshot_path, serde_json::to_string_pretty(&snapshot)?)
        .with_context(|| format!("saving sysfs snapshot to {}", snapshot_path.display()))?;

    Ok((applied, notes))
}

/// Restore all sysfs knobs from a previously saved snapshot.
pub fn restore_snapshot(snapshot_path: &Path) -> Result<(usize, Vec<String>)> {
    let text = fs::read_to_string(snapshot_path)
        .with_context(|| format!("no snapshot found at {}", snapshot_path.display()))?;
    let snap: TweakSnapshot = serde_json::from_str(&text)?;

    let mut restored = 0usize;
    let mut errs = Vec::new();
    for (path, val) in snap.values {
        match fs::write(&path, format!("{val}\n")) {
            Ok(_) => restored += 1,
            Err(e) => errs.push(format!("{path}: {e}")),
        }
    }
    Ok((restored, errs))
}

/// Generate zero-daemon persistent systemd unit + udev rules for verified safe tweaks.
pub fn generate_systemd_export() -> String {
    let tweaks = audit_hardware();
    let mut udev = String::from("# /etc/udev/rules.d/99-wattdog.rules\n# Generated by wattdog (HID input devices excluded)\n");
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

    let service = r#"
# /etc/systemd/system/wattdog-tune.service
[Unit]
Description=Wattdog one-shot safe hardware power tuning
After=multi-user.target

[Service]
Type=oneshot
ExecStart=/usr/local/bin/wattdog optimize --apply
RemainAfterExit=yes

[Install]
WantedBy=multi-user.target
"#;
    format!("{udev}{service}")
}

fn parse_bracketed(raw: &str) -> Option<String> {
    let s = raw.find('[')?;
    let e = raw[s + 1..].find(']')?;
    Some(raw[s + 1..s + 1 + e].to_string())
}

fn usb_device_is_hid(dev: &Path) -> bool {
    // Check if device class itself is HID (03) or any interface subdirectory has bInterfaceClass == "03"
    if read_trimmed(dev.join("bDeviceClass").to_string_lossy().as_ref()).as_deref() == Some("03") {
        return true;
    }
    if let Ok(entries) = fs::read_dir(dev) {
        for e in entries.flatten() {
            let p = e.path();
            if p.is_dir() {
                if read_trimmed(p.join("bInterfaceClass").to_string_lossy().as_ref()).as_deref()
                    == Some("03")
                {
                    return true;
                }
            }
        }
    }
    false
}
