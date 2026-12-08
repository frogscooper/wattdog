//! Hardware sysfs power auditor, HID-safe optimizer (CPU governor/EPP, ACPI platform_profile,
//! AMD GPU DPM, PCIe ASPM, PCI runtime PM, USB autosuspend, HD Audio, VM writeback, SATA ALPM),
//! atomic snapshot/rollback, single-knob apply, and systemd/udev persistent exporter.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use crate::telemetry::{read_trimmed, resolve_config_dir};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum TweakCategory {
    Cpu,
    Platform,
    Gpu,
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

/// Audit all hardware power-saving knobs on this Linux machine.
pub fn audit_hardware() -> Vec<HardwareTweak> {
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
                note: "Unlocks hardware EPP & dynamic frequency scaling without capping boost".into(),
            });
        }
    }

    // 2. CPU Energy Performance Preference (EPP) — audited independently of governor!
    // Note: on amd-pstate-epp / intel_pstate, while governor == "performance", the kernel
    // temporarily reports only "performance" in available preferences until switched to "powersave".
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
        let target = if avail.split_whitespace().any(|p| p == "balance_power")
            || (gov == "performance" && can_powersave)
        {
            Some("balance_power")
        } else if avail.split_whitespace().any(|p| p == "balance_performance") {
            Some("balance_performance")
        } else {
            None
        };
        if let Some(target) = target {
            let is_opt = matches!(
                cur.as_str(),
                "balance_power" | "power" | "balance_performance"
            );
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
                note: "Guides hardware CPPC/HWP P-state ramp rate without sacrificing peak boost"
                    .into(),
            });
        }
    }

    // 3. ACPI platform profile (ThinkPad, Framework, Dell, Lenovo, HP, ASUS)
    let plat_path = PathBuf::from("/sys/firmware/acpi/platform_profile");
    if let (Some(cur), Some(choices)) = (
        read_trimmed(plat_path.to_string_lossy().as_ref()),
        read_trimmed("/sys/firmware/acpi/platform_profile_choices"),
    ) {
        if choices.split_whitespace().any(|c| c == "balanced") {
            tweaks.push(HardwareTweak {
                id: "acpi-platform-profile".into(),
                category: TweakCategory::Platform,
                label: "ACPI firmware platform profile".into(),
                path: plat_path,
                is_optimal: cur == "balanced" || cur == "low-power" || cur == "quiet",
                current: cur,
                target: "balanced".into(),
                safe: true,
                note: "Sets EC thermal/power envelope to balanced instead of max-fan performance"
                    .into(),
            });
        }
    }

    // 4. AMD GPU DPM state & performance level
    if let Ok(entries) = fs::read_dir("/sys/class/drm") {
        let mut cards: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        cards.sort();
        for card in cards {
            let Some(name) = card.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if !name.starts_with("card") || name.contains('-') {
                continue;
            }
            let dpm_state = card.join("device/power_dpm_state");
            if let Some(cur) = read_trimmed(dpm_state.to_string_lossy().as_ref()) {
                tweaks.push(HardwareTweak {
                    id: format!("gpu-dpm-state-{name}"),
                    category: TweakCategory::Gpu,
                    label: format!("GPU DPM power state ({name})"),
                    path: dpm_state,
                    is_optimal: cur == "balanced" || cur == "battery",
                    current: cur,
                    target: "balanced".into(),
                    safe: true,
                    note: "Allows GPU clocks & voltage to idle cleanly between frames".into(),
                });
            }
            let dpm_lvl = card.join("device/power_dpm_force_performance_level");
            if let Some(cur) = read_trimmed(dpm_lvl.to_string_lossy().as_ref()) {
                tweaks.push(HardwareTweak {
                    id: format!("gpu-dpm-level-{name}"),
                    category: TweakCategory::Gpu,
                    label: format!("GPU DPM performance level ({name})"),
                    path: dpm_lvl,
                    is_optimal: cur == "auto" || cur == "low",
                    current: cur,
                    target: "auto".into(),
                    safe: true,
                    note: "Prevents GPU from being pinned at high clock/voltage levels".into(),
                });
            }
        }
    }

    // 5. PCIe ASPM policy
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

    // 6. Kernel NMI watchdog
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

    // 7. VM dirty writeback & expire intervals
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

    // 8. Audio codec powersave (snd_hda_intel)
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

    // 9. PCI runtime PM (non-host-bridge devices)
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

    // 10. USB autosuspend — strictly skips HID input devices (mice, keyboards, touchpads!)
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

    // 11. SATA link power management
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
    if tw.id == "cpu-epp" {
        // If governor is currently `performance`, switch to `powersave` first so EPP write succeeds on amd-pstate-epp
        let cur_gov = read_trimmed("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
            .unwrap_or_default();
        if cur_gov == "performance" {
            let _ = write_all_cpus_cpufreq("scaling_governor", "powersave", snapshot);
        }
        return write_all_cpus_cpufreq("energy_performance_preference", &tw.target, snapshot);
    }

    let key = tw.path.to_string_lossy().to_string();
    snapshot.values.entry(key).or_insert(tw.current.clone());
    fs::write(&tw.path, format!("{}\n", tw.target)).map_err(|e| format!("{}: {e}", tw.id))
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

/// Apply all safe, non-optimal hardware tweaks after snapshotting original values.
/// Returns `(applied_count, skipped_or_err_messages)`.
pub fn apply_safe_tweaks(snapshot_path: &Path) -> Result<(usize, Vec<String>)> {
    let tweaks = audit_hardware();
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

/// Restore all sysfs knobs from a previously saved snapshot.
pub fn restore_snapshot(snapshot_path: &Path) -> Result<(usize, Vec<String>)> {
    let text = fs::read_to_string(snapshot_path)
        .with_context(|| format!("no snapshot found at {}", snapshot_path.display()))?;
    let snap: TweakSnapshot = serde_json::from_str(&text)?;

    // Restore CPU scaling_governor entries before EPP entries so performance EPP writes succeed
    let mut ordered: Vec<(String, String)> = snap.values.into_iter().collect();
    ordered.sort_by_key(|(k, _)| if k.contains("scaling_governor") { 0 } else { 1 });

    let mut restored = 0usize;
    let mut errs = Vec::new();
    for (path, val) in ordered {
        match fs::write(&path, format!("{val}\n")) {
            Ok(_) => restored += 1,
            Err(e) => errs.push(format!("{path}: {e}")),
        }
    }
    Ok((restored, errs))
}

/// Generate zero-daemon persistent systemd unit + udev rules for verified safe tweaks,
/// optionally including a `wattdog-sched.service` for the in-kernel sched_ext NN.
pub fn generate_systemd_export(with_sched: bool) -> String {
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

    let tune_service = format!(
        r#"
# /etc/systemd/system/wattdog-tune.service
[Unit]
Description=Wattdog one-shot safe hardware power tuning
After=multi-user.target

[Service]
Type=oneshot
ExecStart={exe_path} optimize --apply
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
ExecStart={exe_path} run --profile auto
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
