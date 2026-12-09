//! Vendor-agnostic Linux battery health reporter & charge-threshold manager.
//! Supports standard kernel `charge_control_{start,end}_threshold` (ThinkPad, Framework,
//! ASUS, Dell, MSI, System76, Tuxedo, Huawei, LG, Samsung, Toshiba), legacy ThinkPad
//! `charge_{start,stop}_threshold`, and Lenovo IdeaPad `conservation_mode`.

use anyhow::{bail, Context, Result};
use std::fs;
use std::path::PathBuf;

use crate::telemetry::{read_trimmed, read_u64};

#[derive(Debug, Clone)]
pub struct BatteryControl {
    pub name: String,
    pub dir: PathBuf,
    pub start_path: Option<PathBuf>,
    pub end_path: Option<PathBuf>,
    pub conservation_path: Option<PathBuf>,
}

pub fn discover_batteries() -> Vec<BatteryControl> {
    let mut out = Vec::new();
    let conservation_path = discover_ideapad_conservation();

    let Ok(entries) = fs::read_dir("/sys/class/power_supply") else {
        return out;
    };
    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    paths.sort();

    for p in paths {
        if read_trimmed(p.join("type").to_string_lossy().as_ref()).as_deref() != Some("Battery") {
            continue;
        }
        let name = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("BAT")
            .to_string();
        let start_path = [
            p.join("charge_control_start_threshold"),
            p.join("charge_start_threshold"),
        ]
        .into_iter()
        .find(|cand| cand.exists());
        let end_path = [
            p.join("charge_control_end_threshold"),
            p.join("charge_stop_threshold"),
        ]
        .into_iter()
        .find(|cand| cand.exists());

        out.push(BatteryControl {
            name,
            dir: p,
            start_path,
            end_path,
            conservation_path: conservation_path.clone(),
        });
    }
    out
}

fn discover_ideapad_conservation() -> Option<PathBuf> {
    let base = PathBuf::from("/sys/bus/platform/drivers/ideapad_acpi");
    let entries = fs::read_dir(base).ok()?;
    for e in entries.flatten() {
        let cand = e.path().join("conservation_mode");
        if cand.exists() {
            return Some(cand);
        }
    }
    None
}

pub fn print_battery_report() -> Result<()> {
    let bats = discover_batteries();
    if bats.is_empty() {
        println!("No Linux power_supply batteries detected (desktop or VM).");
        return Ok(());
    }

    println!("=== wattdog battery health & charge-limit manager ===");
    for b in &bats {
        let status = read_trimmed(b.dir.join("status").to_string_lossy().as_ref())
            .unwrap_or_else(|| "?".into());
        let cap = read_u64(&b.dir.join("capacity")).unwrap_or(0);
        let en_now = read_u64(&b.dir.join("energy_now")).map(|u| u as f64 / 1e6);
        let en_full = read_u64(&b.dir.join("energy_full")).map(|u| u as f64 / 1e6);
        let en_des = read_u64(&b.dir.join("energy_full_design")).map(|u| u as f64 / 1e6);
        let cycles = read_u64(&b.dir.join("cycle_count"));
        let model = read_trimmed(b.dir.join("model_name").to_string_lossy().as_ref())
            .unwrap_or_else(|| "unknown".into());
        let vendor = read_trimmed(b.dir.join("manufacturer").to_string_lossy().as_ref())
            .unwrap_or_else(|| "unknown".into());
        let power_w = read_u64(&b.dir.join("power_now")).map(|u| u as f64 / 1e6);

        println!("\n[{}] {} ({})", b.name, model, vendor);
        println!("  State:      {} ({}%)", status, cap);
        if let (Some(full), Some(des)) = (en_full, en_des) {
            let health = if des > 0.1 { (full / des) * 100.0 } else { 0.0 };
            println!(
                "  Capacity:   {:.2} Wh / {:.2} Wh design ({:.1}% health{})",
                full,
                des,
                health,
                cycles
                    .map(|c| format!(", {c} cycles"))
                    .unwrap_or_default()
            );
        }
        if let (Some(now), Some(pw)) = (en_now, power_w) {
            if status == "Discharging" && pw > 0.2 {
                println!(
                    "  Live Draw:  {:.2} W  ({:.2} Wh left -> {:.1} hrs remaining)",
                    pw,
                    now,
                    now / pw
                );
            }
        }

        let start_val = b
            .start_path
            .as_ref()
            .and_then(|p| read_trimmed(p.to_string_lossy().as_ref()));
        let end_val = b
            .end_path
            .as_ref()
            .and_then(|p| read_trimmed(p.to_string_lossy().as_ref()));
        let cons_val = b
            .conservation_path
            .as_ref()
            .and_then(|p| read_trimmed(p.to_string_lossy().as_ref()));

        if end_val.is_some() || start_val.is_some() {
            println!(
                "  Thresholds: start={}%  stop={}%  (tip: `sudo wattdog battery --limit 80` preserves longevity)",
                start_val.as_deref().unwrap_or("n/a"),
                end_val.as_deref().unwrap_or("n/a")
            );
        } else if let Some(cv) = cons_val {
            println!(
                "  Conservation Mode: {} (IdeaPad firmware ~60-80% cap)",
                if cv == "1" { "ON" } else { "OFF" }
            );
        } else {
            println!("  Thresholds: not exposed by firmware/kernel driver on this machine");
        }
    }
    Ok(())
}

pub fn set_battery_limit(stop_pct: u32, start_pct: Option<u32>) -> Result<()> {
    if !(40..=100).contains(&stop_pct) {
        bail!("--limit must be between 40 and 100 (got {stop_pct})");
    }
    let start = start_pct.unwrap_or_else(|| stop_pct.saturating_sub(5).max(30));
    if start >= stop_pct {
        bail!("--start ({start}) must be strictly less than --limit ({stop_pct})");
    }

    let bats = discover_batteries();
    if bats.is_empty() {
        bail!("no battery detected");
    }

    let mut updated = 0usize;
    for b in bats {
        if let Some(end_p) = &b.end_path {
            // If lowering stop below existing start, write start first; if raising, write stop first
            let cur_start = b
                .start_path
                .as_ref()
                .and_then(|p| read_u64(p))
                .unwrap_or(0) as u32;
            if stop_pct <= cur_start {
                if let Some(start_p) = &b.start_path {
                    fs::write(start_p, format!("{start}\n"))
                        .with_context(|| format!("writing {}", start_p.display()))?;
                }
                fs::write(end_p, format!("{stop_pct}\n"))
                    .with_context(|| format!("writing {}", end_p.display()))?;
            } else {
                fs::write(end_p, format!("{stop_pct}\n"))
                    .with_context(|| format!("writing {}", end_p.display()))?;
                if let Some(start_p) = &b.start_path {
                    let _ = fs::write(start_p, format!("{start}\n"));
                }
            }
            println!(
                "[{}] Charge thresholds updated: start={start}%  stop={stop_pct}%",
                b.name
            );
            updated += 1;
        } else if let Some(cons_p) = &b.conservation_path {
            let val = if stop_pct < 95 { "1" } else { "0" };
            fs::write(cons_p, format!("{val}\n"))
                .with_context(|| format!("writing {}", cons_p.display()))?;
            println!(
                "[{}] Firmware conservation_mode set to {} (limit request {}%)",
                b.name,
                if val == "1" { "ON" } else { "OFF" },
                stop_pct
            );
            updated += 1;
        }
    }

    if updated == 0 {
        bail!("firmware on this machine does not expose writable battery charge thresholds");
    }
    Ok(())
}
