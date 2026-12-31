//! Real hardware telemetry: RAPL power domains, battery discharge rate,
//! hwmon APU/GPU power & thermals & fan RPM (works without root!),
//! per-CPU cpuidle C-state residency, per-CPU frequencies, SMT/LLC/capacity topology,
//! ACPI platform_profile, and /proc process fallback stats.

use serde::Serialize;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Resolve `~/.config/wattdog`, honoring `SUDO_USER` so `wattdog` and `sudo wattdog`
/// always share the same weights and sysfs rollback snapshots.
pub fn resolve_config_dir() -> PathBuf {
    if let Ok(sudo_user) = std::env::var("SUDO_USER")
        && !sudo_user.is_empty()
        && sudo_user != "root"
    {
        if let Some(home) = lookup_user_home(&sudo_user) {
            return home.join(".config/wattdog");
        }
        let fallback = PathBuf::from("/home").join(&sudo_user);
        if fallback.exists() {
            return fallback.join(".config/wattdog");
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home).join(".config/wattdog");
    }
    PathBuf::from(".")
}

fn lookup_user_home(username: &str) -> Option<PathBuf> {
    let passwd = fs::read_to_string("/etc/passwd").ok()?;
    for line in passwd.lines() {
        let fields: Vec<&str> = line.split(':').collect();
        if fields.len() >= 6 && fields[0] == username {
            return Some(PathBuf::from(fields[5]));
        }
    }
    None
}

#[derive(Debug, Clone)]
struct RaplDomain {
    name: String,
    energy_path: PathBuf,
    max_range_uj: u64,
    last_uj: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct RaplWatts {
    pub package_w: Option<f64>,
    pub core_w: Option<f64>,
    pub dram_w: Option<f64>,
    pub psys_w: Option<f64>,
    pub domains: Vec<(String, f64)>,
}

#[derive(Debug, Clone, Serialize)]
pub struct BatteryInfo {
    pub status: String,
    pub capacity_pct: u32,
    pub power_w: Option<f64>,
    pub remaining_hours: Option<f64>,
    pub energy_now_wh: Option<f64>,
    pub energy_full_wh: Option<f64>,
    pub energy_design_wh: Option<f64>,
    pub health_pct: Option<f64>,
    pub cycle_count: Option<u32>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct HwmonTelemetry {
    pub soc_power_w: Option<f64>,
    pub soc_power_source: Option<String>,
    pub cpu_temp_c: Option<f64>,
    pub gpu_temp_c: Option<f64>,
    pub nvme_temp_c: Option<f64>,
    pub fan_rpm: Option<u32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CStateResidency {
    pub name: String,
    pub pct: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ProcEntry {
    pub pid: u32,
    pub comm: String,
    pub cpu_pct: f64,
    pub wakeups_per_sec: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct CpuTopologyEntry {
    pub cpu: usize,
    pub smt_sibling: i32,
    pub llc_id: i32,
    pub core_id: u32,
    pub capacity: u32,
    /// Silicon-binned CPPC / preferred-core quality rank (higher = better perf/Volt!).
    pub prefcore_rank: u32,
}

#[derive(Debug, Clone, Serialize)]
pub struct HardwareSnapshot {
    pub rapl: RaplWatts,
    pub battery: Option<BatteryInfo>,
    pub hwmon: HwmonTelemetry,
    pub primary_watts: Option<f64>,
    pub primary_source: String,
    /// True whole-system power draw in Watts (from BAT0 when discharging).
    pub system_watts: Option<f64>,
    /// Non-CPU platform/display/RAM/radio overhead (`system_watts - cpu_watts`) when both exist.
    pub platform_watts: Option<f64>,
    /// Projected battery runtime in hours at current draw (exact when discharging,
    /// estimated whole-system runtime from battery capacity + current CPU/SoC draw on AC).
    pub projected_hours: Option<f64>,
    pub on_battery: bool,
    pub backlight_pct: Option<f64>,
    pub wifi_power_save: Option<bool>,
    pub cstates: Vec<CStateResidency>,
    pub c0_active_pct: f64,
    pub deepest_cstate_pct: f64,
    pub avg_freq_mhz: f64,
    pub per_cpu_freq_mhz: Vec<f64>,
    pub scaling_driver: String,
    pub governor: String,
    pub epp: String,
    pub boost_enabled: Option<bool>,
    pub cpuidle_governor: String,
    pub abm_level: Option<u8>,
    pub platform_profile: Option<String>,
    pub top_procs: Vec<ProcEntry>,
}

pub struct TelemetryReader {
    rapl_domains: Vec<RaplDomain>,
    last_rapl_time: Instant,
    last_cstate_us: HashMap<String, u64>,
    last_cstate_time: Instant,
    nr_cpus: usize,
    topology: Vec<CpuTopologyEntry>,
    last_proc_ticks: HashMap<u32, (String, u64, u64)>,
    last_proc_time: Instant,
    clk_tck: f64,
}

impl TelemetryReader {
    pub fn new() -> Self {
        let nr_cpus = detect_online_cpus();
        let topology = detect_cpu_topology(nr_cpus);
        let rapl_domains = discover_rapl_domains();
        let last_cstate_us = read_cstate_totals(nr_cpus);
        let last_proc_ticks = read_proc_snapshot();
        let clk_tck = unsafe { libc::sysconf(libc::_SC_CLK_TCK) }.max(1) as f64;

        Self {
            rapl_domains,
            last_rapl_time: Instant::now(),
            last_cstate_us,
            last_cstate_time: Instant::now(),
            nr_cpus,
            topology,
            last_proc_ticks,
            last_proc_time: Instant::now(),
            clk_tck,
        }
    }

    pub fn nr_cpus(&self) -> usize {
        self.nr_cpus
    }

    pub fn topology(&self) -> &[CpuTopologyEntry] {
        &self.topology
    }

    pub fn has_rapl(&self) -> bool {
        !self.rapl_domains.is_empty()
    }

    /// Full hardware snapshot including `/proc` top-process scan.
    pub fn sample(&mut self) -> HardwareSnapshot {
        self.sample_inner(true)
    }

    /// Lightweight hardware snapshot skipping `/proc` scan (use when `sched_ext` is attached
    /// and providing zero-overhead in-kernel per-PID stats).
    pub fn sample_fast(&mut self) -> HardwareSnapshot {
        self.sample_inner(false)
    }

    fn sample_inner(&mut self, include_procs: bool) -> HardwareSnapshot {
        let rapl = self.sample_rapl();
        let battery = read_battery();
        let hwmon = read_hwmon();
        let (cstates, c0_active_pct, deepest_cstate_pct) = self.sample_cstates();
        let (per_cpu_freq_mhz, avg_freq_mhz) = read_cpu_freqs_mhz(self.nr_cpus);
        let scaling_driver = read_trimmed("/sys/devices/system/cpu/cpu0/cpufreq/scaling_driver")
            .unwrap_or_else(|| "unknown".into());
        let governor = read_trimmed("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
            .unwrap_or_else(|| "unknown".into());
        let epp =
            read_trimmed("/sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference")
                .unwrap_or_else(|| "n/a".into());
        let boost_enabled = read_boost_enabled();
        let cpuidle_governor = read_trimmed("/sys/devices/system/cpu/cpuidle/current_governor")
            .unwrap_or_else(|| "unknown".into());
        let abm_level = read_abm_level();
        let backlight_pct = read_backlight_pct();
        let wifi_power_save = if include_procs {
            read_wifi_ps_cached()
        } else {
            None
        };
        let platform_profile = read_trimmed("/sys/firmware/acpi/platform_profile");
        let top_procs = if include_procs {
            self.sample_top_procs(12)
        } else {
            Vec::new()
        };

        let on_battery = battery
            .as_ref()
            .map(|b| b.status == "Discharging")
            .unwrap_or(false);

        // Multi-source primary power hierarchy:
        //   1. RAPL package (instant, exact CPU/SoC microjoules)
        //   2. Battery discharge (whole-system draw when discharging)
        //   3. hwmon APU/SoC power (e.g., amdgpu PPT / zenpower — works on AC without sudo!)
        let (primary_watts, primary_source) = if let Some(pkg) = rapl.package_w {
            (Some(pkg), "RAPL pkg".to_string())
        } else if on_battery {
            if let Some(bw) = battery.as_ref().and_then(|b| b.power_w) {
                (Some(bw), "BAT0 discharging".to_string())
            } else if let Some(sw) = hwmon.soc_power_w {
                (
                    Some(sw),
                    hwmon
                        .soc_power_source
                        .clone()
                        .unwrap_or_else(|| "hwmon".into()),
                )
            } else {
                (None, "unavailable (run with sudo for RAPL)".to_string())
            }
        } else if let Some(sw) = hwmon.soc_power_w {
            (
                Some(sw),
                hwmon
                    .soc_power_source
                    .clone()
                    .unwrap_or_else(|| "hwmon".into()),
            )
        } else if let Some(ref b) = battery {
            (None, format!("on AC ({}) · sudo for RAPL", b.status))
        } else {
            (None, "unavailable (run with sudo for RAPL)".to_string())
        };

        // Whole-system draw from battery discharge sensor (captures display, Wi-Fi, RAM, NVMe, CPU)
        let system_watts = if on_battery {
            battery
                .as_ref()
                .and_then(|b| b.power_w)
                .filter(|&w| w > 0.2)
        } else {
            None
        };
        let cpu_watts = rapl.package_w.or(hwmon.soc_power_w);
        let platform_watts = match (system_watts, cpu_watts) {
            (Some(sys), Some(cpu)) => Some((sys - cpu).max(0.0)),
            _ => None,
        };

        // Projected battery runtime:
        // - Discharging: exact `energy_now_wh / bat_power_w` (whole-system sensor)
        // - On AC: estimate whole-system draw (~primary_watts + 3.2W display/chassis baseline)
        let projected_hours = battery.as_ref().and_then(|b| {
            if let Some(rem) = b.remaining_hours {
                return Some(rem);
            }
            let wh = b.energy_now_wh.or(b.energy_full_wh)?;
            let w = primary_watts?;
            let est_sys_w = (w + 3.2).max(2.0);
            Some((wh / est_sys_w).clamp(0.1, 48.0))
        });

        HardwareSnapshot {
            rapl,
            battery,
            hwmon,
            primary_watts,
            primary_source,
            system_watts,
            platform_watts,
            projected_hours,
            on_battery,
            backlight_pct,
            wifi_power_save,
            cstates,
            c0_active_pct,
            deepest_cstate_pct,
            avg_freq_mhz,
            per_cpu_freq_mhz,
            scaling_driver,
            governor,
            epp,
            boost_enabled,
            cpuidle_governor,
            abm_level,
            platform_profile,
            top_procs,
        }
    }

    fn sample_rapl(&mut self) -> RaplWatts {
        let now = Instant::now();
        let dt = now.duration_since(self.last_rapl_time).as_secs_f64();
        let mut package_w = None;
        let mut core_w = None;
        let mut dram_w = None;
        let mut psys_w = None;
        let mut domains = Vec::new();

        if dt >= 0.02 {
            for dom in &mut self.rapl_domains {
                if let Some(cur_uj) = read_u64(&dom.energy_path) {
                    let delta_uj = if cur_uj >= dom.last_uj {
                        cur_uj - dom.last_uj
                    } else if dom.max_range_uj > dom.last_uj {
                        (dom.max_range_uj - dom.last_uj) + cur_uj
                    } else {
                        0
                    };
                    dom.last_uj = cur_uj;
                    let watts = (delta_uj as f64) / 1_000_000.0 / dt;
                    if watts.is_finite() && (0.0..500.0).contains(&watts) {
                        let lower = dom.name.to_lowercase();
                        if lower.starts_with("package") && package_w.is_none() {
                            package_w = Some(watts);
                        } else if lower.contains("core") && core_w.is_none() {
                            core_w = Some(watts);
                        } else if lower.contains("dram") && dram_w.is_none() {
                            dram_w = Some(watts);
                        } else if lower.contains("psys") && psys_w.is_none() {
                            psys_w = Some(watts);
                        }
                        domains.push((dom.name.clone(), watts));
                    }
                }
            }
            self.last_rapl_time = now;
        }

        RaplWatts {
            package_w,
            core_w,
            dram_w,
            psys_w,
            domains,
        }
    }

    fn sample_cstates(&mut self) -> (Vec<CStateResidency>, f64, f64) {
        let now = Instant::now();
        let dt_us = now.duration_since(self.last_cstate_time).as_secs_f64() * 1_000_000.0;
        let cur = read_cstate_totals(self.nr_cpus);
        let total_cpu_us = (dt_us * self.nr_cpus as f64).max(1.0);

        let mut names: Vec<String> = cur.keys().cloned().collect();
        names.sort_by(|a, b| {
            let rank = |s: &str| -> (u8, u32) {
                if s.eq_ignore_ascii_case("POLL") {
                    (0, 0)
                } else {
                    let num = s
                        .chars()
                        .skip_while(|c| !c.is_ascii_digit())
                        .take_while(|c| c.is_ascii_digit())
                        .collect::<String>()
                        .parse::<u32>()
                        .unwrap_or(999);
                    (1, num)
                }
            };
            rank(a).cmp(&rank(b)).then_with(|| a.cmp(b))
        });

        let mut list = Vec::new();
        let mut idle_sum = 0.0;
        for name in names {
            let prev = self.last_cstate_us.get(&name).copied().unwrap_or(0);
            let now_v = cur.get(&name).copied().unwrap_or(0);
            let delta = now_v.saturating_sub(prev) as f64;
            let pct = ((delta / total_cpu_us) * 100.0).clamp(0.0, 100.0);
            idle_sum += pct;
            list.push(CStateResidency { name, pct });
        }

        self.last_cstate_us = cur;
        self.last_cstate_time = now;

        let c0_active = (100.0 - idle_sum).clamp(0.0, 100.0);
        let deepest = list
            .iter()
            .rev()
            .find(|c| !c.name.eq_ignore_ascii_case("POLL"))
            .map(|c| c.pct)
            .unwrap_or(0.0);
        (list, c0_active, deepest)
    }

    fn sample_top_procs(&mut self, limit: usize) -> Vec<ProcEntry> {
        let now = Instant::now();
        let dt = now
            .duration_since(self.last_proc_time)
            .as_secs_f64()
            .max(0.05);
        let cur = read_proc_snapshot();

        let mut entries = Vec::new();
        for (pid, (comm, ticks, ctx)) in &cur {
            if let Some((_, prev_ticks, prev_ctx)) = self.last_proc_ticks.get(pid) {
                let d_ticks = ticks.saturating_sub(*prev_ticks) as f64;
                let d_ctx = ctx.saturating_sub(*prev_ctx) as f64;
                let cpu_pct = (d_ticks / self.clk_tck / dt) * 100.0;
                let wakeups_per_sec = d_ctx / dt;
                if cpu_pct > 0.05 || wakeups_per_sec > 5.0 {
                    entries.push(ProcEntry {
                        pid: *pid,
                        comm: comm.clone(),
                        cpu_pct,
                        wakeups_per_sec,
                    });
                }
            }
        }

        self.last_proc_ticks = cur;
        self.last_proc_time = now;

        entries.sort_by(|a, b| {
            let sa = a.cpu_pct * 3.0 + a.wakeups_per_sec * 0.05;
            let sb = b.cpu_pct * 3.0 + b.wakeups_per_sec * 0.05;
            sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
        });
        entries.truncate(limit);
        entries
    }
}

/// Discover full per-CPU SMT sibling, LLC domain, physical core ID, and capacity from sysfs.
pub fn detect_cpu_topology(nr_cpus: usize) -> Vec<CpuTopologyEntry> {
    let mut raw_max_freq = vec![0u64; nr_cpus];
    let mut global_max_freq = 1u64;
    for (cpu, raw_max) in raw_max_freq.iter_mut().enumerate().take(nr_cpus) {
        let p = format!("/sys/devices/system/cpu/cpu{cpu}/cpufreq/cpuinfo_max_freq");
        if let Some(f) = read_u64(Path::new(&p)) {
            *raw_max = f;
            global_max_freq = global_max_freq.max(f);
        }
    }

    let mut out = Vec::with_capacity(nr_cpus);
    for (cpu, &raw_max) in raw_max_freq.iter().enumerate().take(nr_cpus) {
        let sib_path = format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list");
        let mut smt_sibling = -1i32;
        if let Some(text) = read_trimmed(&sib_path) {
            for other in parse_cpu_list(&text) {
                if other != cpu && other < nr_cpus {
                    smt_sibling = other as i32;
                    break;
                }
            }
        }

        let llc_path = format!("/sys/devices/system/cpu/cpu{cpu}/cache/index3/id");
        let llc_id = read_u64(Path::new(&llc_path))
            .map(|v| v as i32)
            .unwrap_or(0);

        let core_path = format!("/sys/devices/system/cpu/cpu{cpu}/topology/core_id");
        let core_id = read_u64(Path::new(&core_path)).unwrap_or(cpu as u64) as u32;

        // Prefer kernel cpu_capacity (ARM / hybrid Intel), else normalize cpuinfo_max_freq
        let cap_path = format!("/sys/devices/system/cpu/cpu{cpu}/cpu_capacity");
        let capacity = if let Some(cap) = read_u64(Path::new(&cap_path)) {
            (cap as u32).clamp(1, 1024)
        } else if raw_max > 0 {
            (((raw_max * 1024) / global_max_freq) as u32).clamp(128, 1024)
        } else {
            1024
        };

        // Vendor-agnostic silicon-binned preferred-core rank (higher = higher MHz per Volt!):
        // AMD CPPC prefcore_ranking -> AMD highest_perf -> normalized cpuinfo_max_freq.
        let pref_path =
            format!("/sys/devices/system/cpu/cpu{cpu}/cpufreq/amd_pstate_prefcore_ranking");
        let hi_path = format!("/sys/devices/system/cpu/cpu{cpu}/cpufreq/amd_pstate_highest_perf");
        let prefcore_rank = read_u64(Path::new(&pref_path))
            .or_else(|| read_u64(Path::new(&hi_path)))
            .map(|v| v as u32)
            .unwrap_or_else(|| {
                if raw_max > 0 {
                    ((raw_max * 1024) / global_max_freq) as u32
                } else {
                    100
                }
            });

        out.push(CpuTopologyEntry {
            cpu,
            smt_sibling,
            llc_id,
            core_id,
            capacity,
            prefcore_rank,
        });
    }
    out
}

pub fn detect_online_cpus() -> usize {
    if let Some(text) = read_trimmed("/sys/devices/system/cpu/online") {
        let cpus = parse_cpu_list(&text);
        if !cpus.is_empty() {
            return cpus.into_iter().max().unwrap_or(0) + 1;
        }
    }
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

pub fn parse_cpu_list(s: &str) -> Vec<usize> {
    let mut out = Vec::new();
    for part in s.split(',') {
        let part = part.trim();
        if let Some((a, b)) = part.split_once('-') {
            if let (Ok(start), Ok(end)) = (a.parse::<usize>(), b.parse::<usize>()) {
                for i in start..=end {
                    out.push(i);
                }
            }
        } else if let Ok(v) = part.parse::<usize>() {
            out.push(v);
        }
    }
    out
}

fn discover_rapl_domains() -> Vec<RaplDomain> {
    let mut domains = Vec::new();
    let base = Path::new("/sys/class/powercap");
    let Ok(entries) = fs::read_dir(base) else {
        return domains;
    };
    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    paths.sort();

    for path in paths {
        let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if !fname.starts_with("intel-rapl:") {
            continue;
        }
        let energy_path = path.join("energy_uj");
        let Some(initial_uj) = read_u64(&energy_path) else {
            continue;
        };
        let name = read_trimmed(path.join("name").to_string_lossy().as_ref())
            .unwrap_or_else(|| fname.to_string());
        let max_range_uj = read_u64(&path.join("max_energy_range_uj")).unwrap_or(u64::MAX);
        domains.push(RaplDomain {
            name,
            energy_path,
            max_range_uj,
            last_uj: initial_uj,
        });
    }
    domains
}

fn read_hwmon() -> HwmonTelemetry {
    let mut out = HwmonTelemetry::default();
    let Ok(entries) = fs::read_dir("/sys/class/hwmon") else {
        return out;
    };
    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    paths.sort();

    let mut acpi_temp_fallback: Option<f64> = None;

    for p in paths {
        let Some(name) = read_trimmed(p.join("name").to_string_lossy().as_ref()) else {
            continue;
        };
        let lower = name.to_lowercase();

        // CPU package temperature (prefer k10temp / coretemp / zenpower over acpitz)
        if matches!(
            lower.as_str(),
            "k10temp" | "coretemp" | "zenpower" | "cpu_thermal"
        ) {
            if let Some(mc) = read_u64(&p.join("temp1_input")) {
                let c = mc as f64 / 1000.0;
                if (5.0..130.0).contains(&c) {
                    out.cpu_temp_c = Some(c);
                }
            }
        } else if lower == "acpitz"
            && acpi_temp_fallback.is_none()
            && let Some(mc) = read_u64(&p.join("temp1_input"))
        {
            let c = mc as f64 / 1000.0;
            if (5.0..130.0).contains(&c) {
                acpi_temp_fallback = Some(c);
            }
        }

        // GPU temperature & APU/GPU power
        if lower == "amdgpu" || lower == "nouveau" || lower == "xe" || lower == "i915" {
            if out.gpu_temp_c.is_none()
                && let Some(mc) = read_u64(&p.join("temp1_input"))
            {
                let c = mc as f64 / 1000.0;
                if (5.0..130.0).contains(&c) {
                    out.gpu_temp_c = Some(c);
                }
            }
            if out.soc_power_w.is_none() {
                let uw = read_u64(&p.join("power1_average"))
                    .or_else(|| read_u64(&p.join("power1_input")));
                if let Some(uw) = uw {
                    let w = uw as f64 / 1_000_000.0;
                    if w > 0.05 && w < 450.0 {
                        out.soc_power_w = Some(w);
                        out.soc_power_source = Some(format!("{name} PPT"));
                    }
                }
            }
        }

        // Dedicated CPU power hwmon drivers (zenpower, amd_energy, power_meter)
        if lower == "zenpower" || lower == "amd_energy" || lower == "power_meter" {
            let uw =
                read_u64(&p.join("power1_input")).or_else(|| read_u64(&p.join("power1_average")));
            if let Some(uw) = uw {
                let w = uw as f64 / 1_000_000.0;
                if w > 0.05 && w < 450.0 {
                    out.soc_power_w = Some(w);
                    out.soc_power_source = Some(name.clone());
                }
            }
        }

        // NVMe temperature
        if lower == "nvme"
            && out.nvme_temp_c.is_none()
            && let Some(mc) = read_u64(&p.join("temp1_input"))
        {
            let c = mc as f64 / 1000.0;
            if (5.0..120.0).contains(&c) {
                out.nvme_temp_c = Some(c);
            }
        }

        // Fan speed (prefer thinkpad / dell_smm / chassis EC fans)
        if out.fan_rpm.is_none()
            && let Some(rpm) = read_u64(&p.join("fan1_input"))
            && rpm < 20_000
        {
            out.fan_rpm = Some(rpm as u32);
        }
    }

    if out.cpu_temp_c.is_none() {
        out.cpu_temp_c = acpi_temp_fallback;
    }
    out
}

fn read_battery() -> Option<BatteryInfo> {
    let base = Path::new("/sys/class/power_supply");
    let entries = fs::read_dir(base).ok()?;
    for entry in entries.flatten() {
        let p = entry.path();
        let kind = read_trimmed(p.join("type").to_string_lossy().as_ref())?;
        if kind != "Battery" {
            continue;
        }
        let status =
            read_trimmed(p.join("status").to_string_lossy().as_ref()).unwrap_or_else(|| "?".into());
        let capacity_pct = read_u64(&p.join("capacity")).unwrap_or(0) as u32;

        let power_w = if let Some(uw) = read_u64(&p.join("power_now")) {
            Some(uw as f64 / 1_000_000.0)
        } else if let (Some(ua), Some(uv)) = (
            read_u64(&p.join("current_now")),
            read_u64(&p.join("voltage_now")),
        ) {
            Some((ua as f64 * uv as f64) / 1e12)
        } else {
            None
        };

        let energy_now_wh = read_u64(&p.join("energy_now")).map(|uwh| uwh as f64 / 1_000_000.0);
        let energy_full_wh = read_u64(&p.join("energy_full")).map(|uwh| uwh as f64 / 1_000_000.0);
        let energy_design_wh =
            read_u64(&p.join("energy_full_design")).map(|uwh| uwh as f64 / 1_000_000.0);
        let health_pct = match (energy_full_wh, energy_design_wh) {
            (Some(full), Some(design)) if design > 0.1 => Some((full / design) * 100.0),
            _ => None,
        };
        let cycle_count = read_u64(&p.join("cycle_count")).map(|v| v as u32);

        let remaining_hours = if status == "Discharging" {
            match (energy_now_wh, power_w) {
                (Some(en_wh), Some(pw)) if pw > 0.2 => Some(en_wh / pw),
                _ => None,
            }
        } else {
            None
        };

        return Some(BatteryInfo {
            status,
            capacity_pct,
            power_w,
            remaining_hours,
            energy_now_wh,
            energy_full_wh,
            energy_design_wh,
            health_pct,
            cycle_count,
        });
    }
    None
}

fn read_cstate_totals(nr_cpus: usize) -> HashMap<String, u64> {
    let mut totals: HashMap<String, u64> = HashMap::new();
    for cpu in 0..nr_cpus {
        let dir = format!("/sys/devices/system/cpu/cpu{cpu}/cpuidle");
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for e in entries.flatten() {
            let p = e.path();
            let Some(name) = read_trimmed(p.join("name").to_string_lossy().as_ref()) else {
                continue;
            };
            if let Some(time_us) = read_u64(&p.join("time")) {
                *totals.entry(name).or_insert(0) += time_us;
            }
        }
    }
    totals
}

fn read_cpu_freqs_mhz(nr_cpus: usize) -> (Vec<f64>, f64) {
    let mut freqs = vec![0.0f64; nr_cpus];
    let mut sum_mhz = 0.0;
    let mut count = 0usize;
    for (cpu, slot) in freqs.iter_mut().enumerate() {
        let p = format!("/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq");
        if let Some(khz) = read_u64(Path::new(&p)) {
            let mhz = khz as f64 / 1000.0;
            *slot = mhz;
            sum_mhz += mhz;
            count += 1;
        }
    }
    let avg = if count > 0 {
        sum_mhz / count as f64
    } else {
        0.0
    };
    (freqs, avg)
}

fn read_proc_snapshot() -> HashMap<u32, (String, u64, u64)> {
    let mut map = HashMap::new();
    let Ok(entries) = fs::read_dir("/proc") else {
        return map;
    };
    for e in entries.flatten() {
        let Some(name) = e.file_name().to_str().map(|s| s.to_string()) else {
            continue;
        };
        let Ok(pid) = name.parse::<u32>() else {
            continue;
        };
        let stat_path = e.path().join("stat");
        let Ok(stat) = fs::read_to_string(&stat_path) else {
            continue;
        };
        let Some(lparen) = stat.find('(') else {
            continue;
        };
        let Some(rparen) = stat.rfind(')') else {
            continue;
        };
        let comm = stat[lparen + 1..rparen].to_string();
        let rest: Vec<&str> = stat[rparen + 2..].split_whitespace().collect();
        if rest.len() < 13 {
            continue;
        }
        let utime = rest[11].parse::<u64>().unwrap_or(0);
        let stime = rest[12].parse::<u64>().unwrap_or(0);

        let mut ctx_switches = 0u64;
        if let Ok(status) = fs::read_to_string(e.path().join("status")) {
            for line in status.lines() {
                if let Some(v) = line.strip_prefix("voluntary_ctxt_switches:") {
                    ctx_switches += v.trim().parse::<u64>().unwrap_or(0);
                } else if let Some(v) = line.strip_prefix("nonvoluntary_ctxt_switches:") {
                    ctx_switches += v.trim().parse::<u64>().unwrap_or(0);
                }
            }
        }
        map.insert(pid, (comm, utime + stime, ctx_switches));
    }
    map
}

pub fn read_trimmed(path: &str) -> Option<String> {
    fs::read_to_string(path).ok().map(|s| s.trim().to_string())
}

pub fn read_u64(path: &Path) -> Option<u64> {
    fs::read_to_string(path)
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
}

pub fn read_cpu_temp_c() -> Option<f64> {
    read_hwmon().cpu_temp_c
}

pub fn read_cpu_model() -> String {
    if let Ok(cpuinfo) = fs::read_to_string("/proc/cpuinfo") {
        for key in ["model name", "Model", "Hardware"] {
            for line in cpuinfo.lines() {
                if let Some((lhs, rhs)) = line.split_once(':')
                    && lhs.trim() == key
                {
                    let val = rhs.trim();
                    if !val.is_empty() {
                        return val.to_string();
                    }
                }
            }
        }
    }
    "unknown".to_string()
}

pub fn read_kernel_release() -> String {
    read_trimmed("/proc/sys/kernel/osrelease").unwrap_or_else(|| "unknown".into())
}

pub fn read_boost_enabled() -> Option<bool> {
    if let Some(v) = read_trimmed("/sys/devices/system/cpu/cpufreq/boost") {
        return Some(v == "1");
    }
    if let Some(v) = read_trimmed("/sys/devices/system/cpu/intel_pstate/no_turbo") {
        return Some(v == "0");
    }
    None
}

pub fn read_abm_level() -> Option<u8> {
    let entries = fs::read_dir("/sys/class/drm").ok()?;
    for e in entries.flatten() {
        let p = e.path();
        if let Some(name) = p.file_name().and_then(|s| s.to_str())
            && name.contains("eDP")
            && let Some(v) = read_trimmed(
                p.join("amdgpu/panel_power_savings")
                    .to_string_lossy()
                    .as_ref(),
            )
            && let Ok(lvl) = v.parse::<u8>()
        {
            return Some(lvl);
        }
    }
    None
}

fn read_backlight_pct() -> Option<f64> {
    let entries = fs::read_dir("/sys/class/backlight").ok()?;
    for e in entries.flatten() {
        let p = e.path();
        let cur =
            read_u64(&p.join("actual_brightness")).or_else(|| read_u64(&p.join("brightness")));
        let max = read_u64(&p.join("max_brightness"));
        if let (Some(c), Some(m)) = (cur, max)
            && m > 0
        {
            return Some((c as f64 / m as f64 * 100.0).clamp(0.0, 100.0));
        }
    }
    None
}

fn read_wifi_ps_cached() -> Option<bool> {
    let entries = fs::read_dir("/sys/class/net").ok()?;
    for e in entries.flatten() {
        if !e.path().join("wireless").exists() {
            continue;
        }
        let iface = e.file_name().to_string_lossy().to_string();
        if let Ok(out) = std::process::Command::new("iw")
            .args(["dev", &iface, "get", "power_save"])
            .output()
            && out.status.success()
        {
            let text = String::from_utf8_lossy(&out.stdout);
            if text.to_lowercase().contains("power save: on") {
                return Some(true);
            } else if text.to_lowercase().contains("power save: off") {
                return Some(false);
            }
        }
    }
    None
}
