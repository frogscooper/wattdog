//! Real hardware telemetry: RAPL power domains, battery discharge rate,
//! per-CPU cpuidle C-state residency, CPU frequency/governor/EPP, SMT topology,
//! and /proc process fallback stats.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Debug, Clone)]
struct RaplDomain {
    name: String,
    energy_path: PathBuf,
    max_range_uj: u64,
    last_uj: u64,
}

#[derive(Debug, Clone)]
pub struct RaplWatts {
    pub package_w: Option<f64>,
    pub core_w: Option<f64>,
    #[allow(dead_code)]
    pub dram_w: Option<f64>,
    #[allow(dead_code)]
    pub domains: Vec<(String, f64)>,
}

#[derive(Debug, Clone)]
pub struct BatteryInfo {
    pub status: String,
    pub capacity_pct: u32,
    pub power_w: Option<f64>,
    pub remaining_hours: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct CStateResidency {
    pub name: String,
    pub pct: f64,
}

#[derive(Debug, Clone)]
pub struct ProcEntry {
    pub pid: u32,
    pub comm: String,
    pub cpu_pct: f64,
    pub wakeups_per_sec: f64,
}

#[derive(Debug, Clone)]
pub struct HardwareSnapshot {
    pub rapl: RaplWatts,
    pub battery: Option<BatteryInfo>,
    pub primary_watts: Option<f64>,
    pub primary_source: String,
    pub cstates: Vec<CStateResidency>,
    pub c0_active_pct: f64,
    pub deepest_cstate_pct: f64,
    pub avg_freq_mhz: f64,
    pub governor: String,
    pub epp: String,
    pub top_procs: Vec<ProcEntry>,
}

pub struct TelemetryReader {
    rapl_domains: Vec<RaplDomain>,
    last_rapl_time: Instant,
    last_cstate_us: HashMap<String, u64>,
    last_cstate_time: Instant,
    nr_cpus: usize,
    last_proc_ticks: HashMap<u32, (String, u64, u64)>, // pid -> (comm, cpu_ticks, ctx_switches)
    last_proc_time: Instant,
    clk_tck: f64,
}

impl TelemetryReader {
    pub fn new() -> Self {
        let nr_cpus = detect_online_cpus();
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
            last_proc_ticks,
            last_proc_time: Instant::now(),
            clk_tck,
        }
    }

    pub fn nr_cpus(&self) -> usize {
        self.nr_cpus
    }

    pub fn has_rapl(&self) -> bool {
        !self.rapl_domains.is_empty()
    }

    pub fn sample(&mut self) -> HardwareSnapshot {
        let rapl = self.sample_rapl();
        let battery = read_battery();
        let (cstates, c0_active_pct, deepest_cstate_pct) = self.sample_cstates();
        let avg_freq_mhz = read_avg_freq_mhz(self.nr_cpus);
        let governor = read_trimmed("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
            .unwrap_or_else(|| "unknown".into());
        let epp = read_trimmed("/sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference")
            .unwrap_or_else(|| "n/a".into());
        let top_procs = self.sample_top_procs(12);

        // Pick best primary power reading: prefer RAPL package (instant CPU/SoC response),
        // fall back to battery discharge watts ONLY when discharging (charging power_now
        // measures charge rate into the battery, not system draw).
        let (primary_watts, primary_source) = if let Some(pkg) = rapl.package_w {
            (Some(pkg), "RAPL pkg".to_string())
        } else if let Some(ref b) = battery {
            if b.status == "Discharging" {
                if let Some(bw) = b.power_w {
                    (Some(bw), "BAT0 discharging".to_string())
                } else {
                    (None, "unavailable (run with sudo for RAPL)".to_string())
                }
            } else {
                (None, format!("on AC ({}) · run with sudo for RAPL", b.status))
            }
        } else {
            (None, "unavailable (run with sudo for RAPL)".to_string())
        };

        HardwareSnapshot {
            rapl,
            battery,
            primary_watts,
            primary_source,
            cstates,
            c0_active_pct,
            deepest_cstate_pct,
            avg_freq_mhz,
            governor,
            epp,
            top_procs,
        }
    }

    fn sample_rapl(&mut self) -> RaplWatts {
        let now = Instant::now();
        let dt = now.duration_since(self.last_rapl_time).as_secs_f64();
        let mut package_w = None;
        let mut core_w = None;
        let mut dram_w = None;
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
                    if watts.is_finite() && watts >= 0.0 && watts < 500.0 {
                        let lower = dom.name.to_lowercase();
                        if lower.starts_with("package") && package_w.is_none() {
                            package_w = Some(watts);
                        } else if lower.contains("core") && core_w.is_none() {
                            core_w = Some(watts);
                        } else if lower.contains("dram") && dram_w.is_none() {
                            dram_w = Some(watts);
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
            // Put POLL first, then ascending C-state depth (C1, C2, C3, C6, C10...)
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
        let dt = now.duration_since(self.last_proc_time).as_secs_f64().max(0.05);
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

/// Discover SMT sibling CPU for every online CPU from sysfs topology.
/// Returns a vec of length `nr_cpus` where `siblings[cpu] = sibling_cpu` or `-1`.
pub fn detect_smt_siblings(nr_cpus: usize) -> Vec<i32> {
    let mut siblings = vec![-1i32; nr_cpus];
    for cpu in 0..nr_cpus {
        let path = format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list");
        if let Some(text) = read_trimmed(&path) {
            let parsed = parse_cpu_list(&text);
            for other in parsed {
                if other != cpu && other < nr_cpus {
                    siblings[cpu] = other as i32;
                    break;
                }
            }
        }
    }
    siblings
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

        // power_now is in microwatts; fallback to current_now (uA) * voltage_now (uV) / 1e12
        let power_w = if let Some(uw) = read_u64(&p.join("power_now")) {
            Some(uw as f64 / 1_000_000.0)
        } else if let (Some(ua), Some(uv)) =
            (read_u64(&p.join("current_now")), read_u64(&p.join("voltage_now")))
        {
            Some((ua as f64 * uv as f64) / 1e12)
        } else {
            None
        };

        let remaining_hours = if status == "Discharging" {
            match (read_u64(&p.join("energy_now")), power_w) {
                (Some(en_uwh), Some(pw)) if pw > 0.2 => Some((en_uwh as f64 / 1_000_000.0) / pw),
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

fn read_avg_freq_mhz(nr_cpus: usize) -> f64 {
    let mut sum_khz = 0.0;
    let mut count = 0usize;
    for cpu in 0..nr_cpus {
        let p = format!("/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq");
        if let Some(khz) = read_u64(Path::new(&p)) {
            sum_khz += khz as f64;
            count += 1;
        }
    }
    if count > 0 {
        (sum_khz / count as f64) / 1000.0
    } else {
        0.0
    }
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
