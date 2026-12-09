# wattdog

**An in-kernel `sched_ext` eBPF neural network + hardware power profiler & optimizer for Linux.**

![Linux 6.12+](https://img.shields.io/badge/Linux-6.12%2B-2b6cb0)
![sched_ext](https://img.shields.io/badge/sched__ext-eBPF-6b46c1)
![Rust](https://img.shields.io/badge/Rust-edition%202024-b7410e)
![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-22c55e)

`wattdog` runs a quantized fixed-point **Residual MLP** (`18 → 20 ReLU → 4 + W_skip(18→4)`, Q10 integer arithmetic, **536 parameters × 3 workload regimes**) **directly inside the Linux kernel's CPU scheduler**, controlling **direct DVFS (`scx_bpf_cpuperf_set`)**, **Per-LLC Dual-Tier DSQs (`PACK_DSQ` + per-LLC `SPREAD_DSQ`s with cross-LLC work stealing)**, **silicon-binned CPPC Golden-Core & hybrid P/E efficiency-ordered packing**, **neural dynamic core-cluster width (`[2..nr_cpus]`)**, **predictive utilization & runqueue velocity (`d(util)/dt`, `d(qlen)/dt`)**, **C-state-aware Warm-Core Anchoring**, **Zero-IPI Same-CPU Sync IPC Handoff**, **30 ns Memoized Neural Decision Cache**, **periodic timer coalescing**, **automatic chatty-background quarantine**, **Sticky Home-Core Compute Affinity + Direct `SCX_DSQ_LOCAL_ON` Dispatch & Instant SMT Escape**, **Adaptive Compute Tick-Stride Bypass**, and **dynamic timeslice modulation** — paired with an **auto-calibrated closed-loop Neural $V^2 f$ Minimum-EDP Knee + Golden-Core Asymmetric Turbo DVFS/EPP/boost/ABM/Hz controller** (plus opt-in `--guided-dvfs` for direct microsecond `schedutil` control on AMD `amd-pstate` & Intel `intel_pstate`).

In userspace, `sudo wattdog train` first runs a **~3-second live RAPL Silicon $V^2 f$ Knee Sweep** to discover your CPU's exact minimum-EDP frequency ceiling (`calibrated_knee_pct`), then runs a pure-Rust **Two-Stage 3-regime EDP-Aware Antithetic Separable CMA-ES** bank (`Idle/Light`, `Mixed/UI`, `Compute`) that adapts the 156 output+skip weights rapidly in Stage 1 (gens 0–2) before unlocking full 536-parameter refinement in Stage 2, reading real hardware **RAPL energy counters**, **true Compute Energy-Delay Product (`Joules × Wall Time`)**, **whole-system battery discharge (`BAT0`)**, and **`hwmon` APU/GPU PPT + thermal sensors** alongside **in-kernel 16-bucket p99 latency histograms**.

It also ships a **4-tab live systems instrument TUI** (with Per-Core Neural Matrix, Neural Brain X-Ray, 16-bucket Latency Histogram, per-app mW blame, and live `d`/`u` offender quarantine), a **vendor-agnostic battery charge-limit manager (`wattdog battery`)**, **`wattdog top`**, a **one-command `wattdog endurance` max-hours optimizer** (HID & active-Bluetooth protected), and **`sudo wattdog install` / `uninstall`** for zero-friction persistent tuning across Linux distros.

---

## Table of contents

- [Why wattdog?](#why-wattdog)
- [How it works](#how-it-works)
- [The in-kernel neural network](#the-in-kernel-neural-network)
- [Online learning with Workload-Normalized Antithetic CMA-ES](#online-learning-with-workload-normalized-antithetic-cma-es)
- [Safety guarantees](#safety-guarantees)
- [Hardware sysfs optimizer](#hardware-sysfs-optimizer)
- [Requirements](#requirements)
- [Build](#build)
- [Usage](#usage)
- [4-Tab TUI](#4-tab-tui)
- [Benchmarking](#benchmarking)
- [Files & persistence](#files--persistence)
- [Architecture layout](#architecture-layout)
- [Troubleshooting](#troubleshooting)
- [Development](#development)
- [License](#license)

---

## Why wattdog?

| Tool | What it does | What it misses |
|---|---|---|
| `powertop --auto-tune` | Flips sysfs knobs blindly | Often breaks USB mice/keyboards, no persistence, never checks whether a tweak actually saved watts |
| `TLP` / `auto-cpufreq` | Static config heuristics | No per-task wakeup patterns, no live p99 scheduling latency, no closed-loop measurement |
| Stock `schedutil` + `EEVDF` | Reacts to CPU utilization | Spreads light work across idle cores (kicking them out of deep C3/C6), ignores real energy-vs-latency tradeoffs |

`wattdog` closes the loop between **scheduling decisions** and **measured energy**:

1. **In-kernel `sched_ext` Residual NN (`18 → 20 ReLU → 4 + W_skip`, 536×3 params)** — routes low-pressure, periodic, and chatty tasks into an efficiency-ordered `PACK_DSQ` (E-cores / CCD0 first, keeping P-cores and upper physical cores in uninterrupted deep C3/C6/C10), serves compute/UI from per-LLC `SPREAD_DSQ`s with cross-LLC work stealing, predicts load surges and cool-downs via `util_vel` & `runq_vel`, hands off synchronous IPC directly on the warm waker CPU (zero IPI), anchors crisp UI bursts onto warm C0/C1/C2 cores to dodge 350 µs C3 cold-exit walls, detects multi-thread parallel compute on microsecond 1 via `tgid_par`, and locks sustained compute onto clean physical cores with 22 ms slices and 75% tick-stride bypass.
2. **Workload-normalized online learning** — fits a live online linear power baseline `P̂(u) = P_idle + k·u` so user workload shifts never corrupt CMA-ES, using mirrored antithetic sampling (`+z, -z`) and incumbent drift re-calibration over real watts and in-kernel p99 latency.
3. **Safe hardware sysfs optimizer** — applies reversible, HID-protected tweaks (including `amd-pstate-epp`/`intel_pstate` EPP, ACPI `platform_profile`, and AMD GPU DPM) with single-knob TUI control, snapshot/rollback, A/B watt verification, and `systemd` + `udev` export.

---

## How it works

```
┌──────────────────────────────────────────────────────────────────────────────┐
│ USER SPACE (Rust · ~1.5s online loop + 4-tab TUI + sysfs optimizer)         │
│                                                                              │
│  RAPL Joules + Battery W + hwmon PPT/Temps + C3 Residency + Kernel p99 Hist │
│                                   │                                          │
│                                   ▼                                          │
│   Workload-Normalized Antithetic sep-CMA-ES                                  │
│   [ loss = (Watts − P̂(util)) + latency penalty − C3 bonus ]                 │
│                                   │                                          │
│   atomic double-buffered Q10 weight hot-swap + live AC/thermal pressure      │
└───────────────────────────────────┼──────────────────────────────────────────┘
                                    ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ LINUX KERNEL SPACE (sched_ext eBPF · JIT-compiled native x86_64/ARM64)       │
│                                                                              │
│  18 Q10 features: cpu_util, runq_depth, wake_rate, task_duty, recent_lat,    │
│  active_cpu, smt_sib, sync_wake, pwr_press, task_prio, waker_aff, burst_stab │
│  + tgid_par, cache_hot, periodic, core_cap (P/E), util_vel & runq_vel (d/dt) │
│                                   │                                          │
│                                   ▼                                          │
│   Q10 Residual MLP (18 → 20 ReLU → 4 + Direct W_skip 18→4, 536×3 params)     │
│         │                 │                   │                 │            │
│         ▼                 ▼                   ▼                 ▼            │
│  scx_bpf_cpuperf  Per-LLC Dual DSQs     Dynamic Slice     Neural Cluster     │
│  + Idle-Entry Drop (E-core/CCD0 PACK) (1.2 .. 24 ms)      Width [2..nr_cpus] │
│                                                                              │
│  + 30ns Memoized NN Cache · Zero-IPI Sync IPC · Warm-Core Anchor             │
│  + Zero-Migration Compute Continuation · Adaptive 4× Compute Tick-Stride     │
│  + Per-CPU Scratchpad · Hard Latency Guardrail · 16-bucket Hist · NN X-Ray   │
└──────────────────────────────────────────────────────────────────────────────┘
```

- **Wakeup path** (`select_cpu`): checks a **30 ns Memoized Neural Decision Cache** (reusing cached NN outputs when a steady task wakes within 2 ms under unchanged queue depth, activity, and calm latency — ~35–40% of all wakeups); on cache miss, builds all 18 Q10 features directly into a lock-free per-CPU scratchpad (`nn_scratch_map`), runs the unrolled `dot18_q10` `BTF_FUNC_GLOBAL` Residual MLP (`~0.4 µs`, zero inner kfunc calls, 144 B stack), and applies `cpuperf`, Zero-IPI same-CPU sync IPC handoff (with crisp `cpuperf` floor), instant parallel-group P-core & L3/CCD-local spread (`tgid_par`), hybrid efficiency-ordered golden-core warm packing inside `cluster_width`, and dynamic timeslices (`1.2 .. 24 ms`). Userspace `AppPolicySync` and `wattdog demote` also apply reversible 25 ms per-thread `/proc/<pid>/task/*/timerslack_ns` timer coalescing to quarantined background apps so Electron/chat/telemetry pollers batch into aligned wakeups.
- **Enqueue & dispatch path** (`enqueue`, `dispatch`): Airtight Per-LLC Dual-Tier DSQs (`PACK_DSQ` strictly captures packed/quarantined background pollers restricted to `topo->pack_rank < live_cluster_cap` so sleeping P-cores and upper C3 cores never steal them; sustained multi-ms compute and urgent UI go straight to each CPU's local-LLC `SPREAD_DSQ` with cross-LLC work stealing on multi-CCD/multi-socket systems), plus Zero-Migration Local Compute Continuation (`SCX_DSQ_LOCAL`) when slice-exhausted compute threads have a clean idle-sibling core.
- **Tick path** (`tick`): re-evaluates the Residual MLP on sustained compute phases with **Adaptive Tick-Stride Bypass** (skips 3 of 4 redundant ticks once locked into steady compute with an empty queue, clean sibling, and calm latency), anti-SMT physical-core rebalancing, and hard latency guardrail enforcement.
- **Running/stopping path** (`running`, `stopping`): tracks per-process concurrent thread count (`tgid_active_map`), L1/L2 `last_cpu` hotness, wakeup-interval variance (`ewma_sleep_var_ns`), idle-entry `cpuperf` drop before C-state entry, exact 16-bucket log2 latency histograms, NN X-ray snapshots, and atomic per-PID telemetry.

---

## The in-kernel neural network

### Inputs (18 features, normalized Q10 `0..1024`)

| # | Feature | Meaning |
|---|---|---|
| 0 | `cpu_util` | CPU utilization EWMA with idle-gap decay & in-flight run ramp |
| 1 | `runq_depth` | Combined `PACK_DSQ` + local-LLC `SPREAD_DSQ` pressure |
| 2 | `wake_rate` | Per-CPU wakeup frequency EWMA |
| 3 | `task_duty` | Task duty ratio (short burst → `0`, sustained compute → `1024`) |
| 4 | `recent_lat` | Recent foreground wakeup-to-run scheduling latency (`0..4 ms`) |
| 5 | `active_cpu` | Fraction of system CPUs currently active |
| 6 | `smt_sib` | SMT sibling busy (`1024` = packing avoids waking a C3 core) |
| 7 | `sync_wake` | Genuine `SCX_WAKE_SYNC` or high-priority burst hint |
| 8 | `pwr_press` | Live AC/Battery + CPU thermal headroom pressure from userspace |
| 9 | `task_prio` | Normalized Linux priority weight (`nice +19` → `0`, `0` → `512`, `-20` → `1024`) |
| 10 | `waker_aff` | Waker-core / IPC cache affinity (`1024` = same physical core, `640` = same LLC sync) |
| 11 | `burst_stab` | Sustained multi-ms compute stability (`0` for `<500 µs` micro-bursts, ramps to `1024` at `≥4.5 ms`) |
| 12 | `tgid_par` | Process-group concurrent active threads (`0` = single thread, `1024` = 5+ parallel threads on µs 1) |
| 13 | `cache_hot` | L1/L2 cache hotness on `prev_cpu` (`1024` if ran `<250 µs` ago → `0` at `>4.3 ms`) |
| 14 | `periodic` | Wakeup-interval steadiness (`1024` = clockwork periodic UI/audio/poller timer, `0` = bursty) |
| 15 | `core_cap` | Normalized hardware core capacity (Intel E-core / ARM LITTLE `~400–700`, P-core / homogeneous `1024`) |
| 16 | `util_vel` | Utilization acceleration `d(util)/dt` (`512` = steady, `>512` = ramping up, `<512` = cooling down) |
| 17 | `runq_vel` | Runqueue growth velocity `d(qlen)/dt` (`512` = steady, `>512` = load surge, `<512` = draining) |

### Outputs (4)

| # | Output | Meaning |
|---|---|---|
| 0 | `perf_delta` | Centered at `+512` → mapped into `[perf_min .. perf_max]` for `scx_bpf_cpuperf_set()` + Neural $V^2 f$ controller |
| 1 | `pack_bias` | `> 0` routes into `PACK_DSQ` + efficiency-ordered warm-core packing; `≤ 0` routes into `SPREAD_DSQ` + idle P-cores |
| 2 | `slice_delta` | Centered at `+512` → mapped into `[slice_min .. slice_max]` (`1.2 ms` crisp UI .. `20 ms` coalesced compute) |
| 3 | `cluster_width` | Centered at `+512` → live active core ceiling `[2 .. nr_cpus]` (`2 CPUs` at idle/IPC → `nr_cpus` during parallel compute) |

### Fixed-point Residual MLP details

- Weights are Q10 (`1024 = 1.0`) `s32` values, clamped to `±3.5`.
- **536 parameters total** per regime: `18×20 + 20 + 20×4 + 4 + 4×18` (including the 72-parameter direct linear residual skip matrix `W_skip[4][18]`) × **3 independent regimes** (`IdleLight`, `InteractiveMixed`, `ComputeHeavy`).
- Modular `BTF_FUNC_GLOBAL` BPF subprograms (`wattdog_build_features`, `wattdog_nn_infer`, `wattdog_eval_policy`) backed by a lock-free per-CPU scratchpad (`nn_scratch_map`) and barrier-protected branchless ReLU (`x & ~(x >> 31)`).
- Double-buffered 2-slot BPF array map lets userspace hot-swap specialized regime weights with **zero locks and zero stalls**.
- Starts from a 20-neuron **energy-aware residual prior** (`HighUtil`, `RunqPress`, `LatSens`, `SmtPack`, `BgPack`, `Compute`, `KeepC3`, `AllCore`, `PwrSave`, `HighPrio`, `LowPrioBg`, `BurstSlice`, `IpcLocal`, `Sustained`, `MicroBurst`, `Contention`, `ParGroup`, `CachePin`, `Periodic`, `HybridEco`). Run `wattdog inspect` without root, or `sudo wattdog train --gens 3` to auto-calibrate all 3 regimes directly on your CPU's RAPL + true Compute EDP + kernel p99 histograms.

---

## Online learning with Workload-Normalized Antithetic CMA-ES

The trainer is a pure-Rust **Two-Stage EDP-Aware Antithetic Separable CMA-ES** over all 536 parameters per regime (Stage 1 rapidly adapts the 156 output-head + residual skip weights at `1.65×` std across gens 0–2, then Stage 2 unlocks full 536-param refinement; `ComputeHeavy` directly minimizes true **Energy-Delay Product** `Joules × Wall Time` so compute can never cheat by slowing down):

- **Population `λ = 7`, `μ = 3`**: Candidate 0 is always the best incumbent (elitism + EWMA drift re-calibration so a single lucky idle dip never freezes `best_loss`), followed by 3 exact mirrored pairs `(m + σ·D·z, m − σ·D·z)` for 2× lower gradient variance.
- **Workload-normalized power baseline**: maintains an exponentially weighted online linear regression `P̂(u) = P_idle + k·u` mapping active CPU fraction `u` to expected Watts. Each candidate is scored by its **residual watts** relative to expected draw at that exact utilization, separating real scheduling gains from user workload fluctuations:

  ```
  eff_watts = mean_w + (avg_watts − P̂(active_util))
  loss      = eff_watts
            + 25·excess² + 4·excess      (when p99 > budget)
            + 2.5·guard_trips
            − 0.008·c3_pct
  ```

- **Safety rejection**: if `p99 > 1.5 × budget` or `guard_trips > 4`, the candidate is immediately rejected, the incumbent is restored in the kernel, and `σ` tightens by 15%.

---

## Safety guarantees

- **Zero kernel panics** — runs as a BPF-verified `sched_ext` scheduler, not a kernel module. Exiting (`q` / `Ctrl+C`) or any watchdog trigger immediately hands control back to Linux's stock EEVDF scheduler.
- **Hard no-throttle guardrail** — enforced in both `select_cpu` and `tick`: exceeding `--lat-budget-us` forces full `cpuperf`, physical-core spread, and minimum slice.
- **HID input protection** — USB autosuspend automatically skips any USB class `03` (HID) device, so mice, keyboards, and touchpads never lag or disconnect.
- **Reversible tuning** — original sysfs values are snapshotted to `~/.config/wattdog/sysfs_snapshot.json` (honoring `SUDO_USER` so `wattdog` and `sudo wattdog` share one config dir); `sudo wattdog optimize --restore` restores everything cleanly.

---

## Hardware sysfs & radio optimizer

`wattdog optimize` (and one-command `sudo wattdog endurance`) audits and safely tunes:

- CPU scaling governor (all online cores)
- CPU scaling min frequency floor (`scaling_min_freq` → `cpuinfo_min_freq`, e.g. `1113 MHz → 407 MHz` on `amd-pstate-epp`)
- CPU Energy-Performance Preference (`EPP`: `balance_power` or `power` in Endurance)
- CPU Turbo Boost (`cpufreq/boost` / Intel `no_turbo` — disabled in Endurance to eliminate 1.4V/25W spikes)
- `cpuidle` governor (`menu` → `teo` Timer Events Oriented for deeper/faster C3/C6)
- ACPI firmware `platform_profile` (`balanced` or `low-power` in Endurance)
- AMD GPU DPM (`power_dpm_state`: `balanced`/`battery`, `power_dpm_force_performance_level`: `auto`)
- AMD Panel Adaptive Backlight Management (`panel_power_savings` ABM level 2/3 — saves 0.8–1.8 W on eDP display)
- Wi-Fi radio power save (`iw dev <iface> set power_save on` — saves 0.8–1.5 W idle)
- Idle Bluetooth radio soft-block (strictly skips if any BT device is connected — saves 0.3–0.6 W)
- Automatic >60Hz → 60Hz internal display downshift on battery (Hyprland / wlroots / Sway — no-op on 60Hz-only panels)
- Vendor-agnostic battery charge thresholds (`wattdog battery --limit 80` across ThinkPad, Framework, ASUS, Dell, IdeaPad, MSI, System76, Tuxedo, etc.)
- PCIe Active State Power Management (`ASPM`: `powersupersave`)
- PCI runtime PM (skips host bridges)
- USB autosuspend (HID devices strictly protected)
- Kernel NMI watchdog (`0`)
- HD Audio codec `power_save` & `power_save_controller`
- VM `laptop_mode` (`5`), `dirty_writeback_centisecs` & `dirty_expire_centisecs`
- SATA link power management (`ALPM`)

| Command | Effect |
|---|---|
| `sudo wattdog endurance` | **Max battery hours**: measures baseline W & projected hours, applies all Endurance tweaks (with rollback snapshot), reports W & hours gained (`--run` also attaches the soft core-parking `sched_ext` NN) |
| `wattdog optimize [--endurance]` | Print full categorized audit table (`GOOD` / `TUNE` / `HID-SAFE`) |
| `sudo wattdog optimize --apply [--endurance]` | Snapshot originals, then apply every safe tweak |
| `sudo wattdog optimize --verify [--endurance]` | Measure baseline watts & hours, apply tweaks, measure again, report delta |
| `sudo wattdog optimize --restore` | Restore every sysfs & Wi-Fi knob from the snapshot |
| `wattdog export-systemd [--with-sched] [--endurance]` | Print udev rules + `wattdog-tune.service` (+ optional `wattdog-sched.service`) |

---

## Requirements

- Linux **6.12+** with `CONFIG_SCHED_CLASS_EXT=y` (`ls /sys/kernel/sched_ext`)
- `clang`, `libbpf`, `libelf`, `zlib`
- Rust toolchain, edition 2024 (Rust 1.85+)
- `sudo` / `CAP_BPF + CAP_SYS_ADMIN` to attach the in-kernel scheduler and read RAPL energy counters

`wattdog diagnose`, `wattdog inspect`, `wattdog optimize` (audit), and `wattdog tui --no-sched` all work **without root** — and automatically read `hwmon` APU/GPU PPT power, CPU/GPU/NVMe temperatures, and fan RPM when available.

---

## Build

```bash
# Compiles src/bpf/wattdog.bpf.c automatically via scx_cargo
cargo build --release

# Binary
./target/release/wattdog --help
```

---

## Usage

Global flags (usable with any subcommand):

| Flag | Default | Meaning |
|---|---|---|
| `--weights <PATH>` | `~/.config/wattdog/weights.json` | Saved NN weight profile |
| `--lat-budget-us <US>` | `2000` | p99 scheduling latency budget (hard guardrail) |
| `--profile <MODE>` | `auto` | Power/latency profile: `auto`, `endurance`, `eco`, `balanced`, `performance` |
| `--thermal-policy <MODE>` | `balanced` | Independent fan/thermal policy: `balanced` (78°C trim), `silent` (cool-lap ~62°C / 0 RPM), `performance` (full cooling & max clocks) |
| `--max-temp <°C>` | policy default | Custom CPU temperature ceiling for proportional frequency control |
| `--guided-dvfs` | `false` | Opt-in direct microsecond in-kernel DVFS (`amd_pstate=guided` / `intel_pstate=passive` + `schedutil`; restored on exit) |
| `--no-auto-hz` | `false` | Disable automatic >60Hz → 60Hz panel downshift on battery |

### Quick start

```bash
# 0. One-command MAX BATTERY HOURS mode (measures before/after CPU + BAT0 Watts & hours; 100% reversible)
sudo ./target/release/wattdog endurance
sudo ./target/release/wattdog endurance --run --guided-dvfs

# 1. Per-app milliwatt blame & noisy background poller control (no root needed)
./target/release/wattdog top
./target/release/wattdog demote <PID>
./target/release/wattdog undemote <PID>

# 2. Vendor-agnostic battery health & charge-limit manager
./target/release/wattdog battery
sudo ./target/release/wattdog battery --limit 80

# 3. One-shot hardware power, thermal, C-state & sysfs diagnosis (no root needed)
./target/release/wattdog diagnose
./target/release/wattdog diagnose --json

# 4. Status bar widget output (Waybar / Quickshell / Polybar / eww) & app-rule config
./target/release/wattdog status --waybar
./target/release/wattdog status --json
./target/release/wattdog config --init    # customize exempt_apps, quarantine_apps & thermal_policy

# 5. Launch the 4-tab live TUI + attach in-kernel sched_ext NN + 3-regime CMA-ES
sudo ./target/release/wattdog --thermal-policy silent --max-temp 60

# 5. Install persistently with udev rules + systemd auto AC/Battery daemon
sudo ./target/release/wattdog install --with-sched --dry-run
sudo ./target/release/wattdog install --with-sched
sudo ./target/release/wattdog uninstall --restore

# 6. Auto-calibrate all 3 NN regimes directly on your CPU's RAPL + kernel p99 histograms
sudo ./target/release/wattdog train --gens 3

# 7. Interleaved A/B benchmarks: Stock Linux vs Pure NN (--nn-only) or Full Closed-Loop NN
sudo ./target/release/wattdog bench --profile endurance --nn-only --duration 4 --warmup 0 --rounds 2 --markdown
sudo ./target/release/wattdog bench --profile endurance --duration 4 --warmup 0 --rounds 2 --markdown
```

---

## 4-Tab TUI

| Tab | What it shows |
|---|---|
| `1: Overview` | Live Watts (RAPL + `hwmon` + Battery), session Wh, live A/B Watt delta, thermals/fan, scaled power trace, `cpuperf` / dynamic slice / pack-vs-spread gauges, Antithetic CMA-ES convergence & loss curve, Zero-Throttle proof, C-states, and top wakeup offenders |
| `2: Cores&NN` | **Per-Core Neural Matrix** (live busy dot, CPPC `★` golden-core badges, calibrated $V^2 f$ knee MHz, utilization bar, MHz, `cpuperf`, pack/spread, latency per CPU) + **Live Neural Brain X-Ray** (all 18 Q10 input features with live `▲`/`▼` velocity arrows, all 20 named ReLU hidden neurons, and 4 live outputs including dynamic `cluster_width`) |
| `3: Latency` | Live **16-bucket log2 Scheduling Latency Histogram** (`<16µs` .. `512ms`) color-coded against the guardrail budget + rolling p50/p99 traces |
| `4: Optimize` | Interactive scrollable sysfs table (`↑`/`↓`, `Enter` to apply a single knob, `a` apply all, `r` restore) with full sysfs path & impact detail panel |

### Keybindings

| Key | Action |
|---|---|
| `1`–`4`, `Tab` / `Shift+Tab` | Switch views |
| `p` | Cycle live power profile (`AUTO` / `ECO` / `BALANCED` / `PERF`) |
| `t` | Pause/resume online Antithetic CMA-ES training (pausing locks best weights) |
| `n` | Toggle in-kernel NN on/off (automatically tracks live A/B average Watts) |
| `[` / `]` | Tighten or relax the hard latency guardrail budget live (`±250 µs`) |
| `↑`/`↓` (`j`/`k`), `Enter` | Select and apply a single knob in the Optimize tab |
| `a` / `r` | Apply all safe hardware sysfs tweaks / Restore snapshot |
| `s` / `R` | Save best NN weights / Reset weights & CMA-ES to built-in prior |
| `?` | Toggle keybinding help overlay |
| `q` / `Ctrl+C` | Quit and cleanly detach `sched_ext` back to stock EEVDF |

---

## Benchmarking

`wattdog bench` runs 5 workloads across interleaved Stock ↔ Wattdog rounds (`--rounds N` alternates order to cancel thermal drift) and reports Watts, Total Joules, Wall Time, **Energy-Delay Product (EDP = Joules × Wall Time)**, Deep-C %, p99 latency, and kernel NN counters:

| Workload | What it stresses |
|---|---|
| `idle` | Package C-state residency and background wakeups |
| `interactive-burst` | Timer/wakeup scheduling jitter (p99 overshoot latency) |
| `ipc-pingpong` | Synchronous thread-to-thread wakeup latency (compositor / audio pattern) |
| `compute-fixed` | Fixed parallel compute → real wall time, Joules, and EDP |
| `mixed-bg+ui` | Background batch load + foreground interactive latency probe |

Supports `--nn-only` (disables `DynamicDvfsController` for a 100% pure in-kernel scheduler A/B test with zero sysfs writes), `--markdown`, `--json`, `--rounds`, `--cooldown`, and `--save-weights`.

### Measured results (ThinkPad · AMD Ryzen 7 PRO 5850U · 16 CPUs · Linux 7.2 · 2-round interleaved RAPL pkg)

#### 1. Pure In-Kernel Residual NN v6 (`--nn-only` — ZERO sysfs / governor / boost changes!)

Trained in ~45 s with `sudo wattdog train --profile endurance --gens 3`, then benchmarked with `sudo wattdog bench --nn-only --duration 4 --warmup 0 --rounds 2 --cooldown 2 --markdown` (**exact same clocks, boost, governor, EPP, and platform profile** on Stock Linux EEVDF and Wattdog):

**On AC (full 26 W TDP — 5/5 Clean Sweep on Energy, EDP, and Deep-C3):**

| Workload | Stock EEVDF | Trained NN v6 | Energy Δ | Wall Time Δ | EDP Δ | Deep-C3 Δ |
|---|---:|---:|---:|---:|---:|---:|
| `idle` | 9.51 W | **7.79 W** | **-18.1%** | -0.0% | **-18.1%** | **+11.6 pp** |
| `interactive-burst` | 10.90 W | **8.20 W** | **-24.7%** | +0.0% | **-24.6%** | **+18.3 pp** |
| `ipc-pingpong` | 10.74 W | **7.37 W** | **-31.4%** | +0.0% | **-31.4%** | **+26.3 pp** |
| `compute-fixed` | 27.67 W | **26.65 W** | **-3.9%** | **-0.2% faster** | **-4.1%** | **+14.9 pp** |
| `mixed-bg+ui` | 9.41 W | **7.45 W** | **-20.8%** | +0.0% | **-20.8%** | **+20.2 pp** |

> Kernel NN fast-path: `inferences=180,647` · `cache_hits=103,854` (30 ns) · `tick_skips=7,052` · `ipc_coloc=26,487` · `parked=248,974` · `avg_cluster=3.5 CPUs` (on quiet AC desktop, pure NN also cuts `interactive-burst` p99 `556 → 106 µs (-80.9%)` and `mixed-bg+ui` p99 `504 → 77 µs (-84.7%)`).

**On Battery (11 W low-power TDP — 5/5 Clean Sweep):**

| Workload | Stock EEVDF | Trained NN | Energy Δ | Wall Time Δ | EDP Δ | Deep-C3 Δ | p99 Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| `idle` | 3.38 W | **3.37 W** | **-0.4%** | +0.0% | **-0.4%** | **+1.2 pp** | 0 → 0 µs |
| `interactive-burst` | 3.74 W | **3.44 W** | **-7.9%** | -0.0% | **-8.0%** | **+3.1 pp** | **494 → 372 µs (-24.7%)** |
| `ipc-pingpong` | 4.90 W | **3.40 W** | **-30.6%** | -0.0% | **-30.6%** | **+24.6 pp** | **135 → 101 µs (-25.2%)** |
| `compute-fixed` | 10.89 W | **10.68 W** | **-1.8%** | +0.1% | **-1.7%** | **+14.2 pp** | 0 → 0 µs |
| `mixed-bg+ui` | 3.83 W | **3.52 W** | **-8.1%** | +0.0% | **-8.1%** | **+3.2 pp** | **444 → 293 µs (-34.0%)** |

#### 2. Closed-Loop Neural Wattdog — Endurance (Trained NN v6 + Auto-Calibrated $V^2 f$ Knee & Golden-Core Turbo)

`sudo wattdog bench --profile endurance --duration 4 --warmup 0 --rounds 2 --cooldown 2 --markdown` (AC stock baseline — **5/5 Clean Sweep on Energy, EDP, and Deep-C3**):

| Workload | Stock Linux | Wattdog Endurance | Energy Δ | Wall Time Δ | EDP Δ | Deep-C3 Δ |
|---|---:|---:|---:|---:|---:|---:|
| `idle` | 7.21 W | **4.18 W** | **-42.0%** | +0.0% | **-42.0%** | **+13.8 pp** |
| `interactive-burst` | 7.65 W | **4.28 W** | **-44.0%** | +0.0% | **-44.0%** | **+14.2 pp** |
| `ipc-pingpong` | 9.15 W | **4.11 W** | **-55.1%** | -0.0% | **-55.1%** | **+24.4 pp** |
| `compute-fixed` | 27.39 W | **15.48 W** | **-28.8% (-43.5% W)** | +26.8% | **-10.0%** | **+17.2 pp** |
| `mixed-bg+ui` | 9.63 W | **4.45 W** | **-53.8%** | -0.0% | **-53.9%** | **+15.6 pp** |

> Auto-calibrated Silicon $V^2 f$ Knee Sweep proved on live RAPL that capping multi-core compute at the silicon knee (`70–82%`, ~3.1–3.6 GHz) runs **12–18% faster** with **lower Joules** and **-14% to -22% better EDP** than uncapped `100%` (4.5 GHz) turbo, cutting Endurance compute wall-time overhead in half (`+52.8% → +26.8%`) while hitting **-10.0% EDP**!

#### 3. Closed-Loop Neural Wattdog — Balanced (Faster compute + massive light/mixed savings)

`sudo wattdog bench --profile balanced --duration 4 --warmup 0 --rounds 2 --cooldown 2 --markdown`:

| Workload | Stock Linux | Wattdog Balanced | Energy Δ | Wall Time Δ | EDP Δ | Deep-C3 Δ | p99 Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| `idle` | 3.01 W | **2.74 W** | **-8.9%** | -0.0% | **-8.9%** | **+8.1 pp** | 0 → 0 µs |
| `interactive-burst` | 3.31 W | **2.77 W** | **-16.2%** | -0.0% | **-16.3%** | **+8.0 pp** | **481 → 348 µs (-27.7%)** |
| `ipc-pingpong` | 3.51 W | **2.73 W** | **-22.2%** | -0.0% | **-22.2%** | **+10.7 pp** | **132 → 73 µs (-44.7%)** |
| `compute-fixed` | 10.86 W | 12.85 W | +15.6% | **-2.3% faster** | +12.9% | **+18.5 pp** | 0 → 0 µs |
| `mixed-bg+ui` | 3.97 W | **2.83 W** | **-28.7%** | +0.0% | **-28.6%** | **+11.1 pp** | **416 → 345 µs (-17.1%)** |

---

## Files & persistence

| Path | Contents |
|---|---|
| `~/.config/wattdog/weights.json` | Best `18→20→4+skip` Residual NN profile (version 6, generation, best loss, 3-regime weights). Loaded on startup, saved on `s` / `Ctrl+C` / `wattdog train` |
| `~/.config/wattdog/sysfs_snapshot.json` | Original sysfs values for atomic rollback |

`SUDO_USER` is resolved automatically so `wattdog` and `sudo wattdog` share the same `~/.config/wattdog/` directory. Delete `weights.json` (or press `R` in the TUI) to return to the built-in energy-aware prior.

---

## Architecture layout

- `src/bpf/intf.h` — Shared C/Rust ABI structs (`wattdog_nn_weights`, `wattdog_cpu_topo`, `wattdog_nn_ctrl`, `wattdog_cpu_stats`, `wattdog_pid_stats`)
- `src/bpf/wattdog.bpf.c` — In-kernel `sched_ext` eBPF scheduler, modular `BTF_FUNC_GLOBAL` Q10 Residual MLP (`18→20→4+skip`, `dot18_q10`), 30 ns decision cache, per-CPU scratchpad, per-LLC Dual-Tier DSQs with cross-LLC work stealing, Warm-Core Anchor, Zero-IPI Sync IPC Handoff, periodic timer coalescing, Zero-Migration Compute Continuation, Adaptive Tick-Stride Bypass, latency histogram, and NN X-ray telemetry
- `src/nn.rs` — Q10 quantization, bit-exact Rust residual inference mirror (`infer_detailed`), 20-neuron residual energy-aware prior, power profiles, online linear workload baseline, and Two-Stage EDP-Aware 3-regime Antithetic Separable CMA-ES
- `src/scheduler.rs` — `scx_utils` BPF loader, LLC/SMT/capacity topology mapper, double-buffered atomic weight hot-swapper, live control updater, and per-CPU/histogram/PID reader
- `src/telemetry.rs` — Multi-source power reader (RAPL + Battery + `hwmon` PPT), thermals/fan RPM, per-CPU frequencies & C-states, topology discovery, and `/proc` fallback
- `src/optimize.rs` — Categorized hardware sysfs auditor, HID-safe optimizer (single & batch apply), snapshot/rollback, and systemd/udev exporter
- `src/bench.rs` — Interleaved A/B benchmark suite with EDP, IPC ping-pong, Markdown & JSON export
- `src/tui.rs` — 4-tab `ratatui` systems instrument panel
- `src/main.rs` — CLI (`clap`), headless run loop, and NN inspector

---

## Troubleshooting

- **"sched_ext not supported" / attach fails** — check `ls /sys/kernel/sched_ext` and ensure `CONFIG_SCHED_CLASS_EXT=y` (Linux 6.12+).
- **Verifier error on load** — ensure a recent `clang`/LLVM and `libbpf`/`libelf`/`zlib` dev headers are installed, then rebuild.
- **Power draw shows hwmon or unavailable** — RAPL requires root (`sudo`). Without root, `wattdog` falls back to battery discharge or `hwmon` APU/GPU power (`amdgpu PPT`, `zenpower`, etc.) when available.
- **Mouse/keyboard lag after optimizing** — `wattdog` never autosuspends HID devices; run `sudo wattdog optimize --restore` to revert all sysfs changes instantly.
- **Machine feels sluggish while training** — lower `--lat-budget-us` (or press `[` live in the TUI) or switch profile (`p`) to `BALANCED`/`PERF`.

---

## Development

```bash
# Unit tests (prior regime checks, workload power model, non-stationary CMA-ES, percentiles)
cargo test

# Type-check & release build (BPF skeleton compiled automatically via scx_cargo)
cargo build --release
```

Contributions are welcome via [github.com/frogscooper/wattdog](https://github.com/frogscooper/wattdog).

---

## License

Dual-licensed under MIT or Apache-2.0. The BPF kernel code in `src/bpf/wattdog.bpf.c` is GPL-2.0 as required by Linux kernel `sched_ext` kfuncs.
