# wattdog

**An in-kernel `sched_ext` eBPF neural network + hardware power profiler & optimizer for Linux.**

![Linux 6.12+](https://img.shields.io/badge/Linux-6.12%2B-2b6cb0)
![sched_ext](https://img.shields.io/badge/sched__ext-eBPF-6b46c1)
![Rust](https://img.shields.io/badge/Rust-edition%202024-b7410e)
![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-22c55e)

`wattdog` runs a quantized fixed-point neural network (`10 → 16 → 3`, Q10 integer arithmetic, 227 parameters) **directly inside the Linux kernel's CPU scheduler**, controlling **direct DVFS (`scx_bpf_cpuperf_set`)**, **LLC/SMT-aware core packing vs. spreading**, and **dynamic timeslice modulation** on every wakeup and tick.

In userspace, a pure-Rust **workload-normalized Antithetic Separable CMA-ES** trainer reads real hardware **RAPL energy counters**, **battery discharge**, and **`hwmon` APU/GPU PPT + thermal sensors** alongside **in-kernel 16-bucket p99 latency histograms** to evolve the weights online — cutting power draw without throttling wall time or interactive responsiveness.

It also ships a **4-tab live systems instrument TUI** (including a **Per-Core Neural Heatmap**, live **Neural Brain X-Ray**, and **16-bucket Latency Histogram**) plus a **HID-safe hardware sysfs optimizer** covering CPU governor/EPP, ACPI `platform_profile`, AMD GPU DPM, PCIe ASPM, PCI runtime PM, USB autosuspend, NMI watchdog, HD Audio powersave, VM dirty writeback/expire, and SATA ALPM, with snapshot/rollback and measured A/B watt verification.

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

1. **In-kernel `sched_ext` NN (`10 → 16 → 3`)** — packs low-pressure background and `nice > 0` tasks onto already-awake physical cores in the same LLC so unused cores stay in deep C3/C6/C10, while immediately spreading, boosting, and preemption-kicking compute bursts and interactive wakeups with adaptive timeslices.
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
│  10 Q10 features: cpu_util (idle-decayed + in-flight), runq_depth,           │
│  wake_rate, task_duty, recent_lat, active_cpu, smt_sib, sync_wake,           │
│  pwr_pressure (AC/Bat + thermal), task_prio (nice weight)                    │
│                                   │                                          │
│                                   ▼                                          │
│       Q10 Fixed-Point MLP (10 → 16 ReLU → 3, 227 params, <1 µs)              │
│             │                      │                      │                  │
│             ▼                      ▼                      ▼                  │
│   scx_bpf_cpuperf_set()   LLC/SMT Core Packing     Dynamic Timeslice         │
│   (direct DVFS hint)      vs. Idle-Core Spread    (1.5 ms UI .. 10 ms batch) │
│                                                                              │
│  + Hard Latency Guardrail (in select_cpu & tick -> instant boost + spread)   │
│  + Preemption Kick for urgent sync/high-prio wakeups behind batch tasks      │
│  + Lock-free 16-bucket log2 latency histogram + NN X-Ray + per-PID LRU       │
└──────────────────────────────────────────────────────────────────────────────┘
```

- **Wakeup path** (`select_cpu`): builds the 10-feature vector (with idle-time utilization decay so waking from sleep never carries stale load), runs the Q10 MLP, and applies `cpuperf`, LLC/SMT-aware pack-vs-spread routing, and dynamic timeslice.
- **Enqueue path** (`enqueue`): fair vtime scheduling with bounded interactive credit and a targeted `SCX_KICK_PREEMPT` when an urgent interactive or high-priority task queues behind a long batch slice.
- **Tick path** (`tick`): accounts for live in-flight run duration so sustained compute phases ramp `cpuperf` and timeslice smoothly while still enforcing the hard latency guardrail.
- **Running/stopping path** (`running`, `stopping`): lock-free per-CPU telemetry, exact 16-bucket log2 wakeup-to-run latency histograms, NN feature/output X-ray snapshots, and atomic per-PID wakeup/runtime tracking.

---

## The in-kernel neural network

### Inputs (10 features, normalized Q10 `0..1024`)

| # | Feature | Meaning |
|---|---|---|
| 0 | `cpu_util` | CPU utilization EWMA with idle-gap decay & in-flight run ramp |
| 1 | `runq_depth` | Global shared DSQ pressure (`8` queued tasks = saturated) |
| 2 | `wake_rate` | Per-CPU wakeup frequency EWMA |
| 3 | `task_duty` | Task duty ratio (short burst → `0`, sustained compute → `1024`) |
| 4 | `recent_lat` | Recent wakeup-to-run scheduling latency (`0..4 ms`) |
| 5 | `active_cpu` | Fraction of system CPUs currently active |
| 6 | `smt_sib` | SMT sibling busy (`1024` = packing avoids waking a C3 core) |
| 7 | `sync_wake` | Synchronous or short-interactive wakeup hint |
| 8 | `pwr_press` | Live AC/Battery + CPU thermal headroom pressure from userspace |
| 9 | `task_prio` | Normalized Linux priority weight (`nice +19` → `0`, `0` → `512`, `-20` → `1024`) |

### Outputs (3)

| # | Output | Meaning |
|---|---|---|
| 0 | `perf_delta` | Centered at `+512` → mapped into `[perf_min .. perf_max]` for `scx_bpf_cpuperf_set()` |
| 1 | `pack_bias` | `> 0` packs onto awake same-LLC cores (C3 savings); `≤ 0` spreads onto idle physical cores |
| 2 | `slice_delta` | Centered at `+512` → mapped into `[slice_min .. slice_max]` (short crisp slices for UI, long coalesced slices for batch/compute) |

### Fixed-point details

- Weights are Q10 (`1024 = 1.0`) `s32` values, clamped to `±3.5`.
- 227 parameters total: `10×16 + 16 + 16×3 + 3`.
- Fused `bpf_for` loop with branchless ReLU (`x & ~(x >> 31)`) — zero hidden stack arrays and minimal BPF verifier complexity.
- Double-buffered 2-slot BPF array map lets userspace hot-swap new weights with **zero locks and zero stalls**.
- Starts from a 16-neuron **energy-aware prior** (`HighUtil`, `RunqPress`, `LatSens`, `SmtPack`, `BgPack`, `Compute`, `KeepC3`, `AllCore`, `PwrSave`, `HighPrio`, `LowPrioBg`, `BurstSlice`, plus 4 specialization units). Run `wattdog inspect` to see its decisions across canonical regimes without root.

---

## Online learning with Workload-Normalized Antithetic CMA-ES

The trainer is a pure-Rust **Antithetic Separable CMA-ES** over all 227 parameters:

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

## Hardware sysfs optimizer

`wattdog optimize` audits and safely tunes:

- CPU scaling governor (all online cores)
- CPU Energy-Performance Preference (`EPP`, audited independently of governor)
- ACPI firmware `platform_profile` (`performance` → `balanced`)
- AMD GPU DPM (`power_dpm_state` & `power_dpm_force_performance_level`)
- PCIe Active State Power Management (`ASPM`)
- PCI runtime PM (skips host bridges)
- USB autosuspend (HID devices strictly protected)
- Kernel NMI watchdog
- HD Audio codec `power_save` & `power_save_controller`
- VM `dirty_writeback_centisecs` & `dirty_expire_centisecs`
- SATA link power management (`ALPM`)

| Command | Effect |
|---|---|
| `wattdog optimize` | Print full categorized audit table (`GOOD` / `TUNE` / `HID-SAFE`) |
| `sudo wattdog optimize --apply` | Snapshot originals, then apply every safe tweak |
| `sudo wattdog optimize --verify` | Measure baseline watts, apply tweaks, measure again, report delta |
| `sudo wattdog optimize --restore` | Restore every knob from the snapshot |
| `wattdog export-systemd [--with-sched]` | Print udev rules + `wattdog-tune.service` (+ optional `wattdog-sched.service`) |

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
| `--profile <MODE>` | `auto` | Power/latency profile: `auto`, `eco`, `balanced`, `performance` |

### Quick start

```bash
# 1. One-shot hardware power, thermal, C-state & sysfs diagnosis (no root needed)
./target/release/wattdog diagnose
./target/release/wattdog diagnose --json

# 2. Inspect Q10 NN decisions & active hidden units across canonical workloads (no root needed)
./target/release/wattdog inspect

# 3. Launch the 4-tab live TUI + attach in-kernel sched_ext NN + online CMA-ES
sudo ./target/release/wattdog

# 4. Run headless in the terminal (saves best weights on Ctrl+C)
sudo ./target/release/wattdog run --profile auto

# 5. Interleaved A/B benchmark: Stock Linux vs Wattdog (Watts, Joules, EDP, Deep-C, p99)
sudo ./target/release/wattdog bench --duration 4 --warmup 10 --rounds 2 --markdown

# 6. Audit, verify, apply, or restore safe hardware sysfs tweaks
./target/release/wattdog optimize
sudo ./target/release/wattdog optimize --verify
sudo ./target/release/wattdog optimize --restore

# 7. Export persistent udev rules + systemd units
./target/release/wattdog export-systemd --with-sched
```

---

## 4-Tab TUI

| Tab | What it shows |
|---|---|
| `1: Overview` | Live Watts (RAPL + `hwmon` + Battery), session Wh, live A/B Watt delta, thermals/fan, scaled power trace, `cpuperf` / dynamic slice / pack-vs-spread gauges, Antithetic CMA-ES convergence & loss curve, Zero-Throttle proof, C-states, and top wakeup offenders |
| `2: Cores&NN` | **Per-Core Neural Matrix** (live busy dot, utilization bar, MHz, `cpuperf`, pack/spread, latency per CPU with physical core IDs) + **Live Neural Brain X-Ray** (all 10 Q10 input features, all 16 named ReLU hidden neurons, and 3 live outputs) |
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

Supports `--markdown`, `--json`, `--rounds`, `--cooldown`, and `--save-weights`.

---

## Files & persistence

| Path | Contents |
|---|---|
| `~/.config/wattdog/weights.json` | Best `10→16→3` NN profile (version, generation, best loss, weights). Loaded on startup, saved on `s` / `Ctrl+C` |
| `~/.config/wattdog/sysfs_snapshot.json` | Original sysfs values for atomic rollback |

`SUDO_USER` is resolved automatically so `wattdog` and `sudo wattdog` share the same `~/.config/wattdog/` directory. Delete `weights.json` (or press `R` in the TUI) to return to the built-in energy-aware prior.

---

## Architecture layout

- `src/bpf/intf.h` — Shared C/Rust ABI structs (`wattdog_nn_weights`, `wattdog_cpu_topo`, `wattdog_nn_ctrl`, `wattdog_cpu_stats`, `wattdog_pid_stats`)
- `src/bpf/wattdog.bpf.c` — In-kernel `sched_ext` eBPF scheduler, fused Q10 `10→16→3` MLP, LLC/SMT core packing, preemption kicks, dynamic timeslicing, latency histogram, and NN X-ray telemetry
- `src/nn.rs` — Q10 quantization, bit-exact Rust inference mirror (`infer_detailed`), 16-neuron energy-aware prior, power profiles, online linear workload baseline, and Antithetic Separable CMA-ES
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
