<div align="center">

# wattdog

**An in-kernel `sched_ext` eBPF neural network + hardware power profiler & optimizer for Linux.**

[![Version](https://img.shields.io/badge/version-v0.8.0-0ea5e9)](https://github.com/frogscooper/wattdog/releases)
[![CI](https://github.com/frogscooper/wattdog/actions/workflows/ci.yml/badge.svg)](https://github.com/frogscooper/wattdog/actions/workflows/ci.yml)
![Linux 6.12+](https://img.shields.io/badge/Linux-6.12%2B-2b6cb0)
![sched_ext](https://img.shields.io/badge/sched__ext-eBPF-6b46c1)
![Rust](https://img.shields.io/badge/Rust-edition%202024-b7410e)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-22c55e)](#license)

<p>
  <a href="#headline-results">Benchmarks</a> ·
  <a href="#install--quick-start">Install</a> ·
  <a href="#how-it-works">Architecture</a> ·
  <a href="#4-tab-tui">TUI</a> ·
  <a href="CHANGELOG.md">Changelog</a> ·
  <a href="CONTRIBUTING.md">Contributing</a> ·
  <a href="SECURITY.md">Security</a>
</p>

</div>

`wattdog` runs a quantized **Recurrent SwiGLU-Q10 neural network** (669 parameters × 3 regimes, 2.6 KB in L1D) directly inside the Linux kernel's `sched_ext` CPU scheduler to trade CPU frequency, core packing, timeslices, cluster width, and virtual deadlines against real energy draw. In userspace, it closes the loop with **RAPL / `BAT0` / `hwmon` telemetry**, **Paired-Antithetic CMA-ES online learning**, a **reversible HID-safe hardware sysfs optimizer**, and a **4-tab live TUI**.

<p align="center">
  <img src="assets/tui-overview.svg" alt="wattdog 4-tab live TUI showing power draw, C-state residency, top processes, and in-kernel scheduler latency" width="920">
</p>

---

## Headline results

Measured on a ThinkPad (AMD Ryzen 7 PRO 5850U, 16 CPUs, Linux 7.2) across 2-round interleaved Stock EEVDF vs `wattdog` runs.

| Mode | Power Source | Headline Energy Δ | Latency / Speed | Key Metric |
|---|---|---|---|---|
| **Pure NN (`--nn-only`)** | AC (26 W TDP) | **-8.7% to -39.6%** (4/5 wins) | `compute-fixed` **-0.9% faster** (-10.3% EDP)<br>quiet desktop p99 **556 → 106 µs (-80.9%)** | **ZERO sysfs/DVFS/boost changes** |
| **Pure NN (`--nn-only`)** | Battery (11 W) | **-6.1% to -13.3%** (`ipc`, `mixed`) | `ipc-pingpong` p99 **163 → 96 µs (-41.1%)**<br>`mixed-bg+ui` p99 **449 → 273 µs (-39.2%)** | **+14.9 pp Deep-C3** on `ipc-pingpong` |
| **Endurance (Closed-Loop)** | Battery (11 W) | **-15.0% to -19.5% CPU (5/5 sweep)** | `mixed-bg+ui` p99 **482 → 288 µs (-40.2%)**<br>`ipc-pingpong` p99 **parity (162 → 165 µs)** | **`BAT0` 6.37–6.95 W** (-0.90 to -1.14 W)<br>**99.991% pure neural** (`guard=23`) |
| **Endurance (Closed-Loop)** | AC (26 W TDP) | **-21.8% to -51.8% (5/5 sweep)** | `compute-fixed` **-27.6% Joules (-10.8% EDP)** | Auto-calibrated **`V²f` silicon knee** |

<p align="center">
  <img src="assets/benchmarks.svg" alt="Benchmark chart comparing Stock Linux EEVDF vs wattdog energy savings and p99 scheduling latency" width="960">
</p>

---

## Install & quick start

### Requirements

- Linux **6.12+** with `CONFIG_SCHED_CLASS_EXT=y` (verify with `ls /sys/kernel/sched_ext`)
- `clang`, `llvm`, `libbpf`, `libelf`, `zlib`, `pkg-config` (to build from source)
- Rust toolchain, edition 2024 (**Rust 1.85+**)
- `sudo` / `CAP_BPF + CAP_SYS_ADMIN` to attach `sched_ext` and read RAPL energy counters

> `wattdog diagnose`, `wattdog inspect`, `wattdog top`, `wattdog optimize` (audit), `wattdog status`, and `wattdog tui --no-sched` all work **without root**.

### 1. Install dependencies (if building from source)

```bash
# Arch Linux
sudo pacman -S rust clang llvm libbpf libelf zlib pkgconf

# Ubuntu / Debian
sudo apt install build-essential clang llvm libbpf-dev libelf-dev zlib1g-dev pkg-config

# Fedora
sudo dnf install rust cargo clang llvm libbpf-devel elfutils-libelf-devel zlib-devel pkgconf-pkg-config
```

### 2. Install `wattdog`

**Option A — Prebuilt GitHub Release tarball (`x86_64-linux-gnu`)**

```bash
VER=v0.8.0
curl -fsSLO "https://github.com/frogscooper/wattdog/releases/download/${VER}/wattdog-${VER}-x86_64-linux-gnu.tar.gz"
curl -fsSLO "https://github.com/frogscooper/wattdog/releases/download/${VER}/wattdog-${VER}-x86_64-linux-gnu.tar.gz.sha256"
sha256sum -c "wattdog-${VER}-x86_64-linux-gnu.tar.gz.sha256"
tar -xzf "wattdog-${VER}-x86_64-linux-gnu.tar.gz"
sudo install -Dm755 "wattdog-${VER}-x86_64-linux-gnu/wattdog" /usr/local/bin/wattdog
```

**Option B — Ubuntu / Debian (`.deb` package)**

> `.deb` packages are published automatically on releases after `v0.8.0` (or build one locally from a release binary with `bash packaging/deb/build-deb.sh v0.8.0 target/release/wattdog .`).

```bash
VER=v0.9.0
curl -fsSLO "https://github.com/frogscooper/wattdog/releases/download/${VER}/wattdog_${VER#v}_amd64.deb"
curl -fsSLO "https://github.com/frogscooper/wattdog/releases/download/${VER}/wattdog_${VER#v}_amd64.deb.sha256"
sha256sum -c "wattdog_${VER#v}_amd64.deb.sha256"
sudo apt install "./wattdog_${VER#v}_amd64.deb"
```

**Option C — Arch Linux (`PKGBUILD`)**

```bash
git clone https://github.com/frogscooper/wattdog.git

# Prebuilt binary (no Rust/LLVM toolchain needed)
cd wattdog/packaging/aur-bin
makepkg -si

# Or build from source
cd ../aur
makepkg -si
```

**Option D — Nix / NixOS (`flake.nix`)**

```bash
nix run github:frogscooper/wattdog -- diagnose
nix build github:frogscooper/wattdog
```

**Option E — Build from source (`cargo`)**

```bash
git clone https://github.com/frogscooper/wattdog.git
cd wattdog
# Compiles src/bpf/wattdog.bpf.c automatically via scx_cargo
cargo build --release
```

### 3. Quick start

```bash
# 1. One-command MAX BATTERY HOURS mode (measures before/after Watts & hours; 100% reversible)
sudo ./target/release/wattdog endurance
sudo ./target/release/wattdog endurance --run --guided-dvfs

# 2. Per-app milliwatt blame & noisy background poller control (no root needed)
./target/release/wattdog top
./target/release/wattdog demote <PID>
./target/release/wattdog undemote <PID>

# 3. Vendor-agnostic battery health & charge-limit manager
./target/release/wattdog battery
sudo ./target/release/wattdog battery --limit 80

# 4. One-shot hardware power, thermal, C-state & sysfs diagnosis (no root needed)
./target/release/wattdog diagnose
./target/release/wattdog diagnose --json

# 5. Status bar widget output (Waybar / Quickshell / Polybar / eww) & app-rule config
./target/release/wattdog status --waybar
./target/release/wattdog status --json
./target/release/wattdog config --init    # customize exempt_apps, quarantine_apps & thermal_policy

# 6. Launch the 4-tab live TUI + attach in-kernel sched_ext NN + 3-regime CMA-ES
sudo ./target/release/wattdog --thermal-policy silent --max-temp 60

# 7. Install persistently with udev rules + systemd auto AC/Battery daemon
sudo ./target/release/wattdog install --with-sched --dry-run
sudo ./target/release/wattdog install --with-sched
sudo ./target/release/wattdog uninstall --restore

# 8. Auto-calibrate all 3 NN regimes directly on your CPU's RAPL + kernel p99 histograms
sudo ./target/release/wattdog train --gens 3

# 9. Interleaved A/B benchmarks: Stock Linux vs Pure NN (--nn-only) or Full Closed-Loop NN
sudo ./target/release/wattdog bench --profile endurance --nn-only --duration 4 --warmup 0 --rounds 2 --markdown
sudo ./target/release/wattdog bench --profile endurance --duration 4 --warmup 0 --rounds 2 --markdown
```

---

## Table of contents

- [Headline results](#headline-results)
- [Install & quick start](#install--quick-start)
- [Why wattdog?](#why-wattdog)
- [How it works](#how-it-works)
- [The in-kernel neural network](#the-in-kernel-neural-network)
- [Online learning with Paired-Antithetic Noise-Canceling CMA-ES](#online-learning-with-paired-antithetic-noise-canceling-cma-es)
- [Safety guarantees](#safety-guarantees)
- [Hardware sysfs & radio optimizer](#hardware-sysfs--radio-optimizer)
- [Usage & global flags](#usage--global-flags)
- [4-Tab TUI](#4-tab-tui)
- [Benchmarking](#benchmarking)
- [Files & persistence](#files--persistence)
- [Architecture layout](#architecture-layout)
- [Troubleshooting](#troubleshooting)
- [Development & contributing](#development--contributing)
- [License](#license)

---

## Why wattdog?

| Tool | What it does | What it misses |
|---|---|---|
| `powertop --auto-tune` | Flips sysfs knobs blindly | Often breaks USB mice/keyboards, no persistence, never checks whether a tweak actually saved watts |
| `TLP` / `auto-cpufreq` | Static config heuristics | No per-task wakeup patterns, no live p99 scheduling latency, no closed-loop measurement |
| Stock `schedutil` + `EEVDF` | Reacts to CPU utilization | Spreads light work across idle cores (kicking them out of deep C3/C6), ignores real energy-vs-latency tradeoffs |

`wattdog` closes the loop between **scheduling decisions** and **measured energy**:

1. **In-kernel `sched_ext` Recurrent SwiGLU-Q10 NN (`20 → 12×2 Gated → 5 + W_skip`, 669×3 params)** — uses branchless bilinear gating (`ReLU(v) × clamp01(g)`) for true second-order multiplicative feature interactions, per-task recurrent hidden memory (`task_recur`) and slice-exhaustion detection (`cpu_bound`), a learned 5th output (`urgency`) driving continuous Neural Virtual Deadlines (`vdeadline`), per-LLC `SPREAD_DSQ`s with cross-LLC work stealing, Zero-IPI sync IPC handoff, golden-core warm anchoring, and direct `SCX_DSQ_LOCAL_ON` compute dispatch.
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
│  20 Q10 features: cpu_util, runq_depth, wake_rate, task_duty, recent_lat,    │
│  active_cpu, smt_sib, sync_wake, pwr_press, task_prio, waker_aff, burst_stab │
│  + tgid_par, cache_hot, periodic, core_cap, util_vel, runq_vel,              │
│  + cpu_bound (slice exhaustion) & task_recur (per-task recurrent memory!)    │
│                                   │                                          │
│                                   ▼                                          │
│  Recurrent SwiGLU-Q10 (20 → 12×2 Bilinear Gated → 5 + W_skip, 669×3 params)  │
│      │              │               │               │               │        │
│      ▼              ▼               ▼               ▼               ▼        │
│   cpuperf    Per-LLC Dual DSQs  Dynamic Slice  Neural Cluster  Neural vtime  │
│  + IdleDrop  (Golden-Core PACK) (1.0 .. 24ms)   [2..nr_cpus]   Urgency (vdl) │
│                                                                              │
│  + 30ns Memoized NN Cache · Zero-IPI Sync IPC · Direct SCX_DSQ_LOCAL_ON      │
│  + Instant SMT Escape · Adaptive 4× Compute Tick-Stride · 25ms Timer Slack   │
│  + Per-CPU Scratchpad · Hard Latency Guardrail · 16-bucket Hist · NN X-Ray   │
└──────────────────────────────────────────────────────────────────────────────┘
```

- **Wakeup path** (`select_cpu`): checks a **30 ns Memoized Neural Decision Cache** (reusing all 5 cached NN outputs when a steady task wakes within 2 ms under unchanged queue depth, activity, and calm latency — ~35–40% of all wakeups); on cache miss, builds all 20 Q10 features (including `cpu_bound` and closed-loop outcome-feedback recurrent memory `task_recur`) directly into a lock-free per-CPU scratchpad (`nn_scratch_map`), runs the unrolled `dot20_q10` `BTF_FUNC_GLOBAL` SwiGLU-Q10 network (`~0.45 µs`, 12 branchless gated pairs, 408 B / 512 B combined stack), updates the task's recurrent hidden state (also boosted automatically by `wattdog_running` whenever a foreground task waits `>200 µs`), and applies `cpuperf`, Golden-Core Zero-IPI same-CPU sync IPC handoff, instant parallel-group P-core & L3/CCD-local spread (`tgid_par`), hybrid efficiency-ordered 2-golden-core warm UI packing inside `cluster_width`, and dynamic timeslices (`1.2 .. 24 ms`). Userspace `AppPolicySync` and `wattdog demote` also apply reversible 25 ms per-thread `/proc/<pid>/task/*/timerslack_ns` timer coalescing to quarantined background apps so Electron/chat/telemetry pollers batch into aligned wakeups.
- **Enqueue & dispatch path** (`enqueue`, `dispatch`): Airtight Per-LLC Dual-Tier DSQs (`PACK_DSQ` strictly captures packed/quarantined background pollers restricted to `topo->pack_rank < live_cluster_cap` so sleeping P-cores and upper C3 cores never steal them; sustained multi-ms compute and urgent UI go straight to each CPU's local-LLC `SPREAD_DSQ` with cross-LLC work stealing on multi-CCD/multi-socket systems), plus Zero-Migration Local Compute Continuation (`SCX_DSQ_LOCAL`) when slice-exhausted compute threads have a clean idle-sibling core.
- **Tick path** (`tick`): re-evaluates the Recurrent SwiGLU-Q10 network on sustained compute phases with **Adaptive Tick-Stride Bypass** (skips 3 of 4 redundant ticks once locked into steady compute with an empty queue, clean sibling, and calm latency), anti-SMT physical-core rebalancing, and hard latency guardrail enforcement.
- **Running/stopping path** (`running`, `stopping`): tracks per-process concurrent thread count (`tgid_active_map`), L1/L2 `last_cpu` hotness, wakeup-interval variance (`ewma_sleep_var_ns`), idle-entry `cpuperf` drop before C-state entry, exact 16-bucket log2 latency histograms, NN X-ray snapshots, and atomic per-PID telemetry.

---

## The in-kernel neural network

The network is a fixed-point **Recurrent SwiGLU-Q10 Bilinear Gated Residual Network**: `20 → 12×2 Gated Pairs → 5 + W_skip(20→5)` in Q10 integer arithmetic (`1024 = 1.0`, `s32` clamped to `±3.5`), totaling **669 parameters × 3 independent workload regimes** (`IdleLight`, `InteractiveMixed`, `ComputeHeavy`).

### Outputs (5)

| # | Output | Meaning |
|---|---|---|
| 0 | `perf_delta` | Centered at `+512` → mapped into `[perf_min .. perf_max]` for `scx_bpf_cpuperf_set()` + Neural `V²f` controller |
| 1 | `pack_bias` | `> 0` routes into `PACK_DSQ` + golden-core warm packing; `≤ 0` routes into per-LLC `SPREAD_DSQ` + idle P-cores |
| 2 | `slice_delta` | Centered at `+512` → mapped into `[slice_min .. slice_max]` (profile-dependent `1.0–24 ms`: `1.2 ms` crisp UI .. `24 ms` coalesced compute on Auto/Endurance) |
| 3 | `cluster_width` | Centered at `+512` → live active core ceiling `[2 .. nr_cpus]` (`2 CPUs` at idle/IPC → `nr_cpus` during parallel compute) |
| 4 | `urgency` | Learned **Neural Virtual Deadline** (`[-1024 .. +1024]`): advances `vdeadline` up to `-0.5×slice` & triggers preempt kicks for UI/IPC, or defers background pollers up to `+0.5×slice` |

<details>
<summary><strong>All 20 Q10 input features &amp; fixed-point SwiGLU-Q10 implementation details</strong></summary>

#### Inputs (20 features, normalized Q10 `0..1024`)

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
| 18 | `cpu_bound` | Slice-exhaustion vs voluntary-yield EWMA (`1024` = pure ALU compute hog, `0` = voluntarily sleeps/yields) |
| 19 | `task_recur` | Per-task recurrent hidden memory state fed back across wakeups (`0..1024`, prevents PACK↔SPREAD thrashing) |

#### Fixed-point Recurrent SwiGLU-Q10 details

- Weights are Q10 (`1024 = 1.0`) `s32` values, clamped to `±3.5`.
- **669 parameters total** per regime (`2,676 bytes`, fits inside L1D): `24×20 + 24` (12 Value × 12 Gate bilinear pairs) `+ 5×12 + 5 + 5×20` (direct residual skip `W_skip[5][20]`) × **3 independent regimes** (`IdleLight`, `InteractiveMixed`, `ComputeHeavy`).
- Each hidden pair computes `h[j] = (ReLU(v[j]) * clamp01(g[j])) >> 10` using barrier-protected branchless bit-masks (`relu_branchless` + `clamp_gate_branchless`), enabling true second-order multiplicative interactions in 12 loop iterations with zero BPF verifier branch explosion.
- Double-buffered 2-slot BPF array map lets userspace hot-swap specialized regime weights with **zero locks and zero stalls**.
- Starts from a 12-pair **SwiGLU energy-aware residual prior** (`ComputeBst`, `SurgeReact`, `UrgentUI`, `SmtCoal`, `BgQuar`, `DeepC3`, `EcoGate`, `IpcLocal`, `ParAllCore`, `PeriodicUI`, `HighPrio`, `RecurMem`). Run `wattdog inspect` without root, or `sudo wattdog train --gens 3` to auto-calibrate the silicon `V²f` knee + all 3 regimes directly on your CPU's RAPL + true Compute EDP + kernel p99 histograms.

</details>

---

## Online learning with Paired-Antithetic Noise-Canceling CMA-ES

The trainer is a pure-Rust **Paired-Antithetic Two-Stage EDP-Aware Separable CMA-ES** over all 669 parameters per regime (Stage 1 rapidly adapts the 165 output-head + residual skip weights at `1.65×` std across gens 0–2, then Stage 2 unlocks full 669-param SwiGLU refinement; paired differential normalization cancels inter-pair background desktop power spikes; `ComputeHeavy` directly minimizes true **Energy-Delay Product** `Joules × Wall Time` so compute can never cheat by slowing down):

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

See [SECURITY.md](SECURITY.md) for the privilege model and private vulnerability reporting.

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

## Usage & global flags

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

---

## 4-Tab TUI

<p align="center">
  <img src="assets/tui-cores.svg" alt="wattdog Cores & NN tab showing per-core CPPC golden-core badges, calibrated efficiency knee, and live NN decisions" width="920">
</p>

| Tab | What it shows |
|---|---|
| `1: Overview` | Live Watts (RAPL + `hwmon` + Battery), session Wh, live A/B Watt delta, thermals/fan, power trace sparkline, idle C-states, top power-consuming processes (`d`/`u` demote), and scheduler latency/regime summary |
| `2: Cores&NN` | **Per-Core Neural Matrix** (live busy dot, CPPC `★` golden-core badges, calibrated `V²f` efficiency knee MHz, utilization bar, and clock per CPU) + **Live NN Decisions & Strongest Inputs** |
| `3: Latency` | Live **16-bucket log2 Scheduling Latency Histogram** (`<16µs` .. `512ms`) color-coded against the guardrail budget + rolling p50/p99 traces |
| `4: Optimize` | Interactive scrollable sysfs table (`↑`/`↓`, `Enter` to apply a single knob, `a` apply all, `r` restore) with full sysfs path & impact detail panel |

### Keybindings

| Key | Action |
|---|---|
| `1`–`4`, `Tab` / `Shift+Tab` | Switch views |
| `p` | Cycle live power profile (`AUTO` / `ENDUR` / `ECO` / `BALANCED` / `PERF`) |
| `f` | Cycle thermal/fan policy (`BALANCED` / `SILENT` / `PERF`) |
| `e` | Apply all Endurance max-battery-hours tweaks now |
| `t` | Pause/resume online Antithetic CMA-ES training (pausing locks best weights) |
| `n` | Toggle in-kernel NN on/off (automatically tracks live A/B average Watts) |
| `[` / `]` | Tighten or relax the hard latency guardrail budget live (`±250 µs`) |
| `d` / `u` | Quarantine & demote top offender / Undo demotion |
| `↑`/`↓` (`j`/`k`), `Enter` | Select and apply a single knob in the Optimize tab |
| `a` / `r` | Apply all safe hardware sysfs tweaks / Restore snapshot |
| `s` / `R` | Save best NN weights / Reset weights & CMA-ES to built-in prior |
| `?` | Toggle keybinding help overlay |
| `q` / `Ctrl+C` | Quit and cleanly detach `sched_ext` back to stock EEVDF |

---

## Benchmarking

`wattdog bench` runs 5 workloads across interleaved Baseline ↔ Wattdog rounds (`--rounds N` alternates order to cancel thermal drift) and reports Watts (with sample standard deviation `±` when `--rounds >= 2`), Total Joules, Wall Time, **Energy-Delay Product (EDP = Joules × Wall Time)**, Deep-C %, p99 latency, peak temperature / battery Wh delta, full system metadata, an automated **9-knob sysfs audit**, and kernel NN counters:

| Workload | What it stresses |
|---|---|
| `idle` | Package C-state residency and background wakeups |
| `interactive-burst` | Timer/wakeup scheduling jitter (p99 overshoot latency) |
| `ipc-pingpong` | Synchronous thread-to-thread wakeup latency (compositor / audio pattern) |
| `compute-fixed` | Fixed parallel compute → real wall time, Joules, and EDP |
| `mixed-bg+ui` | Background batch load + foreground interactive latency probe |

Supports `--nn-only` (disables `DynamicDvfsController` for a pure in-kernel scheduler A/B test with automated sysfs immutability verification), `--cmd` / `--prepare-cmd` (real-world workloads), `--baseline-scx` / `--baseline-label` (head-to-head scheduler comparisons), `--markdown`, `--json`, `--rounds`, `--cooldown`, and `--save-weights`.

```bash
# Real-world workload A/B (measures wall time, Joules, EDP, peak °C, and battery Wh delta)
sudo wattdog bench --profile endurance --cmd "cargo build --release" --prepare-cmd "cargo clean" --rounds 3 --cooldown 5 --markdown

# Head-to-head against another sched_ext scheduler (pure scheduler A/B)
sudo wattdog bench --profile endurance --nn-only --baseline-scx "scx_lavd --autopower" --rounds 3 --cooldown 2 --markdown

# Head-to-head with TLP or power-profiles-daemon active
sudo wattdog bench --profile endurance --baseline-label "EEVDF + TLP" --rounds 3 --cooldown 2 --markdown
```

### Methodology & verification

- **Interleaved alternation:** Even rounds run `Baseline → Wattdog`, odd rounds run `Wattdog → Baseline` with `--cooldown` pauses between runs to cancel thermal soak and battery-voltage drift.
- **Variance reporting:** Runs with `--rounds >= 2` report sample standard deviation (`± σ`) alongside the mean, plus min/max tracking in `--json`.
- **Automated 9-knob sysfs audit:** Before, during (across every Wattdog round, checking per-core `scaling_min_freq` and `scaling_max_freq` ranges so asymmetric golden-core caps are never hidden), and after the benchmark, `wattdog bench` snapshots `scaling_driver`, `governor`, `epp`, `boost`, `scaling_min_freq`, `scaling_max_freq`, `cpuidle_governor`, `platform_profile`, and `abm_level`. Every `--markdown` / `--json` report verifies whether `--nn-only` truly made **0 sysfs changes** and whether closed-loop runs restored cleanly on exit.
- **Environment logging:** Each report automatically records CPU model, logical CPU count, Linux kernel version, AC/Battery state, power measurement source (`RAPL` / `BAT0` / `hwmon`), start/end CPU temperature, display backlight %, and Wi-Fi power-save state.

### Reading the trade-offs (honest caveats)

- **`Balanced` · `compute-fixed` (`+15.6%` energy / `-2.3%` wall time):** `balanced` intentionally leaves turbo boost unlocked to favor throughput; switch to `endurance` when you want minimum-EDP `V²f` silicon-knee capping.
- **`Endurance AC` · `compute-fixed` (`-27.6%` Joules / `+23.8%` wall time / `-10.8%` EDP):** caps sustained multi-core compute at the measured `V²f` efficiency knee (`82%`, 3.6 GHz) — trading wall time for `-40.5%` Watts and better Energy-Delay Product.
- **Pure NN (`--nn-only`) · `mixed-bg+ui` AC (`+2.7%` energy) & `interactive-burst` Battery (`+9.2%` energy):** with zero DVFS/governor changes, keeping golden anchor cores warm trades a few tenths of a watt to slash p99 latency (`-84.7%` on quiet AC desktop; `-10.6%` on battery). Closed-loop `Endurance` flips both to `-17.4%` to `-22.7%` energy *and* lower p99.

> **Hardware validation scope:** All published tables below were measured on a single machine (**ThinkPad · AMD Ryzen 7 PRO 5850U · 16 CPUs · Linux 7.2**). Community reports from additional CPUs (especially Intel Core Ultra hybrid P/E, AMD Ryzen 7000/8000/AI, and desktops), real-world `--cmd` workloads, and `--baseline-scx` / TLP / PPD comparisons are very welcome!

Want to share results from your CPU/laptop? Run `wattdog bench --rounds 3 --markdown` and submit it via the [Benchmark Report issue template](.github/ISSUE_TEMPLATE/benchmark_report.yml).

<details>
<summary><strong>Full measured benchmark tables (ThinkPad · AMD Ryzen 7 PRO 5850U · 16 CPUs · Linux 7.2 · 2-round interleaved)</strong></summary>

#### 1. Pure In-Kernel Recurrent SwiGLU-Q10 NN v7.1 (`--nn-only` — ZERO sysfs / governor / boost changes!)

Trained in ~45 s with `sudo wattdog train --profile endurance --gens 3`, then benchmarked with `sudo wattdog bench --nn-only --duration 4 --warmup 0 --rounds 2 --cooldown 2 --markdown` (**exact same clocks, boost, governor, EPP, and platform profile** on Stock Linux EEVDF and Wattdog):

**On AC (full 26 W TDP — Pure Compute beats Stock on BOTH Speed (-0.9%) AND Energy (-9.4% / -10.3% EDP / +33.3 pp Deep-C3)!):**

| Workload | Stock EEVDF | Recurrent SwiGLU v7 | Energy Δ | Wall Time Δ | EDP Δ | Deep-C3 Δ |
|---|---:|---:|---:|---:|---:|---:|
| `idle` | 10.16 W | **9.28 W** | **-8.7%** | +0.0% | **-8.7%** | **+18.7 pp** |
| `interactive-burst` | 12.88 W | **7.78 W** | **-39.6%** | +0.0% | **-39.6%** | **+29.0 pp** |
| `ipc-pingpong` | 9.33 W | **6.40 W** | **-31.4%** | -0.0% | **-31.4%** | **+20.8 pp** |
| `compute-fixed` | 28.10 W | **25.70 W** | **-9.4%** | **-0.9% faster** | **-10.3%** | **+33.3 pp** |
| `mixed-bg+ui` | 7.96 W | 8.18 W | +2.7% | -0.0% | +2.7% | **+11.3 pp** |

> Kernel NN fast-path: `inferences=154,519` · `cache_hits=79,718` (30 ns) · `tick_skips=8,230` · `ipc_coloc=29,654` · `parked=201,037` (on quiet AC desktop, pure NN also cuts `interactive-burst` p99 `556 → 106 µs (-80.9%)` and `mixed-bg+ui` p99 `504 → 77 µs (-84.7%)`).

**On Battery (11 W low-power TDP — Pure NN v7.1 `--nn-only`, ZERO sysfs/DVFS changes):**

| Workload | Stock EEVDF | Pure NN v7.1 | Energy Δ | Deep-C3 Δ | p99 Latency |
|---|---:|---:|---:|---:|---:|
| `interactive-burst` | 3.41 W | 3.72 W | +9.2% | **+0.8 pp** | **423 → 378 µs (-10.6%)** |
| `ipc-pingpong` | 3.55 W | **3.34 W** | **-6.1%** | **+14.9 pp** | **163 → 96 µs (-41.1%)** |
| `compute-fixed` | 12.23 W | **12.11 W** | **-0.6%** | -1.1 pp | 0 → 0 µs (`-0.3% EDP`) |
| `mixed-bg+ui` | 3.68 W | **3.19 W** | **-13.3%** | **+2.2 pp** | **449 → 273 µs (-39.2%)** |

> Quiet-round battery `idle` measured **3.04 W vs 3.09 W** (`88.2% vs 81.1%` Deep-C3); `avg_cluster=3.3 CPUs`.

#### 2. Closed-Loop Neural Wattdog — Endurance (Recurrent SwiGLU v7.1 + Auto-Calibrated `V²f` Knee & Golden-Core Turbo)

`sudo wattdog bench --profile endurance --duration 4 --warmup 0 --rounds 2 --cooldown 2 --markdown`

**On Battery (11 W low-power TDP — 5/5 Clean Energy Sweep, 99.991% Pure Neural Control `guard=23`, Whole-Laptop `BAT0` `6.37–6.95 W`):**

| Workload | Stock CPU / Sys | Endurance CPU / Sys | Energy Δ | Deep-C3 Δ | p99 Latency |
|---|---:|---:|---:|---:|---:|
| `idle` | 3.28 W / 7.41 W | **2.78 W / 6.44 W** | **-15.2%** | **+1.5 pp** | 0 → 0 µs |
| `interactive-burst` | 3.51 W / 7.32 W | **2.90 W / 6.42 W** | **-17.4%** | -0.8 pp | **464 → 388 µs (-16.4%)** |
| `ipc-pingpong` | 3.61 W / 7.31 W | **2.92 W / 6.40 W** | **-19.0%** | **+8.2 pp** | 162 → 165 µs (parity!) |
| `compute-fixed` | 12.26 W / 7.54 W | **7.48 W / 6.78 W** | **-15.0% (-39% W)** | **+4.6 pp** | 0 → 0 µs |
| `mixed-bg+ui` | 3.63 W / 8.09 W | **2.93 W / 6.95 W** | **-19.5%** | **+2.7 pp** | **482 → 288 µs (-40.2%)** |

> Kernel NN fast-path (`Endurance` battery): `inferences=249,524` · `cache_hits=104,171` · `tick_skips=20,238` · `ipc_coloc=46,904` · `parked=297,200` · **`guard=23` (150× drop from 3,471 — 99.991% pure neural)** · `avg_cluster=3.2 CPUs`.

**On AC (full 26 W TDP — 5/5 Clean Sweep on Energy, EDP, and Deep-C3):**

| Workload | Stock Linux | Wattdog Endurance | Energy Δ | Wall Time Δ | EDP Δ | Deep-C3 Δ |
|---|---:|---:|---:|---:|---:|---:|
| `idle` | 7.23 W | **5.65 W** | **-21.8%** | +0.0% | **-21.8%** | **+6.7 pp** |
| `interactive-burst` | 9.20 W | **6.55 W** | **-28.8%** | +0.0% | **-28.8%** | **+9.8 pp** |
| `ipc-pingpong` | 10.95 W | **5.28 W** | **-51.8%** | +0.0% | **-51.8%** | **+19.2 pp** |
| `compute-fixed` | 27.82 W | **16.54 W** | **-27.6% (-40.5% W)** | +23.8% | **-10.8%** | **+14.1 pp** |
| `mixed-bg+ui` | 9.44 W | **7.30 W** | **-22.7%** | -0.0% | **-22.7%** | **+5.3 pp** |

> Auto-calibrated Silicon `V²f` Knee Sweep proved on live RAPL (both AC and Battery) that capping multi-core compute at the silicon knee (`82%`, 3.6 GHz) runs **faster** (`0.43 s` vs `0.45 s` AC; `0.70 s` vs `0.71 s` battery) with **lower Joules** and **better EDP** than uncapped `100%` (4.5 GHz) turbo, slashing Endurance compute wall-time overhead (`+52.8% → +23.8%`, `1.22 s` in round 2) while hitting **-10.8% EDP**!

#### 3. Closed-Loop Neural Wattdog — Balanced (Faster compute + massive light/mixed savings)

`sudo wattdog bench --profile balanced --duration 4 --warmup 0 --rounds 2 --cooldown 2 --markdown`:

| Workload | Stock Linux | Wattdog Balanced | Energy Δ | Wall Time Δ | EDP Δ | Deep-C3 Δ | p99 Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| `idle` | 3.01 W | **2.74 W** | **-8.9%** | -0.0% | **-8.9%** | **+8.1 pp** | 0 → 0 µs |
| `interactive-burst` | 3.31 W | **2.77 W** | **-16.2%** | -0.0% | **-16.3%** | **+8.0 pp** | **481 → 348 µs (-27.7%)** |
| `ipc-pingpong` | 3.51 W | **2.73 W** | **-22.2%** | -0.0% | **-22.2%** | **+10.7 pp** | **132 → 73 µs (-44.7%)** |
| `compute-fixed` | 10.86 W | 12.85 W | +15.6% | **-2.3% faster** | +12.9% | **+18.5 pp** | 0 → 0 µs |
| `mixed-bg+ui` | 3.97 W | **2.83 W** | **-28.7%** | +0.0% | **-28.6%** | **+11.1 pp** | **416 → 345 µs (-17.1%)** |

</details>

---

## Files & persistence

| Path | Contents |
|---|---|
| `~/.config/wattdog/weights.json` | Best `20→12×2(SwiGLU)→5+skip` Recurrent NN profile (version 7, generation, best loss, 3-regime weights, calibrated `V²f` knee). Loaded on startup, saved on `s` / `Ctrl+C` / `wattdog train` |
| `~/.config/wattdog/sysfs_snapshot.json` | Original sysfs values for atomic rollback |
| `~/.config/wattdog/config.json` | Optional app rules (`exempt_apps`, `quarantine_apps`), default profile, and thermal policy |

`SUDO_USER` is resolved automatically so `wattdog` and `sudo wattdog` share the same `~/.config/wattdog/` directory. Delete `weights.json` (or press `R` in the TUI) to return to the built-in energy-aware prior.

---

## Architecture layout

- `src/bpf/intf.h` — Shared C/Rust ABI structs (`wattdog_nn_weights`, `wattdog_cpu_topo`, `wattdog_nn_ctrl`, `wattdog_cpu_stats`, `wattdog_pid_stats`)
- `src/bpf/wattdog.bpf.c` — In-kernel `sched_ext` eBPF scheduler, modular `BTF_FUNC_GLOBAL` Recurrent SwiGLU-Q10 NN (`20→12×2→5+skip`, `dot20_q10`), Learned Neural Virtual Deadlines (`out[4]: urgency`), 30 ns decision cache, per-CPU scratchpad, per-LLC Dual-Tier DSQs with cross-LLC work stealing, Warm-Core Anchor, Zero-IPI Sync IPC Handoff, Direct `SCX_DSQ_LOCAL_ON` & Instant SMT Escape, Adaptive Tick-Stride Bypass, latency histogram, and NN X-ray telemetry
- `src/nn.rs` — Q10 quantization, bit-exact Rust Recurrent SwiGLU-Q10 mirror (`infer_detailed`), 12-pair bilinear gated energy-aware prior, power profiles, online linear workload baseline, and Paired-Antithetic Two-Stage EDP-Aware 3-regime Separable CMA-ES
- `src/scheduler.rs` — `scx_utils` BPF loader, LLC/SMT/capacity topology mapper, double-buffered atomic weight hot-swapper, live control updater, and per-CPU/histogram/PID reader
- `src/telemetry.rs` — Multi-source power reader (RAPL + Battery + `hwmon` PPT), thermals/fan RPM, per-CPU frequencies & C-states, topology discovery, and `/proc` fallback
- `src/optimize.rs` — Categorized hardware sysfs auditor, HID-safe optimizer (single & batch apply), snapshot/rollback, and systemd/udev exporter
- `src/dvfs.rs` — Closed-loop dynamic DVFS, `V²f` silicon knee enforcement, thermal/fan policy control, and opt-in `--guided-dvfs`
- `src/battery.rs` — Vendor-agnostic battery health & charge-limit manager
- `src/config.rs` — User configuration loader & live `AppPolicySync` (exempt/quarantine rules + reversible timer-slack coalescing)
- `src/install.rs` — Persistent `udev` + `systemd` installer and uninstaller
- `src/bench.rs` — Interleaved A/B benchmark suite with EDP, IPC ping-pong, live `V²f` knee sweep, Markdown & JSON export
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

## Development & contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development workflow, coding checks, PR guidelines, and how to submit benchmarks. See [CHANGELOG.md](CHANGELOG.md) for release history.

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
cargo build --release
```

Contributions and hardware benchmark reports are welcome via [github.com/frogscooper/wattdog](https://github.com/frogscooper/wattdog).

---

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE). The BPF kernel code in `src/bpf/wattdog.bpf.c` is [GPL-2.0](LICENSE-GPL-2.0) as required by Linux kernel `sched_ext` kfuncs.
