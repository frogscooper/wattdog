# wattdog

**An in-kernel `sched_ext` eBPF neural network + hardware power profiler & optimizer for Linux.**

`wattdog` runs a quantized fixed-point neural network (`8 → 12 → 2`, Q10 integer arithmetic) **directly inside the Linux kernel's CPU scheduler**, while a Rust userspace trainer reads real hardware **RAPL energy counters** and **in-kernel p99 scheduling latency histograms** to evolve the weights online with **Separable CMA-ES**—cutting power draw without throttling wall time or interactive responsiveness.

---

## How it works

```
┌─────────────────────────────────────────────────────────────────────────┐
│ USER SPACE (Rust · ~1.5s online loop + live TUI + sysfs optimizer)      │
│                                                                         │
│  RAPL Joules + Battery W + C3 Residency + Kernel p99 Latency Histogram  │
│                                  │                                      │
│                                  ▼                                      │
│       Separable CMA-ES  [ loss = Watts + λ·max(0, p99 - budget)² ]      │
│                                  │                                      │
│            atomic double-buffered Q10 weight hot-swap (zero stalls)     │
└──────────────────────────────────┼──────────────────────────────────────┘
                                   ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ LINUX KERNEL SPACE (sched_ext eBPF · JIT-compiled native x86_64/ARM64)  │
│                                                                         │
│  8 live features (CPU util, runq depth, wakeup rate, task duty ratio,   │
│  recent latency, active core ratio, SMT sibling busy, sync-wake hint)   │
│                                  │                                      │
│                                  ▼                                      │
│         Q10 Fixed-Point MLP (8 → 12 ReLU → 2, 134 params, <1 µs)        │
│                   │                                │                    │
│                   ▼                                ▼                    │
│       scx_bpf_cpuperf_set()          Energy-Aware Core Packing          │
│     (direct DVFS/P-state hint)      vs. Latency-First Core Spread       │
│                                                                         │
│  + Hard Latency Guardrail (exceeds budget -> instant boost & spread)    │
│  + Lock-free 16-bucket log2 latency histogram + per-PID wakeup tracker  │
└─────────────────────────────────────────────────────────────────────────┘
```

### Why not just `powertop` or `TLP`?
- **`powertop --auto-tune`** flips sysfs knobs blindly (often breaking USB mice/keyboards), has no persistence, and never checks whether a tweak actually saved watts.
- **`TLP` / `auto-cpufreq`** apply static config heuristics without seeing per-task wakeup patterns or measuring live p99 scheduling latency.
- **Stock `schedutil` + `EEVDF`** spreads light work across idle cores (kicking them out of deep C3/C6 sleep) and reacts purely to utilization rather than real energy-vs-latency tradeoffs.

`wattdog` combines both halves:
1. **In-kernel `sched_ext` NN**: Packs low-pressure background tasks onto already-awake physical cores (SMT siblings / low-index cores) so unused cores stay in deep C-states, while immediately spreading and boosting compute bursts and interactive wakeups.
2. **Closed-loop online learning**: Uses real RAPL Watts and exact in-kernel p50/p95/p99 wakeup-to-run latency to adapt weights to your exact CPU and workload via Separable CMA-ES—starting from a physically grounded energy-aware prior so it's fast from second zero.
3. **Safe hardware sysfs optimizer**: Audits PCIe ASPM, PCI runtime PM, USB autosuspend (**strictly excluding HID mice/keyboards/touchpads**), CPU governor/EPP, NMI watchdog, HD Audio powersave, VM dirty writeback, and SATA ALPM—with automatic snapshot/rollback, measured A/B watt verification, and zero-daemon `systemd` + `udev` export.

---

## Safety guarantees

- **Zero kernel panics**: Runs as a BPF-verified `sched_ext` scheduler, not an out-of-tree kernel module. Pressing `q` or `Ctrl+C`—or any unexpected stall—immediately hands control back to Linux's stock EEVDF scheduler.
- **Hard no-throttle guardrail**: If recent scheduling latency exceeds `--lat-budget-us` (default `2000 µs`), the kernel fast path immediately forces full `cpuperf` + spread, and the online trainer rejects the candidate and reverts to the best incumbent weights.
- **HID input protection**: USB autosuspend automatically skips any device exposing USB class `03` (HID), so mice, keyboards, and trackpads never lag or disconnect.
- **Reversible tuning**: Original sysfs values are snapshotted to `~/.config/wattdog/sysfs_snapshot.json` before any change; `sudo wattdog optimize --restore` puts everything back.

---

## Requirements

- Linux **6.12+** with `CONFIG_SCHED_CLASS_EXT=y` (check `ls /sys/kernel/sched_ext`)
- `clang`, `libbpf`, `libelf`, `zlib`
- Rust toolchain (`cargo`)
- `sudo` / `CAP_BPF + CAP_SYS_ADMIN` to attach the in-kernel scheduler and read RAPL energy counters (`wattdog diagnose` and `wattdog tui --no-sched` also work without root)

---

## Quick start

```bash
# Build release binary (compiles wattdog.bpf.c automatically via scx_cargo)
cargo build --release

# 1. One-shot hardware diagnosis (works without root)
./target/release/wattdog diagnose

# 2. Launch the live TUI + attach the in-kernel sched_ext NN + online CMA-ES
sudo ./target/release/wattdog

# 3. Run headless in the terminal (saves best weights on Ctrl+C)
sudo ./target/release/wattdog run

# 4. Benchmark Stock Linux vs Wattdog In-Kernel NN (Watts, Joules, Wall Time, C3%, p99)
sudo ./target/release/wattdog bench --duration 4 --warmup 10 --markdown

# 5. Audit, measure, apply, or restore safe hardware sysfs tweaks
./target/release/wattdog optimize
sudo ./target/release/wattdog optimize --verify
sudo ./target/release/wattdog optimize --restore

# 6. Export zero-daemon udev rules + systemd unit for persistent tuning
./target/release/wattdog export-systemd
```

### TUI hotkeys
| Key | Action |
|---|---|
| `Tab` | Switch between **Dashboard** and **Hardware Optimize** views |
| `t` | Pause/resume live online CMA-ES training (pausing locks best weights) |
| `n` | Toggle in-kernel NN on/off for live A/B comparison |
| `a` | Apply all safe hardware sysfs optimizations (snapshots originals first) |
| `r` | Restore original sysfs values from snapshot |
| `s` | Save current best NN weights to `~/.config/wattdog/weights.json` |
| `q` | Quit and cleanly detach `sched_ext` back to stock EEVDF |

---

## Architecture layout

- `src/bpf/intf.h` — Shared C/Rust ABI structs (`wattdog_nn_weights`, `wattdog_nn_ctrl`, `wattdog_cpu_stats`, `wattdog_pid_stats`)
- `src/bpf/wattdog.bpf.c` — In-kernel `sched_ext` eBPF scheduler + Q10 MLP inference + core packing + latency histogram + per-PID tracker
- `src/nn.rs` — Fixed-point quantization, bit-exact Rust inference mirror, energy-aware prior, and pure-Rust Separable CMA-ES online trainer
- `src/scheduler.rs` — `scx_utils` BPF loader, SMT sibling topology mapper, double-buffered atomic weight hot-swapper, and kernel stats/latency percentile reader
- `src/telemetry.rs` — RAPL multi-domain watt reader (with wraparound handling), battery power, per-CPU `cpuidle` C-state residency, and `/proc` fallback
- `src/optimize.rs` — Hardware sysfs auditor, HID-safe optimizer, snapshot/rollback, and systemd/udev generator
- `src/bench.rs` — Reproducible Idle / Interactive / Compute / Mixed benchmark harness
- `src/tui.rs` — Live `ratatui` terminal instrument panel

## License

Dual-licensed under MIT or Apache-2.0 (BPF kernel code in `src/bpf/wattdog.bpf.c` is GPL-2.0 as required by Linux kernel `sched_ext` kfuncs).
