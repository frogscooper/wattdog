# Changelog

All notable changes to `wattdog` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.8.0] - 2026-12-24

### Changed
- Streamlined the 4-tab `ratatui` TUI for cleaner readability and lower visual noise across Overview, Cores & NN, Latency, and Optimize views.
- Refined scheduler, neural network, benchmark, DVFS, telemetry, battery, config, install, and CLI modules for maintainability and warning-free compilation (`cargo clippy --all-targets -- -D warnings` and `cargo fmt --check`).
- Overhauled `README.md` with benchmark charts, TUI preview visuals, distro-specific install instructions, collapsible reference tables, and standard open-source community files.

### Added
- `LICENSE-MIT`, `LICENSE-APACHE`, `CHANGELOG.md`, `CONTRIBUTING.md`, and structured GitHub issue templates for bug reports and CPU benchmarks.
- GitHub Actions CI workflow (`.github/workflows/ci.yml`), automated release tarball workflow (`.github/workflows/release.yml`), and Arch Linux AUR recipe (`packaging/aur/PKGBUILD`).
- README visual assets in `assets/` (`benchmarks.svg`, `tui-overview.svg`, `tui-cores.svg`).

## [0.7.1] - 2026-12-10

### Changed
- Refined **Recurrent SwiGLU-Q10 NN v7.1** with outcome-feedback recurrence, golden-core IPC/UI anchoring, `nice +19` gating, and smooth p99 CMA-ES loss (reducing guardrail trips from `3,471` down to `23` across `249,524` inferences — 99.991% pure neural control).
- Polished README headline numbers and interleaved NN v7.1 benchmark results across AC and battery.

### Added
- **NN v7.0 / v7.1** in-kernel Recurrent SwiGLU-Q10 bilinear gated residual network (`20 -> 12x2 -> 5 + W_skip`, 669 parameters x 3 workload regimes, 2.6 KB in L1D).
- Learned 5th output (`urgency`) driving continuous Neural Virtual Deadlines (`vdeadline`).
- Two-stage **Paired-Antithetic Noise-Canceling Separable CMA-ES** trainer with EDP-aware `ComputeHeavy` loss.
- Reversible 25 ms timer-slack coalescing for quarantined background apps and multi-CCD L3 spread locality.
- Zero-energy-cost speedups: CPPC golden-core ranking (`★`), asymmetric turbo, live RAPL silicon `V²f` minimum-EDP knee sweep, and sticky direct `SCX_DSQ_LOCAL_ON` compute dispatch.
- TUI badges for golden cores, calibrated `V²f` knee MHz, and velocity indicators.

## [0.6.0] - 2026-12-09 (pre-tag history)

### Added
- In-kernel NN v6 (`18 -> 20 -> 4 + skip`) with per-LLC `SPREAD_DSQ`s, utilization/runqueue velocity features (`util_vel`, `runq_vel`), and foreground guardrail.
- Unrolled `dot16_q10` (~0.4 µs) inference, 30 ns memoized neural decision cache, airtight `PACK_DSQ`, and composite Idle+IPC training.

## [0.5.0] - 2026-12-08 (pre-tag history)

### Added
- NN v5 Residual MLP (`16 -> 20 -> 4 + skip`), hybrid P/E efficiency-ordered packing, `tgid` concurrency tracking, periodic coalescing, adaptive tick-stride bypass, and EDP-aware training.
- Dual-tier DSQs, warm-core anchor, zero-IPI sync IPC handoff, and neural `V²f` controller.
- Per-app policy configuration (`config.json`), independent `ThermalPolicy` (`silent` / `balanced` / `performance`), Waybar/status-bar output (`wattdog status`), and multi-rfkill Bluetooth handling.
- Ultra-idle power tweaks: GPU low-clock floor, `vm.stat_interval`, NMI watchdog, `pcieport` runtime PM, compositor blur eco, SMT sibling parking, and boot cmdline tips.
- In-kernel background quarantine, 3-regime CMA-ES bank, opt-in `--guided-dvfs`, vendor-agnostic battery charge-limit manager (`wattdog battery`), `wattdog top` / `demote` / `undemote`, and `wattdog install` / `uninstall`.
- Endurance max-battery-hours mode, whole-system `BAT0` breakdown, live AC/battery auto-switching, and low-battery reserve.
- Initial `sched_ext` eBPF neural network scheduler, hardware sysfs optimizer, and 4-tab TUI.

[Unreleased]: https://github.com/frogscooper/wattdog/compare/v0.8.0...HEAD
[0.8.0]: https://github.com/frogscooper/wattdog/compare/v0.7.1...v0.8.0
[0.7.1]: https://github.com/frogscooper/wattdog/releases/tag/v0.7.1
