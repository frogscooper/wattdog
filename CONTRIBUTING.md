# Contributing to wattdog

Thanks for your interest in improving `wattdog`! Bug reports, benchmark submissions for different CPUs/laptops, documentation improvements, and pull requests are all welcome.

## Prerequisites

- Linux **6.12+** with `CONFIG_SCHED_CLASS_EXT=y` (`ls /sys/kernel/sched_ext`)
- Rust toolchain (edition 2024, Rust **1.85+**)
- Build dependencies:
  - **Arch Linux:** `sudo pacman -S rust clang llvm libbpf libelf zlib pkgconf`
  - **Ubuntu / Debian:** `sudo apt install build-essential clang llvm libbpf-dev libelf-dev zlib1g-dev pkg-config`
  - **Fedora:** `sudo dnf install rust cargo clang llvm libbpf-devel elfutils-libelf-devel zlib-devel pkgconf-pkg-config`

## Building & Testing

The eBPF scheduler (`src/bpf/wattdog.bpf.c`) compiles automatically during `cargo build` via `scx_cargo`.

```bash
# Check formatting
cargo fmt --check

# Lint with warnings treated as errors
cargo clippy --all-targets -- -D warnings

# Run unit tests
cargo test

# Build release binary
cargo build --release
```

Please make sure all four commands pass before opening a pull request.

## Submitting Pull Requests

1. Fork the repository and create a branch from `main`.
2. Keep changes focused and minimal. If modifying BPF code in `src/bpf/wattdog.bpf.c`, keep the shared ABI in `src/bpf/intf.h` and Rust mirror in `src/nn.rs` bit-exact.
3. Verify your change on real hardware when touching `sched_ext`, DVFS, or sysfs logic.
4. Confirm safety invariants:
   - Never autosuspend USB HID (class `03`) devices.
   - Always snapshot original sysfs values before writing so `sudo wattdog optimize --restore` remains reversible.
   - Preserve the hard latency guardrail in both `select_cpu` and `tick`.
5. Run `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test`, and `cargo build --release`.
6. Open a PR describing the change, hardware tested, and before/after measurements if performance or power draw is affected.

## Submitting CPU Benchmarks

Benchmark reports from diverse CPUs (Intel Core Ultra, AMD Ryzen 6000/7000/8000/AI, desktops, servers, ARM64) help validate and improve the built-in SwiGLU-Q10 prior.

Use the **Benchmark Report** issue template (`.github/ISSUE_TEMPLATE/benchmark_report.yml`) and paste the Markdown output from:

```bash
# Optional: calibrate NN weights for your CPU first (~45s)
sudo ./target/release/wattdog train --profile endurance --gens 3

# Pure in-kernel NN comparison (zero sysfs/DVFS changes)
sudo ./target/release/wattdog bench --profile endurance --nn-only --duration 4 --warmup 0 --rounds 2 --cooldown 2 --markdown

# Full closed-loop Endurance comparison
sudo ./target/release/wattdog bench --profile endurance --duration 4 --warmup 0 --rounds 2 --cooldown 2 --markdown
```

Please note whether the system was on **AC** or **Battery** and include your CPU model, kernel version, and distro.

## Licensing

By contributing, you agree that your contributions will be dual-licensed under `MIT OR Apache-2.0` (with changes under `src/bpf/wattdog.bpf.c` licensed under `GPL-2.0` as required by Linux kernel `sched_ext` kfuncs).
