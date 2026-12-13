# Contributing

Thanks for poking at wattdog. Bug reports, small fixes, and clearer docs are all welcome. Big scheduler changes are welcome too, as long as they stay careful.

## What you need

A normal `cargo test` run needs a recent stable Rust (edition 2024, so 1.85 or newer) plus `clang`, `llvm`, `libbpf`, `libelf`, and `zlib`. Attaching the in-kernel scheduler is a separate step: that needs Linux with `sched_ext` (`/sys/kernel/sched_ext`) and root, or `CAP_BPF`, `CAP_SYS_ADMIN`, and `CAP_PERFMON`.

## Build and test

```bash
cargo test
cargo build --release
./target/release/wattdog --help
```

`cargo test` checks the neural net math, the latency histogram, and a config helper. It does not load a scheduler, and it does not change sysfs.

## Pull requests

- Say what changed, and how you checked it.
- If you change `src/bpf/wattdog.bpf.c`, update the userspace mirror in `src/nn.rs` so the two stay in step.
- Skip benchmark numbers you have not measured. If you include numbers, name the machine and the exact command.
- Sysfs and scheduler changes affect a live machine. Call that out, and keep the restore path working.

## Issues

A short report is enough. The templates ask for the command you ran, what you expected, and `uname -r`. Paste `wattdog diagnose` when the bug is about power or hardware readings.

If you are unsure an idea fits, open an issue before a large patch.
