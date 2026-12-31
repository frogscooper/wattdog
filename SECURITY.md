# Security Policy

## Supported Versions

Security fixes are applied on `main` and shipped in the latest tagged release.

| Version | Supported |
|---|---|
| `main` / latest release (`v0.8.0+`) | Yes |
| Older releases | No |

## Privilege & Kernel Safety Model

Because `wattdog` interacts with Linux `sched_ext` and hardware power knobs, it is designed to minimize blast radius and keep every system change reversible:

- **Unprivileged commands** — `wattdog diagnose`, `wattdog inspect`, `wattdog top`, `wattdog optimize` (audit mode), `wattdog status`, and `wattdog tui --no-sched` run **without root**.
- **Privileged operations** — attaching `sched_ext` and reading RAPL energy counters require `CAP_BPF` + `CAP_SYS_ADMIN` (typically `sudo`). Sysfs optimization and battery threshold writes require root.
- **No kernel module** — the in-kernel scheduler (`src/bpf/wattdog.bpf.c`) runs as a BPF-verified `sched_ext` program, not an out-of-tree kernel module. Exiting (`q` / `Ctrl+C`) or triggering the kernel `sched_ext` watchdog automatically falls back to stock Linux EEVDF.
- **Hardware protection & reversibility** — USB autosuspend skips class `03` (HID) devices (keyboards, mice, touchpads), Bluetooth soft-blocking skips when any device is connected, and original sysfs values are snapshotted to `~/.config/wattdog/sysfs_snapshot.json` (honoring `SUDO_USER`) so `sudo wattdog optimize --restore` reverts changes cleanly.
- **Shell command execution in benchmarks** — `wattdog bench --cmd`, `--prepare-cmd`, and `--baseline-scx` execute user-supplied commands via `sh -c`; treat those flags as equivalent to running the command directly with the invoking user's privileges.

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities (such as privilege escalation, command injection, unsafe sysfs writes, or BPF verifier/crash issues).

Report vulnerabilities privately through GitHub Security Advisories:

https://github.com/frogscooper/wattdog/security/advisories/new

Include as much of the following as you can:
- `wattdog` version or commit SHA
- Linux kernel version and CPU/hardware model
- Minimal reproduction steps or proof of concept
- Impact assessment (e.g., local privilege escalation, denial of service, hardware setting persistence)

You should receive an acknowledgment and triage update as soon as practical, and coordinated disclosure will follow once a fix is ready.
