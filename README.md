# wattdog

````
             _   _      _
__ __ ____ _| |_| |_ __| |___  __ _
\ V  V / _` |  _|  _/ _` / _ \/ _` |
 \_/\_/\__,_|\__|\__\__,_\___/\__, |
                              |___/
````

wattdog is a small Linux watchdog for watts. It shows how the machine is ticking, which processes keep waking the CPU, and which hardware knobs are still sitting on their defaults. If you ask it to change something, it keeps the old values so you can put them back.

On a kernel with [sched_ext](https://github.com/sched-ext/scx), the same program can also run a tiny fixed-point neural net inside the CPU scheduler. It packs quiet work onto fewer cores, and it steps aside when you quit.

[![MIT license](https://img.shields.io/badge/license-MIT-22c55e)](LICENSE)
[![CI](https://img.shields.io/github/actions/workflow/status/frogscooper/wattdog/ci.yml)](https://github.com/frogscooper/wattdog/actions/workflows/ci.yml)
[![Rust 1.85+](https://img.shields.io/badge/rust-1.85%2B-dea584?logo=rust&logoColor=white)](https://www.rust-lang.org)
[![Linux sched_ext](https://img.shields.io/badge/linux-sched__ext-2f81f7)](https://github.com/sched-ext/scx)
[![GitHub stars](https://img.shields.io/github/stars/frogscooper/wattdog)](https://github.com/frogscooper/wattdog/stargazers)

## Why you might want it

- You want a checkup that reads the governor, idle state, thermals, and the processes making noise, without installing a pile of tools.
- You want power tweaks you can undo. USB autosuspend skips mice, keyboards, and touchpads (USB class `03`).
- You want a one-line status, or JSON, for Waybar, Quickshell, Polybar, or eww.
- You want to try a sched_ext scheduler that already has a terminal UI, a latency budget, and a way to train weights on your own readings.

The examples further down were captured with wattdog 0.7.1 on a 4-CPU virtual machine. That guest has no battery, no RAPL energy counters, and no `/sys/kernel/sched_ext`. The empty readings are the real output from that machine. A laptop with those sensors fills the same commands in.

## Features

Without attaching a scheduler:

- `diagnose` prints CPUs, frequency driver, governor, idle governor, C-states, thermals when hwmon has them, and the busiest processes.
- `top` ranks processes by an estimated milliwatt share plus wakeup rate.
- `status` prints one line, Waybar JSON (`--waybar`), or a flat JSON object (`--json`).
- `battery` reads health, cycles, and charge thresholds when the kernel exposes them.
- `optimize` audits sysfs knobs. With no flags it only prints. `--apply` writes, after saving a snapshot. `--restore` puts the snapshot back.
- `endurance` applies a stronger battery-hours set (turbo off, a low energy-performance preference, and similar knobs when they exist) and can measure before and after.
- `config` reads and writes `~/.config/wattdog/config.json`.
- `inspect` runs the built-in neural net on a handful of made-up workloads. No root, no scheduler.
- `demote` / `undemote` set nice `+19` and `SCHED_IDLE` on a pid, and set a 25 ms timer slack. `undemote` puts nice `0` and `SCHED_OTHER` back.
- `export-systemd` prints udev rules and a systemd unit. `install` / `uninstall` put them on the system.

With root and a sched_ext kernel:

- `tui` (the default command) is a four-tab UI: Overview, Cores&NN, Latency, Optimize. It attaches the scheduler when it can.
- `run` stays attached until Ctrl+C, then drops the scheduler so the stock one takes over.
- `train` adapts three weight sets on the live machine with a separable CMA-ES search.
- `bench` runs a few workloads under stock Linux and under wattdog, and prints watts, joules, time, and latency. Results belong to the machine you run it on.

## Requirements

To build:

- Rust 1.85 or newer (the crate uses edition 2024). This tree was built with rustc 1.100.1.
- `clang`, `llvm`, `pkg-config`, and the `libbpf`, `libelf`, and `zlib` development headers.

To attach the scheduler:

- A Linux kernel built with sched_ext. The interface arrived in 6.12 (`CONFIG_SCHED_CLASS_EXT`). Check that `/sys/kernel/sched_ext` exists. The examples below were taken on a kernel that prints `6.12` and still has no such directory.
- Root, or `CAP_BPF`, `CAP_SYS_ADMIN`, and `CAP_PERFMON`.

`diagnose`, `top`, `status`, `inspect`, `battery`, `config`, and an `optimize` audit run without that. Package RAPL watts need root. Without them, power shows up as unavailable.

## Build

Debian or Ubuntu packages used for the build below:

```bash
sudo apt-get install clang llvm libbpf-dev libelf-dev zlib1g-dev pkg-config
cargo build --release
./target/release/wattdog --version
```

```
wattdog 0.7.1
```

`cargo test` builds the same BPF object and runs the unit tests (neural net, latency histogram, config helper). It does not attach a scheduler and it does not write sysfs.

## Usage

Commands below use the release binary from this tree.

### Help

`wattdog -h` lists every subcommand. The long form is `wattdog --help`.

<details>
<summary><code>./target/release/wattdog -h</code></summary>

```
In-kernel sched_ext eBPF neural network (20 -> 12x2 gated -> 5, Q10) and a hardware power helper for
Linux

Usage: wattdog [OPTIONS] [COMMAND]

Commands:
  tui             Launch the interactive 4-tab TUI (attaches in-kernel NN when run with sudo)
  run             Run the in-kernel sched_ext NN headless (Ctrl+C cleanly returns to stock EEVDF)
  diagnose        One-shot hardware power, thermal, C-state, and sysfs diagnostic report (no root
                  needed)
  top             Rank running processes by estimated milliwatts burned & wakeup chatter (no root
                  needed)
  demote          Demote a noisy background PID to nice +19 & SCHED_IDLE to stop C-state wakeups
  undemote        Restore a demoted PID back to normal priority (nice 0 & SCHED_OTHER)
  status          Compact single-line power/battery/thermal output for status bars (Waybar,
                  Quickshell, Polybar, eww)
  config          Inspect or initialize `~/.config/wattdog/config.json` (app rules, default profile
                  & fan policy)
  battery         Inspect battery health, cycles, and manage vendor-agnostic charge thresholds
  train           Live silicon auto-calibrator: evolves all 3 NN regimes directly on your CPU's RAPL
                  + p99
  inspect         Inspect NN weights (saved or prior) across canonical workload regimes (no root
                  needed)
  optimize        Audit, safely apply, restore, or A/B verify hardware sysfs & radio power
                  optimizations
  endurance       One-command MAX BATTERY HOURS mode: applies all Endurance tweaks (with rollback
                  snapshot) and measures Watt & hour gains
  bench           Interleaved A/B benchmark: Stock Linux vs Wattdog In-Kernel NN (Watts, Joules,
                  EDP, C3%, p99)
  export-systemd  Print persistent udev rules + systemd unit(s) for safe hardware tuning
  install         Install wattdog to /usr/local/bin + udev rules + systemd auto-tuning service(s)
  uninstall       Remove installed wattdog binary, udev rules, and systemd services
  help            Print this message or the help of the given subcommand(s)

Options:
      --weights <WEIGHTS>
          Path to saved NN weight profile JSON
      --lat-budget-us <LAT_BUDGET_US>
          Target p99 scheduling latency budget in microseconds (hard no-throttle guardrail)
          [default: 2000]
      --profile <PROFILE>
          Power/latency profile (defaults to config.json or `auto`) [possible values: auto,
          endurance, eco, balanced, performance]
      --thermal-policy <THERMAL_POLICY>
          Thermal / fan policy mode: `balanced` (78°C trim), `silent` (cool-lap ~62°C / 0 RPM), or
          `performance` (full fan cooling & max clocks) [possible values: balanced, silent,
          performance]
      --max-temp <MAX_TEMP>
          Custom CPU temperature ceiling in °C for proportional frequency control (used in
          silent/balanced thermal policies)
      --guided-dvfs
          Opt-in direct microsecond in-kernel DVFS (switches amd_pstate=guided /
          intel_pstate=passive + schedutil; restored on exit)
      --no-auto-hz
          Disable automatic >60Hz -> 60Hz internal display downshift when on battery
  -h, --help
          Print help (see more with '--help')
  -V, --version
          Print version
```

</details>

### What the built-in net would do

`inspect` needs no privileges. With no saved weights it uses the built-in prior. `PACK` means "keep this on the busy cores." `SPREAD` means "let it run wider." Cluster size follows the CPU count of the machine you run it on (here, 4).

```
$ ./target/release/wattdog inspect
=== wattdog Q10 Recurrent SwiGLU Neural Scheduler (20 -> 12×2 Gated -> 5 + W_skip, 669 params × 3 regimes) ===
Source: built-in SwiGLU energy-aware prior (no saved weights yet)
Profile: AUTO | Thermal: THERM:BAL | cpuperf=[112..1024] | slice=[1.2..22.0ms] | lat_guard=2000µs

Scenario               |   cpuperf |        Routing |   Slice |  Cluster | Urgency | Top Active SwiGLU Pairs (h@gate)
----------------------------------------------------------------------------------------------------------------------------
idle-daemon            |  112/1024 |   PACK (+1024) |  11.1ms |  2/4 CPU |    -347 | DeepC3(0.80@95%), PeriodicUI(0.62@100%), SmtCoal(0.22@99%)
smt-pack-bg            |  112/1024 |   PACK (+1024) |  11.8ms |  2/4 CPU |    -552 | SmtCoal(1.37@98%), PeriodicUI(0.93@100%), DeepC3(0.75@95%)
hybrid-ecore-bg        |  112/1024 |   PACK (+1024) |  18.0ms |  2/4 CPU |   -1024 | DeepC3(0.68@95%), BgQuar(0.66@98%), PeriodicUI(0.63@88%)
ipc-pingpong           |  112/1024 |   PACK (+1024) |   1.2ms |  2/4 CPU |   +1024 | IpcLocal(1.70@100%), SmtCoal(1.48@99%), PeriodicUI(1.02@100%)
nice19-batch           |  136/1024 |    PACK (+868) |  22.0ms |  2/4 CPU |   -1024 | BgQuar(0.59@97%), SmtCoal(0.47@48%), ComputeBst(0.15@19%)
interactive-ui         | 1024/1024 | SPREAD (-1024) |   1.2ms |  4/4 CPU |   +1024 | UrgentUI(1.21@100%), HighPrio(0.67@100%), DeepC3(0.41@65%)
load-surge             | 1024/1024 | SPREAD (-1024) |  22.0ms |  4/4 CPU |    +405 | ComputeBst(0.76@94%), ParAllCore(0.66@100%), SurgeReact(0.46@72%)
parallel-spawn         | 1024/1024 | SPREAD (-1024) |  22.0ms |  4/4 CPU |    -118 | ParAllCore(1.50@92%), ComputeBst(0.84@100%), SurgeReact(0.20@72%)
sustained-compute      | 1024/1024 | SPREAD (-1024) |  22.0ms |  4/4 CPU |    +592 | ParAllCore(2.62@85%), ComputeBst(1.89@100%), RecurMem(1.09@100%)
overloaded-contention  | 1024/1024 | SPREAD (-1024) |  22.0ms |  4/4 CPU |   +1024 | ParAllCore(1.76@100%), SurgeReact(1.39@100%), ComputeBst(1.35@100%)
battery-thermal        |  112/1024 |   PACK (+1024) |  16.3ms |  2/4 CPU |    -270 | SmtCoal(1.02@89%), EcoGate(0.60@75%), DeepC3(0.53@88%)
```

### Checkup, processes, battery

```
$ ./target/release/wattdog battery
No Linux power_supply batteries detected (desktop or VM).
```

```
$ ./target/release/wattdog status --json
{"abm_level":null,"avg_freq_mhz":0.0,"battery_pct":null,"boost":null,"cpu_watts":null,"deep_c_pct":0.0,"epp":"n/a","fan_rpm":null,"governor":"unknown","hours_left":null,"on_battery":false,"platform_watts":null,"sched_ext_active":false,"sched_ext_ops":"","sys_watts":null,"temp_c":null,"watts":null}
```

`top` still prints a table when it cannot read RAPL. The `5.00 W` in the header is a stand-in for that case. On this sample the process was at 0% CPU, so the milliwatt figure is the wakeup rate times 1.2. Run it again and that rate will move.

```
$ ./target/release/wattdog top --limit 5 --sample-ms 800
=== wattdog top: per-app power blame (CPU/SoC: 5.00 W unavailable (run with sudo for RAPL)) ===
PID      COMMAND                   EST mW    CPU%    WAKE/s  NOTE
--------------------------------------------------------------------------------------
1543     node                        67mW    0.0%       56/s
```

`diagnose` on the same guest. No frequency driver, no package power, idle governor `menu`, and a list of PCI runtime-PM knobs it would tune.

<details>
<summary><code>./target/release/wattdog diagnose</code></summary>

```
=== wattdog hardware power diagnosis ===
CPUs: 4 logical (4 physical cores, 1 LLC) | Avg Freq: 0 MHz | Driver: unknown
Governor: unknown | EPP: n/a | Boost: n/a | IdleGov: menu | Platform: n/a | Panel ABM: n/a
Power Draw: unavailable (run with sudo for RAPL)

CPU C-States (C0 active: 100.0%):

Hardware Sysfs Audit: 12 safe tweaks available (0 active HID/BT devices protected)
  [TUNE PCIe ] PCIe Active State Power Management (ASPM) default -> powersupersave
  [TUNE KERN ] VM per-CPU stat sync interval (sec)      1 -> 15
  [TUNE KERN ] VM laptop_mode disk write coalescing     0 -> 5
  [TUNE KERN ] VM dirty writeback interval (cs)         500 -> 3000
  [TUNE KERN ] VM dirty page expire (cs)                3000 -> 6000
  [TUNE PCIe ] PCI runtime PM 0000:00:01.0 (virtio-pci) on -> auto
  [TUNE PCIe ] PCI runtime PM 0000:00:02.0 (virtio-pci) on -> auto
  [TUNE PCIe ] PCI runtime PM 0000:00:03.0 (virtio-pci) on -> auto
  [TUNE PCIe ] PCI runtime PM 0000:00:04.0 (virtio-pci) on -> auto
  [TUNE PCIe ] PCI runtime PM 0000:00:05.0 (virtio-pci) on -> auto
  [TUNE PCIe ] PCI runtime PM 0000:00:06.0 (virtio-pci) on -> auto
  [TUNE PCIe ] PCI runtime PM 0000:00:07.0 (virtio-pci) on -> auto

Boot-Time Ultra-Idle Tips:
  • Add `pcie_aspm.policy=powersupersave` to kernel cmdline (unlocks BIOS-locked PCIe L1ss deep package C-states, ~0.5-1.5W idle)

Top Wakeup / CPU Processes:
  PID 1543    node               CPU=  0.0%  CtxSw=    57/s
```

</details>

### Audit, and a dry-run install

`optimize` with no flags only prints. Nothing was written for the capture below.

<details>
<summary><code>./target/release/wattdog optimize</code></summary>

```
STATUS     CAT    KNOB                                         CURRENT          TARGET
------------------------------------------------------------------------------------------------
TUNE       PCIe   PCIe Active State Power Management (ASPM)    default          powersupersave
GOOD       KERN   Kernel NMI watchdog                          0                0
TUNE       KERN   VM per-CPU stat sync interval (sec)          1                10
TUNE       KERN   VM laptop_mode disk write coalescing         0                5
TUNE       KERN   VM dirty writeback interval (cs)             500              1500
TUNE       KERN   VM dirty page expire (cs)                    3000             6000
TUNE       PCIe   PCI runtime PM 0000:00:01.0 (virtio-pci)     on               auto
TUNE       PCIe   PCI runtime PM 0000:00:02.0 (virtio-pci)     on               auto
TUNE       PCIe   PCI runtime PM 0000:00:03.0 (virtio-pci)     on               auto
TUNE       PCIe   PCI runtime PM 0000:00:04.0 (virtio-pci)     on               auto
TUNE       PCIe   PCI runtime PM 0000:00:05.0 (virtio-pci)     on               auto
TUNE       PCIe   PCI runtime PM 0000:00:06.0 (virtio-pci)     on               auto
TUNE       PCIe   PCI runtime PM 0000:00:07.0 (virtio-pci)     on               auto

Run `sudo wattdog optimize --apply` (Balanced) or `sudo wattdog endurance` (Max Battery Hours).
```

</details>

Applying tweaks, `endurance`, `battery --limit`, `demote`, and `install` change the machine. They were not run here. The snapshot path is `~/.config/wattdog/sysfs_snapshot.json` (the invoking user, even under sudo). Roll back with:

```bash
sudo wattdog optimize --restore
```

`install --dry-run` only prints the plan:

```
$ ./target/release/wattdog install --dry-run
[dry-run] Would copy /workspace/target/release/wattdog -> /usr/local/bin/wattdog
[dry-run] Would write /etc/udev/rules.d/99-wattdog.rules (677 bytes)
[dry-run] Would write /etc/systemd/system/wattdog-tune.service
[dry-run] Would reload udevadm & enable systemd unit(s).
```

`export-systemd` prints those files without installing them. On this guest the udev section was seven PCI runtime-PM rules, followed by:

```
# /etc/systemd/system/wattdog-tune.service
[Unit]
Description=Wattdog one-shot safe hardware power tuning
After=multi-user.target

[Service]
Type=oneshot
ExecStart=/usr/local/bin/wattdog optimize --apply
RemainAfterExit=yes

[Install]
WantedBy=multi-user.target
```

Add `--with-sched` on either command if you also want a `wattdog-sched.service` that runs `wattdog run` at boot. That service needs a sched_ext kernel.

### When the scheduler cannot attach

```
$ ./target/release/wattdog run --no-train
Error: failed to open wattdog sched_ext BPF skeleton

Caused by:
    sched_ext_ops.dump() missing, kernel too old?
```

That message is the loader's guess. On this guest `/sys/kernel/sched_ext` was simply not there. `diagnose` and the other userspace commands still work.

Once the sysfs directory exists, the scheduler commands are:

```bash
sudo ./target/release/wattdog                  # TUI, attaches if it can
sudo ./target/release/wattdog run              # headless, Ctrl+C detaches
sudo ./target/release/wattdog train --gens 2   # default is 2 generations per regime
sudo ./target/release/wattdog bench --rounds 2
```

`train` wants a real power source, usually RAPL as root. If watts are missing, that path uses 5 W as a stand-in, and the search is then scoring a placeholder.

## The scheduler

The BPF program is a sched_ext scheduler. On a scheduling decision it builds 20 fixed-point inputs (utilization, queue depth, wake rate, recent latency, whether the SMT sibling is busy, priority, and a per-task value carried across wakeups, among others). A small network turns those into five outputs:

| Output | What it steers |
| --- | --- |
| performance | `cpuperf` target for `scx_bpf_cpuperf_set`, when the kernel honors it |
| pack or spread | keep the task on the busy set, or let it run wider |
| timeslice | how long it runs before the scheduler looks again |
| cluster width | how many cores stay in the active set |
| urgency | a virtual-deadline nudge, earlier for interactive work and later for background |

There are 669 weights, and three copies of them: idle (under 12% of CPUs active), mixed (under 48%), and compute. The live set switches after the new regime shows up on two samples in a row, so a brief blip does not throw the weights away.

If the recent wakeup latency climbs past the budget (`--lat-budget-us`, default 2000), the scheduler stops packing, opens the core set, and asks for full performance until things calm down. Quitting the TUI or `run` unloads the scheduler.

`wattdog bench` is the comparison tool. Run it where the scheduler can attach, and keep the numbers with the machine name and the command.

## The TUI

Running `wattdog` with no subcommand opens the TUI. It was not launched for this README (this guest cannot attach sched_ext, and the UI takes over the terminal). The keys it handles:

| Key | Action |
| --- | --- |
| `1` `2` `3` `4`, Tab | Overview, Cores&NN, Latency, Optimize |
| `p` | Cycle the power profile |
| `f` | Cycle the thermal policy |
| `[` `]` | Tighten or relax the latency budget by 250 µs |
| `t` | Pause or resume online training, when the scheduler is attached |
| `n` | Toggle the in-kernel net, when it is attached |
| `d` / `u` | Demote the top process, or undo the last demote |
| `a` / `r` | Apply the safe tweaks, or restore the snapshot |
| `e` | Apply the endurance tweak set |
| `s` / `R` | Save weights, or reset them to the built-in prior |
| `?` | Help overlay |
| `q` | Quit and detach |

`wattdog tui --no-sched` stays in the UI without loading the scheduler. `tui --no-train` keeps the current weights instead of adapting them.

## Configuration

Globals you can pass with any subcommand:

| Flag | Default | Meaning |
| --- | --- | --- |
| `--profile` | `auto`, or the file | `auto`, `endurance`, `eco`, `balanced`, `performance` |
| `--thermal-policy` | `balanced`, or the file | `balanced` trims above 78°C, `silent` targets 62°C, `performance` does not add a temperature cap |
| `--max-temp` | unset | Overrides that ceiling, in °C |
| `--lat-budget-us` | `2000` | Latency guardrail, in microseconds |
| `--guided-dvfs` | off | Opt in to the pstate and schedutil switch described below |
| `--no-auto-hz` | off | Skip the 60 Hz panel drop |
| `--weights` | `~/.config/wattdog/weights.json` | Saved network profile |

`auto` uses the same in-kernel performance bounds as `balanced`. On battery it raises the power-pressure hint. If the machine has more than 4 CPUs, it also caps how many cores stay active. `endurance` and `eco` pull the floor down and lengthen slices. `performance` raises the floor and tightens the latency budget.

While the scheduler is attached, a userspace loop also writes a few sysfs knobs (energy-performance preference, boost, platform profile, and the ones it can see for the panel and GPU) and puts the previous values back on exit. In that loop, `auto` on battery follows the endurance targets, and `auto` on AC follows balanced. `--guided-dvfs` is a separate opt-in on top of this: it switches AMD `amd_pstate` to `guided`, or Intel `intel_pstate` to `passive`, then selects `schedutil` when that governor exists.

On battery, or on AC with the endurance profile, that loop can drop an internal eDP panel to 60 Hz. It only knows how to do that through Hyprland (`hyprctl`) or Sway/wlroots (`wlr-randr`), and it restores the previous mode on exit. `--no-auto-hz` skips the attempt. With the endurance profile, on battery or on AC, it can also turn Hyprland blur off until exit.

Create a config file (this example points `HOME` at a throwaway directory):

```
$ HOME=/tmp/wattdog-demo-home ./target/release/wattdog config --init
Wrote default config -> /tmp/wattdog-demo-home/.config/wattdog/config.json
```

<details>
<summary>Default <code>config.json</code> from that command</summary>

```json
{
  "profile": "auto",
  "thermal_policy": "balanced",
  "max_temp_c": null,
  "lat_budget_us": 2000,
  "guided_dvfs": false,
  "auto_hz": true,
  "auto_boost_heavy_apps": true,
  "exempt_apps": [
    "mpv",
    "obs",
    "steam",
    "gamescope",
    "wine",
    "proton",
    "blender",
    "ffmpeg",
    "Hyprland",
    "sway",
    "kwin_wayland",
    "gnome-shell",
    "pipewire",
    "pipewire-pulse"
  ],
  "quarantine_apps": [
    "discord",
    "slack",
    "teams",
    "spotify",
    "telegram",
    "element",
    "signal-desktop"
  ],
  "heavy_boost_apps": [
    "gamescope",
    "wine64-preloader",
    "wineserver",
    "proton",
    "blender",
    "ffmpeg",
    "rustc",
    "cc1plus",
    "clang",
    "kdenlive",
    "obs"
  ]
}
```

</details>

Names in those lists are matched as prefixes of `/proc/<pid>/comm`, ignoring case.

- `exempt_apps` are marked exempt while the scheduler is attached, so they are not treated as background pollers.
- `quarantine_apps` are marked quarantined, and their threads get a 25 ms timer slack for the time the scheduler is up. Slack is restored on the way out.
- `heavy_boost_apps`, when `auto_boost_heavy_apps` is true and the profile is `auto` or `eco`, temporarily uses `balanced` on battery and `performance` on AC while one of those names is running.

The file's `lat_budget_us` is stored and printed by `wattdog config`. The running commands take the budget from `--lat-budget-us` instead. Profile, thermal policy, `max_temp_c`, `guided_dvfs`, and `auto_hz` do come from the file when you do not pass the matching flag.

`sudo` still uses your own config directory: if `SUDO_USER` is set, wattdog looks up that user's home.

## Contributing

Bugs, small fixes, and careful scheduler patches are welcome. `cargo test` is the check to run before a pull request. There is a short guide in [CONTRIBUTING.md](CONTRIBUTING.md), and issue templates under `.github/` if you would rather start with a report than a patch.

GitHub Actions runs `cargo build` and `cargo test` on pull requests. The BPF object is built as part of that, so the runner installs `clang`, `llvm`, and `libbpf`. The CI badge above tracks that workflow.

## License

The userspace program and docs are [MIT](LICENSE), copyright frogscooper.

`src/bpf/wattdog.bpf.c` is GPL-2.0. The kernel requires a GPL-compatible license on a sched_ext program that calls its helpers. That file carries its own SPDX header, and the loaded program advertises `GPL`.
