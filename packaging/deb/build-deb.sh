#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "Usage: $0 <VERSION_OR_TAG> <BINARY_PATH> <OUT_DIR>" >&2
  exit 1
fi

RAW_VER="$1"
BIN_PATH="$2"
OUT_DIR="$3"
DEB_VER="${RAW_VER#v}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

for req in \
  "${BIN_PATH}" \
  "${REPO_ROOT}/README.md" \
  "${REPO_ROOT}/LICENSE-MIT" \
  "${REPO_ROOT}/LICENSE-APACHE" \
  "${REPO_ROOT}/LICENSE-GPL-2.0"; do
  if [[ ! -f "${req}" ]]; then
    echo "Missing required file: ${req}" >&2
    exit 1
  fi
done

mkdir -p "${OUT_DIR}"

STAGE="$(mktemp -d)"
trap 'rm -rf "${STAGE}"' EXIT

mkdir -p \
  "${STAGE}/DEBIAN" \
  "${STAGE}/usr/bin" \
  "${STAGE}/usr/share/doc/wattdog"

install -m 0755 "${BIN_PATH}" "${STAGE}/usr/bin/wattdog"
install -m 0644 "${REPO_ROOT}/README.md" "${STAGE}/usr/share/doc/wattdog/README.md"
install -m 0644 "${REPO_ROOT}/LICENSE-MIT" "${STAGE}/usr/share/doc/wattdog/LICENSE-MIT"
install -m 0644 "${REPO_ROOT}/LICENSE-APACHE" "${STAGE}/usr/share/doc/wattdog/LICENSE-APACHE"
install -m 0644 "${REPO_ROOT}/LICENSE-GPL-2.0" "${STAGE}/usr/share/doc/wattdog/LICENSE-GPL-2.0"

cat > "${STAGE}/usr/share/doc/wattdog/copyright" <<'EOF'
Format: https://www.debian.org/doc/packaging-manuals/copyright-format/1.0/
Upstream-Name: wattdog
Upstream-Contact: frogscooper <https://github.com/frogscooper/wattdog>
Source: https://github.com/frogscooper/wattdog

Files: *
License: MIT or Apache-2.0
 Userspace Rust code is dual-licensed under the MIT License or the Apache
 License, Version 2.0. Full license texts are installed in
 /usr/share/doc/wattdog/LICENSE-MIT and /usr/share/doc/wattdog/LICENSE-APACHE.

Files: src/bpf/wattdog.bpf.c
License: GPL-2.0-only
 The in-kernel sched_ext eBPF scheduler is licensed under the GNU General
 Public License, Version 2.0, as required by Linux kernel sched_ext kfuncs.
 Full license text is installed in /usr/share/doc/wattdog/LICENSE-GPL-2.0.
EOF
chmod 0644 "${STAGE}/usr/share/doc/wattdog/copyright"

INSTALLED_SIZE_KB="$(du -sk "${STAGE}/usr" | awk '{print $1}')"

cat > "${STAGE}/DEBIAN/control" <<EOF
Package: wattdog
Version: ${DEB_VER}
Section: admin
Priority: optional
Architecture: amd64
Maintainer: frogscooper <https://github.com/frogscooper/wattdog>
Homepage: https://github.com/frogscooper/wattdog
Depends: libc6, libelf1t64 | libelf1, zlib1g, libzstd1
Installed-Size: ${INSTALLED_SIZE_KB}
Description: In-kernel sched_ext eBPF neural network power optimizer for Linux
 wattdog runs a quantized Recurrent SwiGLU-Q10 neural network directly inside
 the Linux kernel's sched_ext CPU scheduler (Linux 6.12+) paired with RAPL,
 BAT0, and hwmon telemetry, online Antithetic CMA-ES learning, a reversible
 HID-safe hardware sysfs optimizer, and a 4-tab live TUI.
EOF
chmod 0644 "${STAGE}/DEBIAN/control"

chmod 0755 \
  "${STAGE}" \
  "${STAGE}/DEBIAN" \
  "${STAGE}/usr" \
  "${STAGE}/usr/bin" \
  "${STAGE}/usr/share" \
  "${STAGE}/usr/share/doc" \
  "${STAGE}/usr/share/doc/wattdog"

DEB_NAME="wattdog_${DEB_VER}_amd64.deb"
dpkg-deb --root-owner-group --build "${STAGE}" "${OUT_DIR}/${DEB_NAME}"
(cd "${OUT_DIR}" && sha256sum "${DEB_NAME}" > "${DEB_NAME}.sha256")
echo "Built ${OUT_DIR}/${DEB_NAME} and ${DEB_NAME}.sha256"
