#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Apply (or dry-run check) the 15-symbol nvk_ffi seam onto an nvdriver checkout.
set -euo pipefail

SEAM_DIR="$(cd "$(dirname "$0")" && pwd)"
MODE="apply"

usage() {
    echo "Usage: $0 [--check|--revert] /path/to/nvdriver" >&2
    exit 2
}

while [ $# -gt 0 ]; do
    case "$1" in
        --check)  MODE="check"; shift ;;
        --revert) MODE="revert"; shift ;;
        -h|--help) usage ;;
        *) break ;;
    esac
done

[ $# -eq 1 ] || usage
NV_RS_DIR="$(cd "$1" && pwd)"

if [ "$MODE" = "check" ]; then
    git -C "$NV_RS_DIR" apply --check "$SEAM_DIR/0001-nvk-ffi-seam.patch"
    echo "OK: seam patch applies cleanly to $NV_RS_DIR ($(git -C "$NV_RS_DIR" rev-parse --short HEAD))"
elif [ "$MODE" = "revert" ]; then
    git -C "$NV_RS_DIR" apply -R "$SEAM_DIR/0001-nvk-ffi-seam.patch"
    rm -f "$NV_RS_DIR/src/nvidia/kernel/nvk_ffi.rs"
    echo "Reverted nvk_ffi seam from $NV_RS_DIR"
else
    cp "$SEAM_DIR/nvk_ffi.rs" "$NV_RS_DIR/src/nvidia/kernel/nvk_ffi.rs"
    git -C "$NV_RS_DIR" apply "$SEAM_DIR/0001-nvk-ffi-seam.patch"
    echo "Applied nvk_ffi seam to $NV_RS_DIR. Build nvidia_rs.ko next, then run:"
    echo "  make -C kmod NV_RS_SRC=$NV_RS_DIR LLVM=1"
fi
