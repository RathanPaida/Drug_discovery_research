#!/usr/bin/env bash
# ==============================================================================
# Package pipeline results into a portable archive for download from HPC.
# Modeled after GAMA submission packaging.
#
# Usage:
#   bash hpc/package_results.sh [archive_name.tar.gz]
# ==============================================================================

set -euo pipefail

_cfg=""
for _d in "$(dirname "${BASH_SOURCE[0]}")" "${SLURM_SUBMIT_DIR:-}/hpc" "${TNK1_ROOT:-$PWD}/hpc"; do
    [ -f "$_d/_config.sh" ] && { _cfg="$_d/_config.sh"; break; }
done
[ -n "$_cfg" ] || { echo "ERROR: hpc/_config.sh not found" >&2; exit 1; }
source "$_cfg"

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
OUT_NAME="${1:-dug_results_${TIMESTAMP}.tar.gz}"

cd "$TNK1_ROOT"
if [[ "$OUT_NAME" = */* || -e "$OUT_NAME" || -L "$OUT_NAME" ]]; then
    echo "Choose a new archive filename in $TNK1_ROOT." >&2
    exit 2
fi
items=()
for path in runs logs runs_smoke data/processed; do
    if [ -d "$path" ]; then items+=("$path"); fi
done
if [ ! -d runs ] && [ ! -d runs_smoke ]; then
    echo "No run directory to archive." >&2
    exit 1
fi
tmp="$(mktemp "./.tnk1-results.XXXXXXXX")"
trap 'rm -f "$tmp"' EXIT
tar -czf "$tmp" --exclude="*.pyc" --exclude="__pycache__" --exclude=".pytest_cache" \
    --exclude="*.partial" -- "${items[@]}"
# Only publish a complete archive. ln fails if another process took the same name.
ln "$tmp" "./$OUT_NAME"
echo ">> Created archive: $TNK1_ROOT/$OUT_NAME"
du -h -- "$OUT_NAME"
