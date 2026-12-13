#!/bin/bash
# Slurm sweeps run sequentially. RL sweeps need a trained prior and ADMET bundle.
# bash hpc/run_sweeps.sh models|reps|rl|stack|all [--dry-run]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
# shellcheck disable=SC1091
source hpc/_config.sh

WHAT=""
DRY=0
for arg in "$@"; do
    if [ "$arg" = --dry-run ]; then DRY=1
    elif [ -z "$WHAT" ]; then WHAT="$arg"
    else echo "Unexpected argument: $arg" >&2; exit 2
    fi
done
WHAT="${WHAT:-models}"

case "$WHAT" in models|reps|rl|stack|all) ;;
  *) echo "usage: bash hpc/run_sweeps.sh <models|reps|rl|stack|all> [--dry-run]" >&2; exit 2 ;;
esac

GPU_CONC="${TNK1_ARRAY_GPU_CONCURRENCY:-1}"
CPU_CONC="${TNK1_ARRAY_CPU_CONCURRENCY:-1}"
SHARDS="${TNK1_SHARDS:-36}"
VERSION="${TNK1_VERSION:-v3}"
export TNK1_VERSION="$VERSION"

if [[ "$GPU_CONC" != 1 || "$CPU_CONC" != 1 || ! "$SHARDS" =~ ^[1-9][0-9]?$ ]] || [ "$SHARDS" -gt 36 ]; then
    echo "ERROR: sweeps permit one task at a time and 1 to 36 GPU shards." >&2
    exit 2
fi
tnk1_sbatch_options
BACKEND=selected
if [ "$DRY" != 1 ]; then
    tnk1_queue_clear
    tnk1_need_writable logs runs runs/pipeline data/processed
    if ! tnk1_env_ready; then bash hpc/setup_env.sh; fi
    activate_env
    if [[ "$WHAT" = rl || "$WHAT" = all ]]; then
        tnk1_data_ready --skip-retro
        BACKEND="$(python - <<'PY'
from pathlib import Path
from tnk1.utils.common import load_config
cfg = load_config()
proc = Path(cfg['paths']['processed'])
backend = cfg.get('critic', {}).get('backend', 'ensemble')
need = ['rl_min/prior.pt', 'rl_min/vocab.txt', 'rl_min/prior_qc.json', 'admet_bundles.pt']
if backend == 'ensemble':
    need.extend(['ensemble/manifest.json', 'calibrator.pkl', 'ad.pkl', 'kinase_store.npz'])
missing = [name for name in need if not (proc / name).is_file()]
if missing:
    raise SystemExit(f'RL sweep missing prerequisites under {proc}: {missing}')
from rl_min.artifacts import verify_configured_prior
verify_configured_prior(cfg)
print(backend)
PY
)"
    else
        tnk1_data_ready --device cpu --models-only
    fi
    tnk1_queue_clear
fi

submit_one() {  # submit_one <cpu|gpu> <name> <deps> <stage...>
    local kind="$1" name="$2" deps="$3"; shift 3
    local opts=(--job-name="${TNK1_JOB_PREFIX}_$name" ${extra_sbatch[@]+"${extra_sbatch[@]}"})
    local clean="" id
    for id in ${deps//:/ }; do [ -n "$id" ] && clean="$clean:$id"; done
    [ -n "$clean" ] && opts+=(--dependency="afterok$clean" --kill-on-invalid-dep=yes)
    if [ "$DRY" = 1 ]; then
        echo "sbatch ${opts[*]} hpc/submit_$kind.sh $*" >&2
        echo "DRY_$name"; return 0
    fi
    local jid
    jid="$(tnk1_submit "${opts[@]}" "hpc/submit_$kind.sh" "$@")" || { echo "submit failed: $name" >&2; exit 1; }
    printf '  %-16s job %-9s %s\n' "$name" "$jid" "${clean:+after$clean}" >&2
    echo "$jid"
}

submit_array() {  # submit_array <cpu|gpu> <name> <deps> <range%conc> <sweep>
    local kind="$1" name="$2" deps="$3" range="$4" sweep="$5"
    local opts=(--job-name="${TNK1_JOB_PREFIX}_$name" --array="$range"
                ${extra_sbatch[@]+"${extra_sbatch[@]}"})
    [ "$kind" = gpu ] && opts+=(--gres="shard:$SHARDS")
    local clean="" id
    for id in ${deps//:/ }; do [ -n "$id" ] && clean="$clean:$id"; done
    [ -n "$clean" ] && opts+=(--dependency="afterok$clean" --kill-on-invalid-dep=yes)
    if [ "$DRY" = 1 ]; then
        echo "sbatch ${opts[*]} hpc/submit_array.sh $sweep" >&2
        echo "DRY_$name"; return 0
    fi
    local jid
    jid="$(tnk1_submit "${opts[@]}" hpc/submit_array.sh "$sweep")" || { echo "submit failed: $name" >&2; exit 1; }
    printf '  %-16s job %-9s array %-10s %s\n' "$name" "$jid" "$range" "${clean:+after$clean}" >&2
    echo "$jid"
}

ZOO=""; REPS=""; STACK=""
echo "Queued:"
case "$WHAT" in
  models|all)
    ZOO=$(submit_one cpu zoo "" zoo --zoo-repeats "${TNK1_ZOO_REPEATS:-10}")
    STACK=$(submit_one cpu stack "$ZOO" stack)
    ;;
esac
case "$WHAT" in
  reps|all)
    REPS=$(submit_array cpu zoorep "$STACK" "0-5%${CPU_CONC}" zoorep)
    ;;
esac
case "$WHAT" in
  stack)
    STACK=$(submit_one cpu stack "" stack)
    ;;
esac
case "$WHAT" in
  rl|all)
    # Fit a critic-specific scoring bundle before generation. The neural comparator
    # uses its own ensemble/calibration artifacts and has no export stage.
    EXPORT="${REPS:-$STACK}"
    if [ "$BACKEND" != ensemble ]; then
        EXPORT=$(submit_one cpu export "$EXPORT" export)
    fi
    submit_array gpu rlalgo "$EXPORT" "0-7%${GPU_CONC}" rlalgo >/dev/null
    ;;
esac

echo
if [ "$DRY" = 1 ]; then
    echo "dry run -- nothing queued"
else
    echo "Watch:   squeue -u \$USER -o '%.10i %.16j %.2t %.11M %R'"
    echo "         tail -f logs/${TNK1_JOB_PREFIX}_*.out"
    echo "Compare: python scripts/compare_sweeps.py"
fi
