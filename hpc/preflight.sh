#!/bin/bash
# Run from the login node. No jobs are queued.
set -euo pipefail
_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$_here/_config.sh"
VERSION="${TNK1_VERSION:-v3}"
SHARDS="${TNK1_SHARDS:-36}"
if [ "$#" -gt 1 ] || [[ "$#" = 1 && "${1:-}" != --models-only && "${1:-}" != --skip-retro ]]; then
    echo "Usage: bash hpc/preflight.sh [--models-only | --skip-retro]" >&2
    exit 2
fi
if [[ ! "$SHARDS" =~ ^[1-9][0-9]?$ ]] || [ "$SHARDS" -gt 36 ]; then
    echo "TNK1_SHARDS must be between 1 and 36." >&2
    exit 2
fi
tnk1_sbatch_options
tnk1_need_writable logs runs runs/pipeline data/processed
activate_env
echo "Checking $VERSION with $TNK1_CONFIG"
tnk1_check_env
tnk1_data_ready "$@"
python scripts/run_stage0_check.py --version "$VERSION" --strict

# Tests exercise the package defaults in isolation. Check the actual job config above.
env -u TNK1_CONFIG -u TNK1_FEATURES_DIR python -m pytest -q

echo "Checking Slurm resource request without submitting the job"
tnk1_queue_clear
sbatch --test-only --job-name="${TNK1_JOB_PREFIX}_campaign" --gres="shard:$SHARDS" \
    ${extra_sbatch[@]+"${extra_sbatch[@]}"} hpc/submit_campaign.sh "$@"
echo "PREFLIGHT OK. Queue with bash hpc/run_pipeline.sh full $*"
