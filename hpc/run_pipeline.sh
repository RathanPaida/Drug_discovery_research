#!/bin/bash
# From the login node, use full for the isolated campaign, or full --models-only
# for the predictive models. Supplying a stage selects the separate legacy chain.
# smoke uses isolated inputs and outputs. Append --dry-run to preview submission.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source hpc/_config.sh

MODE=""
FROM=""
DRY=0
campaign_args=()
for arg in "$@"; do
    case "$arg" in
        --dry-run) DRY=1 ;;
        --models-only|--skip-retro) campaign_args+=("$arg") ;;
        -*) echo "Unknown option: $arg" >&2; exit 2 ;;
        *)
            if [ -z "$MODE" ]; then MODE="$arg"
            elif [ -z "$FROM" ]; then FROM="$arg"
            else echo "Unexpected argument: $arg" >&2; exit 2
            fi ;;
    esac
done
MODE="${MODE:-full}"
STAGES=" preflight baselines store zoo taskselect ens oof critic stack calibrate admet prior export rl cycle selectivity compare ablate transfer "
case "$MODE" in
    smoke) export TNK1_CONFIG="$TNK1_ROOT/configs/hpc_smoke.yaml" ;;
    fast)  export TNK1_CONFIG="$TNK1_ROOT/configs/hpc_fast.yaml" ;;
    full)  export TNK1_CONFIG ;;  # default hpc.yaml, or the explicit override used at preflight
    *) echo "Mode must be smoke, fast or full" >&2; exit 2 ;;
esac
if [ -n "$FROM" ]; then
    if [[ ! "$FROM" =~ ^[a-z]+$ || "$STAGES" != *" $FROM "* || ( "$MODE" = smoke && "$FROM" = export ) ]]; then
        echo "Invalid starting stage for $MODE: $FROM" >&2
        exit 2
    fi
fi
if (( ${#campaign_args[@]} > 1 )) || { (( ${#campaign_args[@]} )) && [[ "$MODE" != full || -n "$FROM" ]]; }; then
    echo "Use full [--models-only | --skip-retro] without a starting stage." >&2
    exit 2
fi
[ -f "$TNK1_CONFIG" ] || { echo "ERROR: $TNK1_CONFIG missing" >&2; exit 1; }
LANES="${TNK1_LANES:-${TNK1_GPU_LANES:-1}}"
SHARDS="${TNK1_SHARDS:-36}"
if [[ "$LANES" != 1 || ! "$SHARDS" =~ ^[1-9][0-9]?$ ]] || [ "$SHARDS" -gt 36 ]; then
    echo "ERROR: this project permits one job and 1 to 36 GPU shards." >&2
    exit 2
fi
tnk1_sbatch_options
if [ "$DRY" != 1 ]; then
    tnk1_queue_clear
    tnk1_need_writable logs runs runs/pipeline data/processed
fi
if [ "$DRY" != 1 ] && ! tnk1_env_ready; then
    bash hpc/setup_env.sh
fi
[ "$DRY" = 1 ] || activate_env

if [ "$MODE" = full ] && [ -z "$FROM" ]; then
    opts=("--job-name=${TNK1_JOB_PREFIX}_campaign" "--gres=shard:$SHARDS" ${extra_sbatch[@]+"${extra_sbatch[@]}"})
    if [ "$DRY" = 1 ]; then
        echo "sbatch ${opts[*]} hpc/submit_campaign.sh ${campaign_args[*]-}"
        exit 0
    fi
    tnk1_data_ready ${campaign_args[@]+"${campaign_args[@]}"}
    tnk1_queue_clear
    jid="$(tnk1_submit "${opts[@]}" hpc/submit_campaign.sh ${campaign_args[@]+"${campaign_args[@]}"})"
    echo "Submitted campaign $jid. Log: logs/${TNK1_JOB_PREFIX}_campaign_${jid}.out"
    exit 0
fi

# smoke runs in its own tree (configs/hpc_smoke.yaml redirects paths.processed and
# paths.runs) so a toy 2-member ensemble can never be mistaken for the production one.
# The shipped read-only inputs are symlinked rather than copied -- the frozen table alone
# is 38 MB and the quota here is tight.
if [ "$MODE" = smoke ] && [ "$DRY" != 1 ]; then
    mkdir -p data/processed_smoke runs_smoke/pipeline
    smoke_version="${TNK1_VERSION:-v3}"
    for f in "kinome_long_${smoke_version}.parquet" "kinome_long_${smoke_version}.parquet.sha256" \
             "splits_${smoke_version}.json"; do
        [ -f "data/processed/$f" ] || { echo "Missing smoke input: data/processed/$f" >&2; exit 1; }
        [ -e "data/processed_smoke/$f" ] || ln -s "../processed/$f" "data/processed_smoke/$f"
    done
    echo ">> smoke tree: data/processed_smoke + runs_smoke"
fi

if [ "$DRY" != 1 ] && ! tnk1_data_ready --skip-retro; then
    echo "ERROR: stage input checks failed. No jobs submitted." >&2
    exit 1
fi

echo "=============================================================="
echo " mode      : $MODE"
echo " config    : $TNK1_CONFIG"
# Needs the env's python, so a dry run on a machine without one skips it rather than
# failing on `python` not existing.
if [ "$DRY" != 1 ]; then
python - <<'EOF'
import os, yaml
c = yaml.safe_load(open(os.environ["TNK1_CONFIG"]))
print(f" rows      : {c['data']['max_kinome_rows'] or 'all 1,103,498'}")
passes = (c["uq"]["n_members"] + 5 * c["uq"]["oof_members"]
          if c["uq"]["independent_kinome_training"] else 6)
print(f" members   : ens={c['uq']['n_members']}  oof={c['uq']['oof_members']}"
      f"  -> {passes} kinome passes")
EOF
fi
echo " lanes     : ${TNK1_LANES:-${TNK1_GPU_LANES:-1}} job(s) at a time (CPU and GPU alike)"
echo " shards    : max $(( ${TNK1_LANES:-${TNK1_GPU_LANES:-1}} * ${TNK1_SHARDS:-36} )) of 94 held at any instant (shard:${TNK1_SHARDS:-36} per GPU job)"
echo " root      : $TNK1_ROOT"
echo " env       : $ENV_DIR"
echo "=============================================================="
echo

# Command substitutions run in subshells, so the chain records job IDs
# in a private temporary file. Only genuine prerequisites use afterok.
if [ "$DRY" != 1 ]; then
    tnk1_queue_clear
fi
LANE_FIFO="$(mktemp)"
trap 'rm -f "$LANE_FIFO"' EXIT

submit() {  # submit <cpu|gpu> <name> <deps> <stage>
    local kind="$1" name="$2" deps="$3" stage="$4"
    local opts=(--job-name="${TNK1_JOB_PREFIX}_$name" ${extra_sbatch[@]+"${extra_sbatch[@]}"})
    # Every GPU job is pinned to the shard budget from one variable, so the cap cannot
    # drift between here and the #SBATCH default inside submit_gpu.sh.
    [ "$kind" = gpu ] && opts+=(--gres="shard:$SHARDS")
    local stage_args=()
    if [ "$MODE" = smoke ]; then
        case "$stage" in
            zoo) stage_args=(--zoo-tag core --zoo-repeats 1) ;;
            cycle) stage_args=(--allow-small-pool) ;;
        esac
    fi
    # Drop empty dependency ids (stages skipped by the resume argument).
    local clean="" id
    for id in ${deps//:/ }; do [ -n "$id" ] && clean="$clean:$id"; done
    local dep="" lane_prev="" n
    [ -n "$clean" ] && dep="afterok$clean"
    if [ "$LANES" -ge 1 ]; then
        n=$(wc -l < "$LANE_FIFO" 2>/dev/null || echo 0)
        if [ "$n" -ge "$LANES" ]; then
            lane_prev="$(sed -n "$((n - LANES + 1))p" "$LANE_FIFO")"
            [ -n "$lane_prev" ] && dep="${dep:+$dep,}afterany:$lane_prev"
        fi
    fi
    [ -n "$dep" ] && opts+=(--dependency="$dep" --kill-on-invalid-dep=yes)
    if [ "$DRY" = 1 ]; then
        echo "sbatch ${opts[*]} hpc/submit_$kind.sh $stage ${stage_args[*]-}" >&2
        echo "DRY_$name" >> "$LANE_FIFO"
        echo "DRY_$name"; return 0
    fi
    local jid
    jid="$(tnk1_submit "${opts[@]}" "hpc/submit_$kind.sh" "$stage" ${stage_args[@]+"${stage_args[@]}"})" || {
        echo "submit failed: $name" >&2; exit 1; }
    echo "$jid" >> "$LANE_FIFO"
    printf '  %-13s job %-9s %s%s\n' "$stage" "$jid" "${clean:+after$clean}" \
           "${lane_prev:+ [lane after $lane_prev]}" >&2
    echo "$jid"
}

started=0
[ -z "$FROM" ] && started=1
want() {  # true from $FROM onwards
    if [ "$started" = 1 ] || [ "$1" = "$FROM" ]; then started=1; return 0; fi
    return 1
}

# Submission order also controls the resume point.
PRE=""; BAS=""; STORE=""; ZOO=""; ENS=""; OOF=""; CAL=""; ADM=""; PRI=""; EXP=""; RL=""
want preflight   && PRE=$(submit cpu preflight   ""                 preflight)
want baselines   && BAS=$(submit cpu baselines   "$PRE"             baselines)
want store       && STORE=$(submit gpu store     "$PRE"             store)
# Classical evaluation is CPU-only. Deployment uses a separately fitted bundle
# with reserved calibration scaffolds, exported before RL.
want zoo         && ZOO=$(submit cpu zoo         "$PRE"             zoo)
# taskselect is seconds of pandas: it answers "which of the 491 donor kinases
# actually share SAR with TNK1", which changes what the kinome stage should be
# pretrained on. Cheap enough to run every time.
want taskselect  &&       submit cpu taskselect  "$PRE"             taskselect >/dev/null
want ens         && ENS=$(submit gpu ens         "$PRE:$STORE"             ens)
want oof         && OOF=$(submit gpu oof         "$ENS"             oof)
want critic      &&       submit cpu critic      "$OOF:$BAS"        critic >/dev/null
# Stack evaluation refits its classical library inside every outer fold.
want stack       &&       submit cpu stack       "$PRE"             stack >/dev/null
want calibrate   && CAL=$(submit gpu calibrate   "$OOF"             calibrate)
want admet       && ADM=$(submit gpu admet       "$PRE"             admet)
want prior       && PRI=$(submit gpu prior       "$PRE"             prior)
# Full/fast profiles deploy a calibrated classical bundle; smoke retains ensemble.
if [ "$MODE" != smoke ]; then
    want export  && EXP=$(submit cpu export      "$PRE"             export)
fi
want rl          && RL=$(submit  gpu rl          "$CAL:$ADM:$PRI:$EXP" rl)
want cycle       &&       submit gpu cycle       "$RL"              cycle >/dev/null
want selectivity &&       submit gpu selectivity "$ENS"             selectivity >/dev/null
want compare     &&       submit gpu compare     "$CAL"             compare >/dev/null
want ablate      &&       submit gpu ablate      "$PRE:$STORE"             ablate >/dev/null
# The transfer ladder adapts one common trunk per fold.
want transfer    &&       submit gpu transfer    "$PRE:$STORE"             transfer >/dev/null

echo
if [ "$DRY" = 1 ]; then
    echo "dry run -- nothing queued"
else
    echo "Queued. Watch:"
    echo "  squeue -u \$USER -o '%.8i %.16j %.2t %.11M %.6D %R'"
    echo "  tail -f logs/${TNK1_JOB_PREFIX}_*.out"
    echo "Status:  python scripts/run_pipeline.py --version ${TNK1_VERSION:-v3} --plan"
fi
