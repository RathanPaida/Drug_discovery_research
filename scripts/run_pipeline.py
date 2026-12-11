"""One entry point that runs the whole pipeline, in order, fail-closed and resumable.

    python scripts/run_pipeline.py --version v3                  # everything not yet done
    python scripts/run_pipeline.py --version v3 --from ens        # resume at the ensemble
    python scripts/run_pipeline.py --version v3 --only admet      # a single stage
    python scripts/run_pipeline.py --version v3 --plan            # print the plan, run nothing
    python scripts/run_pipeline.py --version v3 --smoke           # tiny config, minutes not hours

Why this exists
---------------
The stages were runnable only as nine separate `make` targets whose ordering,
preconditions and version flags lived in a README. Nothing checked that a stage's inputs
existed before it started, nothing checked that its outputs appeared afterwards, and a
failure at stage 5 of 9 left no record of what had completed. A long run therefore failed
hours in, silently, and could not be resumed except by hand.

Each stage here declares its `needs` (artifacts that must already exist) and `makes`
(artifacts it must produce). The runner refuses to start a stage whose inputs are missing,
and treats "the command exited 0 but the output is absent" as a failure -- that is the
exact shape of the Stage-7 defect in docs/archive/CHANGES_V2.md, where an unparseable TOML meant
REINVENT never ran while the pipeline log recorded a successful 0.1-minute stage.

State lives in `<runs>/pipeline/state.json`, so a re-run skips completed stages and
`--from` is rarely needed.
"""
from __future__ import annotations

import argparse
import json
import hashlib
import os
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tnk1.utils.common import git_hash, load_config, sha256_file, write_json_atomic  # noqa: E402
from tnk1.utils.paths import repo_root  # noqa: E402

PY = sys.executable


@dataclass
class Stage:
    name: str
    argv: list[str]
    needs: list[str] = field(default_factory=list)      # paths, {proc}/{runs}/{ver} templated
    makes: list[str] = field(default_factory=list)
    note: str = ""
    optional: bool = False       # a failure is reported but does not stop the run
    gpu: bool = False
    # True for a stage whose OUTPUT does not depend on kinome_long_<version>.parquet, so
    # rebuilding the Stage-1 table does not invalidate it. `prior` reads the 788k corpus
    # straight from the feature store and never constructs a Ctx; `store` derives from
    # kinases.csv plus ESM-2. Without this they were reported STALE after every Stage-1
    # rebuild and would be retrained for hours to produce the same bytes.
    version_independent: bool = False
    # PROVENANCE KEY, for a stage that runs once per VARIANT rather than once per pipeline.
    #
    # `rl` runs once per RL objective and `cycle` once per cycle index, but both recorded
    # themselves in state.json under the bare stage name, so `state["rl"]` was ONE slot
    # shared by eight algorithms. `present` is computed from algorithm-specific artifacts
    # (runs/rl_<algo>/agent.pt) while `current` was read from that shared slot, so the
    # first objective to finish made every other objective's re-run skip itself -- and
    # exit 0 while doing it, so the batch looked successful in squeue and in last_run.json.
    #
    # On 2026-11-29 that discarded five 2.5-hour GPU runs. Jobs 2279-2293 were submitted to
    # validate the sequence-scale PG fix (ppo/rloo/drgrpo) and the collapse fix
    # (grpo/gflownet); nine printed `skip - already run against v3/76ab324c1825` and the
    # tenth failed on pool size. The quarantined invalid runs in
    # runs/_broken_sequence_scale_kl/ and runs/_degenerate_collapse/ are therefore still
    # what scripts/compare_sweeps.py reads, and the fixes have never been exercised.
    #
    # tests/test_cycle_isolation.py notes that a distinct --cycle makes `present` False and
    # so sidesteps this for a FRESH cycle number. It does not help a re-run of a cycle
    # number, or of an RL objective, whose output directory already exists -- which is
    # exactly what a fix needs to do. Keyed per variant, each gets its own record and log.
    pkey: str = ""

    @property
    def key(self) -> str:
        """state.json / last_run.json key. The variant key when there is one."""
        return self.pkey or self.name

    @property
    def log_name(self) -> str:
        """`runs/pipeline/<log_name>.log`. Per variant, so a sweep keeps every funnel.

        One shared `cycle.log` is why the pool -> gate -> audit -> Pareto counts for
        cycle_11..cycle_15 are unrecoverable: each run truncated the previous one's, and
        the surviving copy is the failed grpo attempt of 2026-11-29 20:38.
        """
        return self.key.replace(":", "_")


def build_plan(version: str, device: str, cycle: int, skip_retro: bool,
               allow_small_pool: bool = False,
               zoo_tag: str = "core", zoo_repeats: int = 10, rl_algo: str = "dap",
               stack_metric: str | None = None,
               sample_seed: int | None = None, critic_backend: str = 'ensemble') -> list[Stage]:
    S = lambda *a: [str(x) for x in a]
    stage3 = "scripts/run_stage3_transfer.py"
    stage4 = "scripts/run_stage4_uq.py"
    stage5 = "scripts/run_stage5_selectivity_admet.py"
    from rl_min.algos import ALGOS
    if rl_algo not in ALGOS:
        raise ValueError(f"Unknown RL algorithm: {rl_algo}")
    agent_dir = "{runs}/rl_min" if rl_algo == "dap" else f"{{runs}}/rl_{rl_algo}"
    prior_files = ["{proc}/rl_min/prior.pt", "{proc}/rl_min/vocab.txt", "{proc}/rl_min/prior_qc.json"]
    scoring_files = ["{proc}/kinome_long_{ver}.parquet", "{proc}/kinome_long_{ver}.parquet.sha256",
                     "{proc}/splits_{ver}.json", "{proc}/admet_bundles.pt"]
    if critic_backend == "ensemble":
        scoring_files.extend(["{proc}/ensemble", "{proc}/calibrator.pkl", "{proc}/ad.pkl",
                              "{proc}/kinase_store.npz"])
    elif critic_backend in ("selected", "zoo", "zoo_stack"):
        scoring_files.append(f"{{proc}}/{critic_backend}_bundle.pkl")
    else:
        raise ValueError(f"Unknown critic backend: {critic_backend}")
    plan = [
        Stage("preflight", S(PY, "scripts/run_stage0_check.py", "--version", version, "--strict"),
              note="environment, determinism, feature-store sha256, ADMET endpoint contract"),

        Stage("data", S(PY, "scripts/run_stage1_data.py", "--version", version),
              makes=["{proc}/kinome_long_{ver}.parquet", "{proc}/kinome_long_{ver}.parquet.sha256",
                     "{proc}/splits_{ver}.json"],
              note="extract -> standardize -> pActivity -> measurability filter -> freeze splits"),

        Stage("baselines", S(PY, "scripts/run_stage2_baselines.py", "--version", version),
              needs=["{proc}/kinome_long_{ver}.parquet", "{proc}/splits_{ver}.json"],
              makes=["{runs}/stage2_baselines.csv", "{runs}/stage2_baselines_folds.csv",
                     "{runs}/stage2_baselines_oof.csv", "{runs}/stage2_baselines.json"],
              note="baseline library under nested development scaffold CV"),

        Stage("store", S(PY, stage3, "store", "--device", device, "--version", version),
              needs=["{proc}/kinome_long_{ver}.parquet"],
              makes=["{proc}/kinase_store.npz"], gpu=True, version_independent=True,
              note="build kinase store from KLIFS and available domain sequences"),

        Stage("pretrain", S(PY, stage3, "pretrain", "--device", device, "--version", version),
              needs=["{proc}/kinome_long_{ver}.parquet"],
              makes=["{proc}/ssl_encoder.pt"], gpu=True, optional=True,
              note="masked-atom SSL on the unlabelled corpus (optional: trunk trains without it)"),

        Stage("lambda", S(PY, stage3, "lambda", "--device", device, "--version", version),
              needs=["{proc}/kinase_store.npz"],
              makes=["{runs}/loko_lambda.csv"], gpu=True, optional=True,
              note="leave-one-kinase-out tuning of the similarity weight lambda"),

        Stage("ablate", S(PY, stage3, "ablate", "--device", device, "--version", version),
              needs=["{proc}/kinase_store.npz"],
              makes=["{runs}/stage3_ablation.csv", "{runs}/stage3_ablation_raw.csv"], gpu=True, optional=True,
              note="A0-A7 ladder x 5 seeds: does the transfer stack beat a scratch D-MPNN?"),

        Stage("ens", S(PY, stage4, "train", "--device", device, "--version", version),
              needs=["{proc}/kinase_store.npz", "{proc}/kinome_long_{ver}.parquet", "{proc}/splits_{ver}.json"],
              makes=["{proc}/ensemble", "{proc}/ensemble/manifest.json"], gpu=True,
              note="heteroscedastic deep ensemble, one fine-tune per member"),

        Stage("oof", S(PY, stage4, "oof", "--device", device, "--version", version),
              needs=["{proc}/kinase_store.npz", "{proc}/kinome_long_{ver}.parquet", "{proc}/splits_{ver}.json"],
              makes=["{runs}/stage4_oof_predictions.csv", "{runs}/stage4_oof_predictions.json"], gpu=True,
              note="out-of-fold predictions for the calibrator"),

        Stage("calibrate", S(PY, stage4, "calibrate", "--device", device, "--version", version),
              needs=["{runs}/stage4_oof_predictions.csv", "{runs}/stage4_oof_predictions.json",
                     "{proc}/ensemble", "{proc}/kinase_store.npz", "{proc}/splits_{ver}.json"],
              makes=["{proc}/calibrator.pkl", "{proc}/ad.pkl"], gpu=True,
              note="empirical OOF calibration by scaffold + applicability domain"),

        Stage("compare", S(PY, stage4, "compare", "--device", device, "--version", version),
              needs=["{proc}/ensemble", "{proc}/calibrator.pkl"],
              makes=["{runs}/stage4_uq_comparison.csv"], gpu=True, optional=True,
              note="ensemble vs MC-dropout vs calibrated, on the held-out test fold"),

        Stage("critic", S(PY, "scripts/compare_critic.py", "--version", version),
              needs=["{runs}/stage4_oof_predictions.csv", "{runs}/stage4_oof_predictions.json",
                     "{runs}/stage2_baselines_oof.csv", "{runs}/stage2_baselines.json",
                     "{proc}/splits_{ver}.json", "{proc}/kinase_store.npz"],
              makes=["{runs}/critic_comparison.csv", "{runs}/critic_comparison.json",
                     "{runs}/critic_comparison_per_row.csv"],
              note="paired development comparison of the baseline library and neural ensemble"),

        Stage("admet", S(PY, stage5, "admet", "--device", device, "--version", version),
              needs=["{proc}/kinome_long_{ver}.parquet"],
              makes=["{proc}/admet_bundles.pt", "{runs}/stage5_admet_metrics.json"], gpu=True,
              note="7 TDC endpoints, 5-member D-MPNN ensemble each"),

        Stage("selectivity", S(PY, stage5, "selectivity", "--device", device, "--version", version),
              needs=["{proc}/ensemble", "{proc}/kinase_store.npz"],
              makes=["{runs}/stage5_selectivity_reference.csv"], gpu=True,
              note="ensemble-propagated off-target margins + pan-kinase control check"),

        # ---- the model zoo and the stacked critic (Cycle-03 additions) ---------------
        # Benchmark the larger library separately from prespecified model selection.
        Stage("zoo", S(PY, "scripts/run_stage2b_zoo.py", "--version", version,
                       "--tag", zoo_tag, "--repeats", zoo_repeats),
              needs=["{proc}/kinome_long_{ver}.parquet", "{proc}/splits_{ver}.json"],
              makes=["{runs}/stage2b_zoo_summary.csv", "{runs}/stage2b_zoo_oof.csv",
                     "{runs}/stage2b_zoo_folds.csv", "{runs}/stage2b_zoo.json"],
              note="nested-CV benchmark of every registered base model x representation"),

        # All base fitting is nested; neither global zoo nor neural OOF is reused.
        Stage("stack", S(PY, "scripts/run_stage4b_stack.py", "--version", version,
                         *(["--metric", stack_metric] if stack_metric else [])),
              needs=["{proc}/kinome_long_{ver}.parquet", "{proc}/splits_{ver}.json"],
              makes=["{runs}/stage4b_stack.json", "{runs}/stage4b_stack_oof.csv", "{proc}/stack.pkl"],
              note="fully nested scaffold evaluation of the classical selection procedure"),

        Stage("retrieval", S(PY, "scripts/run_screening_benchmark.py", "--version", version),
              needs=["{runs}/stage2_baselines_oof.csv", "{runs}/stage2_baselines.json",
                     "{runs}/stage4_oof_predictions.csv", "{runs}/stage4_oof_predictions.json",
                     "{runs}/stage4b_stack_oof.csv", "{runs}/stage4b_stack.json",
                     "{proc}/kinase_store.npz"],
              makes=["{runs}/screening_benchmark.json", "{runs}/screening_benchmark_rows.csv"],
              note="early retrieval of exact development IC50 and Kd observations on held-out scaffolds"),

        # Task selection is CPU-only, takes seconds, and its answer changes what the
        # kinome stage should be pretrained ON -- so it is a separate, cheap stage rather
        # than part of the expensive ladder.
        Stage("taskselect", S(PY, "scripts/run_stage3b_transfer.py", "--version", version,
                              "--task-selection-only"),
              needs=["{proc}/kinome_long_{ver}.parquet", "{proc}/splits_{ver}.json"],
              makes=["{runs}/stage3b_transfer_task_selection.csv"],
              note="per-donor-kinase SAR correlation with TNK1: which of the 491 help"),

        Stage("transfer", S(PY, "scripts/run_stage3b_transfer.py", "--version", version,
                            "--device", device),
              needs=["{proc}/kinome_long_{ver}.parquet", "{proc}/kinase_store.npz", "{proc}/splits_{ver}.json"],
              makes=["{runs}/stage3b_transfer.csv", "{runs}/stage3b_transfer.json"], gpu=True, optional=True,
              note="fine-tuning strategy ladder: LP-FT, surgical, gradual, SWA, mixout"),

        Stage("prior", S(PY, "-m", "rl_min.train_prior", "--device", device),
              makes=prior_files, gpu=True, version_independent=True,
              note="train and quality-check the SMILES prior"),

        Stage("rl", S(PY, "-m", "rl_min.run_rl", "--scorer", "pipeline",
                      "--algo", rl_algo, "--prior", prior_files[0], "--vocab", prior_files[1],
                      "--out", agent_dir, "--version", version, "--device", device),
              needs=prior_files + scoring_files,
              makes=[f"{agent_dir}/{name}" for name in ("agent.pt", "history.csv", "meta.json",
                                                        "best_molecules.csv", "baseline.json")],
              gpu=True, pkey=f"rl:{rl_algo}",
              note=f"{rl_algo} policy optimisation and fixed-reward evaluation"),

        Stage("cycle", S(PY, "scripts/run_stage8_cycle.py", "prepare", "--cycle", cycle,
                         "--device", device, "--version", version,
                         *(["--sample-seed", sample_seed] if sample_seed is not None else []),
                         *(["--skip-retro"] if skip_retro else []),
                         *(["--allow-small-pool"] if allow_small_pool else []),
                         "--agent", f"{agent_dir}/agent.pt", "--vocab", prior_files[1]),
              needs=[f"{agent_dir}/agent.pt", f"{agent_dir}/meta.json", prior_files[1]] + scoring_files,
              makes=["{runs}/cycle_{cyc:02d}/candidates_pre_docking.csv",
                     "{runs}/cycle_{cyc:02d}/funnel.json", "{runs}/cycle_{cyc:02d}/docking_request.csv"],
              gpu=True, optional=True, pkey=f"cycle:{cycle}",
              note="sample the verified agent, apply filters and audit the candidate pool"),

        Stage("report", S(PY, "scripts/run_stage9_report.py"),
              optional=False,
              note="prospective hit rates from wet-lab returns (no-op until Team B reports)"),
    ]
    if critic_backend != 'ensemble':
        bundle = f'{{proc}}/{critic_backend}_bundle.pkl'
        export = Stage('export', S(PY, 'scripts/export_selected_predictor.py', '--version', version,
                                  '--backend', critic_backend),
                       needs=['{proc}/kinome_long_{ver}.parquet', '{proc}/splits_{ver}.json'],
                       makes=[bundle], note='fit critic with held-out calibration and matching applicability')
        plan.insert(next(i for i, s in enumerate(plan) if s.name == 'rl'), export)
    return plan


def expand(p: str, ctx: dict) -> Path:
    import re
    # Substitute only pipeline tokens; literal braces occur in Windows sandbox paths.
    def replace(match):
        key, spec = match.group(1), match.group(2)
        return format(ctx[key], spec[1:] if spec else '')
    return Path(re.sub(r'\{(proc|runs|ver|cyc)(:[^}]+)?\}', replace, p))


def dataset_fingerprint(proc: Path, version: str) -> str:
    """The frozen Stage-1 table's sha256, read from its sidecar.

    This is the provenance key for every downstream stage. Without it, "the output file
    exists" is mistaken for "the output is current": `data/processed/ensemble/` was trained
    on kinome_long_v1.parquet (426,286 rows, the pre-filter table), so a v3 run that merely
    checked for the directory's existence would skip retraining and the 1,103,498-row
    filtered table would never reach a model. Results would then be attributed to v3 while
    actually coming from v1 -- a provenance error no checksum catches, because each
    individual file is internally consistent.
    """
    side = proc / f"kinome_long_{version}.parquet.sha256"
    if side.exists():
        return side.read_text().strip()
    p = proc / f"kinome_long_{version}.parquet"
    return sha256_file(p) if p.exists() else ""


def stage_is_current(state: dict, name: str, version: str, fp: str,
                     version_independent: bool = False, execution_sha256=None) -> tuple[bool, str]:
    """Has this stage already run against THIS version and THIS dataset fingerprint?"""
    rec = state.get(name)
    if not rec:
        return False, "no provenance record"
    if execution_sha256 is not None and rec.get('execution_sha256') != execution_sha256:
        return False, 'code, config, command, inputs or saved outputs changed'
    if version_independent:
        return True, "current (output does not depend on the dataset version)"
    if rec.get("version") != version:
        return False, f"built for version {rec.get('version')!r}, not {version!r}"
    if fp and rec.get("dataset_sha256") and rec["dataset_sha256"] != fp:
        return False, (f"built from dataset {rec['dataset_sha256'][:12]}..., "
                       f"current is {fp[:12]}...")
    return True, "current"


def execution_fingerprint(root, cfg, stage, ctx):
    """Bind a completed run to code, inputs and the exact output files it saved."""
    h = hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode())
    h.update(json.dumps(stage.argv).encode())
    for folder in ('tnk1', 'rl_min', 'scripts'):
        for p in sorted((Path(root) / folder).rglob('*.py')):
            h.update(p.relative_to(root).as_posix().encode())
            h.update(p.read_bytes())
    for need in (*stage.needs, *stage.makes):
        p = expand(need, ctx)
        h.update(str(p).encode())
        files = sorted(f for f in p.rglob('*') if f.is_file()) if p.is_dir() else [p]
        for f in files:
            h.update(str(f).encode())
            h.update(sha256_file(f).encode() if f.is_file() else b'MISSING')
    return h.hexdigest()


def input_versions(plan, state, stage, ctx) -> dict:
    """Which dataset version each artifact this stage CONSUMES was built for.

    THE PROVENANCE HOLE THIS CLOSES. `state[stage]` records the version and dataset
    fingerprint of the table the stage was *invoked* against -- not of the artifacts it
    read. On the v4 campaign that produced a run record which is, read literally, false:

        "rl":    {"version": "v3", "dataset_sha256": "76ab324c..."}   <- the label
        "ens":   {"version": "v4", "dataset_sha256": "8fba70eb..."}   <- the critic weights
        "critic","oof","admet","calibrate","selectivity","compare": all v4

    `rl` and `cycle` were launched with `--version v3`, so they loaded the v3 table, but
    the reward they optimised came from `{proc}/ensemble`, `{proc}/calibrator.pkl`,
    `{proc}/ad.pkl` and `{proc}/admet_bundles.pt`, every one of which had been retrained
    on v4 four days earlier. Those paths carry no version in their names, so nothing
    collided and nothing warned. Every candidate set from that campaign is stamped v3 and
    was scored by a v4 critic.

    `stage_is_current` cannot catch it: by mtime the v4 artifacts are OLDER than the rl
    run that consumed them, so the stage is legitimately "current". The disagreement is
    between the stage's own label and its inputs' labels, which is what this reports.

    Mixing is not always wrong -- `prior`, `store` and `pretrain` are shipped pre-built
    against v3 on purpose -- so this records and warns rather than refusing, and
    `--strict-provenance` turns it into a hard stop for a run whose numbers get published.
    """
    producer = {}
    for st in plan:
        for m in st.makes:
            producer[str(expand(m, ctx))] = st.key
    out = {}
    for n in stage.needs:
        path = str(expand(n, ctx))
        who = producer.get(path)
        if who and who in state:
            v = state[who].get("version")
            if v:
                out[path] = {"stage": who, "version": v}
    return out


def artifact_ok(p: Path) -> bool:
    """Present and non-trivial. A directory must contain something; a file must be non-empty.

    An empty `ensemble/` directory used to satisfy an `exists()` check and let Stage 7
    start, which then died inside `Ensemble.__init__`'s assert. Same class of bug as the
    `Path.glob()` truthiness defect in run_stage0_check.py.
    """
    if not p.exists():
        return False
    if p.is_dir():
        return any(p.iterdir())
    return p.stat().st_size > 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", default="v3",
                    help="dataset version for kinome_long_<v>.parquet (default v3, the "
                         "measurability-filtered table)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--cycle", type=int, default=2)
    ap.add_argument("--sample-seed", type=int, default=None,
                    help="pool-sampling seed for the cycle stage. run_stage8_cycle.py "
                         "defaults it to --cycle, so comparing several RL objectives -- "
                         "each of which needs its own --cycle to avoid overwriting "
                         "runs/cycle_NN -- would otherwise vary the seed alongside the "
                         "algorithm. Pin it to hold everything but the policy constant.")
    ap.add_argument("--config", default=None)
    ap.add_argument("--from", dest="from_stage", default=None)
    ap.add_argument("--to", dest="to_stage", default=None)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--skip", nargs="*", default=[])
    ap.add_argument("--force", action="store_true",
                    help="re-run stages whose outputs already exist")
    ap.add_argument("--keep-going", action="store_true",
                    help="continue after a required stage fails (default: stop)")
    routes = ap.add_mutually_exclusive_group()
    routes.add_argument("--skip-retro", action="store_true", default=True,
                        help="bypass AiZynthFinder in the standalone cycle (default)")
    routes.add_argument("--with-retro", dest="skip_retro", action="store_false",
                        help="require route screening using configs/aizynth.yml")
    ap.add_argument("--assume-current", action="store_true",
                    help="adopt existing outputs whose provenance does not match this "
                         "version/dataset instead of rebuilding them")
    ap.add_argument("--allow-small-pool", action="store_true",
                    help="let Stage 8 proceed when the agent cannot supply al.pool_size "
                         "unique molecules. Every downstream survival rate is then over "
                         "the pool actually sampled, not over al.pool_size -- needed for "
                         "a collapsed agent such as ahc, and reported in the cycle log")
    ap.add_argument("--strict-provenance", action="store_true",
                    help="refuse to run a stage whose INPUT artifacts were built for a "
                         "different dataset version. Off by default because `prior`, "
                         "`store` and `pretrain` ship pre-built against v3 on purpose; "
                         "turn it on for a run whose numbers get published")
    ap.add_argument("--plan", action="store_true", help="print the plan and exit")
    # --- Cycle-03 stage parameters ---------------------------------------------------
    ap.add_argument("--zoo-tag", default="all",
                    help="`zoo` stage: which shortlist to benchmark (core|slow|probe)")
    ap.add_argument("--zoo-repeats", type=int, default=10,
                    help="`zoo` stage: repeated-CV repeats; correlated folds are not "
                         "independent datasets. 1 reuses only the frozen splits")
    ap.add_argument("--stack-metric", default=None,
                    choices=["rmse", "mae", "spearman"],
                    help="evaluation-only metric override; defaults to critic.selection_metric")
    from rl_min.algos import ALGOS
    ap.add_argument("--rl-algo", choices=ALGOS, default=None,
                    help="Policy objective. Defaults to rl.strategy in the selected configuration.")
    ap.add_argument("--timeout", type=float, default=None,
                    help="per-stage timeout in seconds (default: none)")
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    root = repo_root()
    proc, runs = Path(cfg["paths"]["processed"]), Path(cfg["paths"]["runs"])
    ctx = {"proc": proc, "runs": runs, "ver": a.version, "cyc": a.cycle}

    fp = dataset_fingerprint(proc, a.version)
    plan = build_plan(a.version, a.device, a.cycle, a.skip_retro,
                      allow_small_pool=a.allow_small_pool,
                      zoo_tag=a.zoo_tag, zoo_repeats=a.zoo_repeats,
                      rl_algo=a.rl_algo or cfg.get("rl", {}).get("strategy", "dap"), stack_metric=a.stack_metric,
                      sample_seed=a.sample_seed,
                      critic_backend=cfg.get('critic', {}).get('backend', 'ensemble'))
    for stage in plan:
        if stage.name == "prior" and cfg.get("rl_min", {}).get("corpus"):
            from tnk1.utils.paths import feature_file
            stage.needs.append(str(feature_file(cfg["rl_min"]["corpus"])))
        if stage.name == "selectivity":
            stage.needs.append(str(Path(cfg["paths"]["raw"]) / "reference_panel.csv"))
        if stage.name == "admet":
            from tnk1.utils.paths import feature_file
            local = Path(feature_file("admet_7endpoints.parquet"))
            if local.is_file():  # Otherwise train_endpoint uses the TDC fallback.
                stage.needs.append(str(local))
        if stage.name == "cycle" and "--skip-retro" not in stage.argv:
            stage.needs.append(str(root / "configs" / "aizynth.yml"))
        if stage.name == "store" and cfg.get("data", {}).get("kinase_table"):
            stage.needs.append(cfg["data"]["kinase_table"])
        if stage.name in {"ablate", "lambda", "ens", "oof", "transfer", "calibrate", "compare", "critic", "retrieval", "selectivity"}:
            for need in ("{proc}/splits_{ver}.json", "{proc}/kinome_long_{ver}.parquet"):
                if need not in stage.needs:
                    stage.needs.append(need)
            if cfg.get("data", {}).get("allow_transductive_ssl", False):
                stage.needs.append("{proc}/ssl_encoder.pt")
    # Keep all producer declarations for version checks even on single-stage Slurm jobs.
    producer_plan = plan
    names = [s.name for s in plan]

    # stage selection
    if a.only:
        unknown = [n for n in a.only if n not in names]
        if unknown:
            raise SystemExit(f"unknown stage(s) {unknown}; known: {names}")
        plan = [s for s in plan if s.name in a.only]
        for s in plan:
            s.optional = False  # Explicitly requested stages must propagate failures.
    else:
        if a.from_stage:
            if a.from_stage not in names:
                raise SystemExit(f"unknown --from {a.from_stage!r}; known: {names}")
            plan = plan[names.index(a.from_stage):]
        if a.to_stage:
            cur = [s.name for s in plan]
            if a.to_stage not in cur:
                raise SystemExit(f"unknown --to {a.to_stage!r}; remaining: {cur}")
            plan = plan[: cur.index(a.to_stage) + 1]
    plan = [s for s in plan if s.name not in set(a.skip)]

    state_dir = runs / "pipeline"
    if not a.plan:
        state_dir.mkdir(parents=True, exist_ok=True)
    state_p = state_dir / "state.json"
    state = json.loads(state_p.read_text()) if state_p.exists() else {}

    # Explicit stage runs may use a pre-frozen dataset from the deployment archive.
    if not a.plan and fp and "data" not in state:
        tbl = proc / f"kinome_long_{a.version}.parquet"
        if artifact_ok(tbl) and artifact_ok(proc / f"splits_{a.version}.json"):
            try:
                from tnk1.utils.common import verify_locked
                verify_locked(tbl)
                state["data"] = {"version": a.version, "dataset_sha256": fp,
                                 "at": "self-certified via .sha256 sidecar"}
                write_json_atomic(state_p, state)
            except Exception as e:
                print(f"[data] sidecar does NOT verify ({type(e).__name__}: {e}); "
                      f"treating the table as stale")

    if a.plan:
        print(f"Plan  (version={a.version}, device={a.device}, cycle={a.cycle})")
        print(f"  config    {cfg['_config_path']}")
        print(f"  processed {proc}\n  runs      {runs}\n")
        print(f"  dataset   {fp[:16] or '(stage 1 not run)'}\n")
        for s in plan:
            present = all(artifact_ok(expand(m, ctx)) for m in s.makes) if s.makes else False
            cur, why = stage_is_current(state, s.key, a.version, fp,
                                        s.version_independent,
                                        execution_fingerprint(root, cfg, s, ctx))
            if present and cur:
                flag = "done"
            elif present:
                flag = "STALE"
            elif s.optional:
                flag = "opt "
            else:
                flag = "    "
            print(f"  [{flag}] {s.name:<12} {s.note}")
            if flag == "STALE":
                print(f"            !! {why}")
            for m in s.makes:
                print(f"            -> {expand(m, ctx)}")
        return 0

    print(f"=== pipeline  version={a.version} device={a.device} ===")
    print(f"config {cfg['_config_path']}")
    print(f"git    {git_hash()}")
    print(f"stages {[s.name for s in plan]}\n")

    run_meta = {"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "version": a.version,
                "device": a.device, "git": git_hash(), "config": cfg["_config_path"],
                "stages": {}}
    overall = 0

    for s in plan:
        tag = f"[{s.name}]"
        made = [expand(m, ctx) for m in s.makes]
        present = bool(s.makes) and all(artifact_ok(m) for m in made)
        current, why = stage_is_current(state, s.key, a.version, fp,
                                        s.version_independent,
                                        execution_fingerprint(root, cfg, s, ctx))
        if present and current and not a.force:
            print(f"{tag} skip - already run against {a.version}/{fp[:12] or 'n-a'} "
                  f"(provenance key {s.key!r})")
            run_meta["stages"][s.key] = {"status": "skipped", "reason": "current"}
            continue
        if present and not current and not a.force and not a.assume_current:
            # The artifacts exist but were not produced from this dataset. Re-running is the
            # safe default; `--assume-current` adopts them if you know they are fine.
            print(f"{tag} STALE - outputs exist but {why}; re-running")
        if present and not current and a.assume_current:
            print(f"{tag} adopt - outputs exist, {why}, --assume-current given")
            state[s.key] = {"version": a.version, "dataset_sha256": fp,
                            "at": time.strftime("%Y-%m-%dT%H:%M:%S"), "adopted": True}
            run_meta["stages"][s.key] = {"status": "adopted", "reason": why}
            write_json_atomic(state_p, state)
            continue

        inputs = input_versions(producer_plan, state, s, ctx)
        mixed = {k: v for k, v in inputs.items() if v["version"] != a.version}
        if mixed:
            lines = "\n    ".join(
                f"{v['version']}  {k}  (built by stage {v['stage']!r})"
                for k, v in sorted(mixed.items(), key=lambda kv: kv[1]["version"]))
            msg = (f"{tag} MIXED PROVENANCE - running against {a.version}, but these "
                   f"inputs were built for another version:\n    " + lines)
            if a.strict_provenance:
                raise SystemExit(msg + f"\n{tag} --strict-provenance given; refusing. "
                                 f"Rebuild the inputs for {a.version}, or drop the flag "
                                 f"and accept a mixed run record.")
            print(msg, flush=True)
            print(f"{tag}   recorded in state.json as `input_versions`. Do NOT describe "
                  f"this stage's outputs as pure {a.version}.", flush=True)

        missing = [str(expand(n, ctx)) for n in s.needs if not artifact_ok(expand(n, ctx))]
        if missing:
            msg = f"{tag} BLOCKED - missing input(s):\n    " + "\n    ".join(missing)
            print(msg)
            run_meta["stages"][s.key] = {"status": "blocked", "missing": missing}
            if not s.optional and not a.keep_going:
                overall = 1
                break
            overall = overall or (0 if s.optional else 1)
            continue

        # Invalidate the success marker before touching this stage's old outputs.
        # A preempted --force rerun must not leave partial outputs eligible for reuse.
        if s.key in state:
            del state[s.key]
            write_json_atomic(state_p, state)
        argv_r = [x.format(**ctx) if isinstance(x, str) else x for x in s.argv]
        log_p = state_dir / f"{s.log_name}.log"
        print(f"{tag} {s.note}")
        print(f"{tag} $ {' '.join(shlex.quote(x) for x in argv_r)}")
        print(f"{tag} log -> {log_p}")
        t0 = time.time()
        with open(log_p, "w", encoding="utf-8") as fh:
            fh.write(f"# {' '.join(argv_r)}\n# cwd={root}\n\n")
            fh.flush()
            # Propagate the config to every child via $TNK1_CONFIG rather than appending
            # `--config` to each stage's argv. One place instead of eighteen, and it also
            # reaches the `python -m rl_min.*` stages, which resolve their config through
            # `default_config()`.
            #
            # This was a real bug while writing this file: `--config` was accepted here and
            # passed to NOTHING, so a run launched with a scratch config silently executed
            # every stage against configs/default.yaml -- i.e. against the real
            # data/processed tree. Exactly the class of defect this runner exists to catch,
            # and it was caught by watching which directory the first stage touched.
            env = {**os.environ, "PYTHONUNBUFFERED": "1",
                   "TNK1_CONFIG": str(cfg["_config_path"])}
            try:
                rc = subprocess.call(argv_r, cwd=root, stdout=fh,
                                     stderr=subprocess.STDOUT, env=env, timeout=a.timeout)
            except subprocess.TimeoutExpired:
                rc = 124
                fh.write(f"\n# TIMEOUT after {a.timeout}s\n")
        dt = time.time() - t0

        # "exited 0" is not success: the artifact must exist. This is the Stage-7 failure
        # mode from docs/archive/CHANGES_V2.md, where the stage logged success and produced nothing.
        absent = [str(m) for m in made if not artifact_ok(m)]
        ok = rc == 0 and not absent
        status = "ok" if ok else ("failed" if rc else "no-output")
        run_meta["stages"][s.key] = {
            "status": status, "returncode": rc, "seconds": round(dt, 1),
            "log": str(log_p), "missing_outputs": absent,
        }
        if ok:
            print(f"{tag} ok in {dt/60:.1f} min")
            for m in made:
                sz = m.stat().st_size if m.is_file() else sum(
                    f.stat().st_size for f in m.rglob('*') if f.is_file())
                print(f"{tag}   -> {m}  ({sz/1e6:.1f} MB)")
            if s.makes:
                # Re-read the fingerprint: the `data` stage is what creates it.
                cur_fp = dataset_fingerprint(proc, a.version)
                state[s.key] = {"version": a.version, "dataset_sha256": cur_fp,
                                'execution_sha256': execution_fingerprint(root, cfg, s, ctx),
                                "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                "seconds": round(dt, 1)}
                if inputs:
                    state[s.key]["input_versions"] = inputs
                if mixed:
                    state[s.key]["mixed_provenance"] = sorted(
                        {v["version"] for v in mixed.values()} | {a.version})
        else:
            print(f"{tag} FAILED after {dt/60:.1f} min (exit {rc})")
            if absent:
                print(f"{tag}   command exited {rc} but these were not produced:")
                for m in absent:
                    print(f"{tag}     {m}")
            print(f"{tag}   last 25 log lines:")
            try:
                for line in log_p.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]:
                    print(f"{tag}   | {line}")
            except OSError:
                pass
            if s.optional:
                print(f"{tag}   stage is optional; continuing")
            else:
                overall = 1
                if not a.keep_going:
                    print(f"\nStopping. Fix the above, then resume with:\n"
                          f"  python scripts/run_pipeline.py --version {a.version} --from {s.name}")
                    break

        write_json_atomic(state_p, state)
        write_json_atomic(state_dir / "last_run.json", run_meta)

    run_meta["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    run_meta["exit"] = overall
    write_json_atomic(state_dir / "last_run.json", run_meta)
    write_json_atomic(state_p, state)

    print("\n=== summary ===")
    for n, m in run_meta["stages"].items():
        extra = f" ({m['seconds']/60:.1f} min)" if "seconds" in m else ""
        print(f"  {m['status']:<9} {n}{extra}")
    print(f"\nrun record -> {state_dir / 'last_run.json'}")
    return overall


if __name__ == "__main__":
    raise SystemExit(main())
