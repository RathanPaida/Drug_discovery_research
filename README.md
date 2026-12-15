# TNK1 research pipeline

One codebase for local and Slurm execution: data preparation, scaffold-based model
evaluation, calibrated prediction, molecular generation and candidate screening.
Generated molecules are computational proposals; TNK1 inhibition and selectivity
require experimental validation.

**Research update** — The [TNK1 study plan](docs/TNK1_SCREENING_STUDY.md) explains
the new development benchmark and the corrected TP-0903 reference. The old docking
comparison and the manuscript's worldwide novelty and patent claims are unsupported.

## Layout

| Directory | Purpose |
|---|---|
| `tnk1/` | Shared modelling, uncertainty, scoring and screening implementation |
| `rl_min/` | Generator and reinforcement-learning algorithms |
| `scripts/` | Command-line entry points, orchestration and packaging |
| `configs/` | Local/HPC profiles and environment specifications |
| `hpc/` | Slurm submission, environment setup and result packaging |
| `tests/` | One shared regression suite |
| `notebooks/` | Thin launcher for the command-line pipeline |
| `data/` | Raw inputs, feature store, frozen datasets and model artifacts |
| `runs/` | Experiment outputs and separately archived HPC results |
| `docs/` | Current guides, historical reports and maintenance records |
| `paper/` | Manuscript sources and reproducible result analyses |

## Start here

- [Runbook: environment, validation, training and deployment](docs/RUNBOOK.md)
- [Layout and old-to-new path mapping](docs/REPOSITORY_LAYOUT.md)
- [HPC campaign prerequisites](docs/HPC_COMPLETE_CAMPAIGN.md)

From a configured environment at the repository root:

```bash
python -m pytest -q
python scripts/run_pipeline.py --version v3 --plan
```

Build an HPC upload archive directly from the canonical checkout:

```bash
python scripts/package_hpc.py --out dist/tnk1_hpc.tar.gz --with-data --version v3
```

Omit `--with-data` for a code-only archive. The extracted project is
`tnk1_pipeline/`. No copied source tree is maintained.

## Research evidence

- [Results, novelty assessment and research plan](docs/RESULTS_PIPELINE_NOVELTY_PLAN_2026_12_10.md)
- [Reliability fixes and retraining requirements](docs/PIPELINE_RELIABILITY_UPGRADE_2026_12_11.md)
- [Data provenance](docs/DATA_PROVENANCE.md)
- [Historical v3 results](docs/reports/RUN_REPORT_V3_HPC.md)

The default classical predictor uses its own calibration/applicability bundle.
Historical checkpoints must not be adopted as evidence for changed code. Archived
reports describe older versions; software tests and structural novelty do not
establish biological activity.
