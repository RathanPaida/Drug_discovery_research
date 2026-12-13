# Running the shared TNK1 pipeline

Run commands from the checkout root. Local and HPC execution share the same
packages, scripts, tests and configuration directory.

## Environment and inputs

Use Python 3.10 or newer. For local chemistry/modelling work:

```bash
python -m pip install -r requirements-core.txt
python -m pip install -r requirements-chem.txt
```

For Slurm, use `bash hpc/setup_env.sh` instead. Conda specifications live in
`configs/environments/`; generated runtime environments are not source files.
Large inputs/checkpoints are not tracked in Git. Restore the feature store to
`data/features/`, or set `TNK1_FEATURES_DIR` to an external store.

```bash
python -m tnk1.utils.verify_features
python -m pytest -q
python scripts/run_stage0_check.py --version v3 --strict
```

Missing assets are failures. Docking requires Vina and a prepared receptor;
retrosynthesis requires the files configured in `configs/aizynth.yml`.

## Isolated experiments

The frozen table and splits must already exist. Preparation verifies inputs and
refuses a nonempty destination:

```bash
python scripts/prepare_reliable_run.py --config configs/default.yaml --version v3 --out runs/experiment_new
python scripts/run_pipeline.py --config runs/experiment_new/config.yaml --version v3 --only stack export admet prior rl cycle --plan
```

For model evaluation, use the isolated configuration above. These stages use
development scaffolds. The baseline summary reports mean fold RMSE across exact
pActivity measurements. The stack refits base models inside selection folds.

```bash
python scripts/run_pipeline.py --config runs/experiment_new/config.yaml --version v3 --device cpu --only baselines stack
python scripts/run_pipeline.py --config runs/experiment_new/config.yaml --version v3 --device cuda --only store transfer
python scripts/run_pipeline.py --config runs/experiment_new/config.yaml --version v3 --device cuda --only ens oof calibrate critic
```

The store stage rebuilds kinase features. With accession IDs in the sequence field,
it uses KLIFS pockets alone. ESM-2 requires actual domain sequences. The transfer
ladder compares strategies and leaves the ensemble recipe fixed. The ensemble
shares one pretrained trunk per split by default. Its OOF calibration is empirical.
Use `--only compare` once after fixing the neural recipe to evaluate it on final
test rows. This evaluates the neural ensemble only.

For the classical predictor, run CPU evaluation and export first:

```bash
python scripts/run_pipeline.py --config runs/experiment_new/config.yaml --version v3 --only stack export --device cpu
```

Inspect nested metrics and bundle metadata before interpreting results. Train the
remaining prerequisites, then the generator:

```bash
python scripts/run_pipeline.py --config runs/experiment_new/config.yaml --version v3 --only admet prior --device cuda
python scripts/run_pipeline.py --config runs/experiment_new/config.yaml --version v3 --only rl cycle --device cuda
```

These are substantial jobs. `--only` does not create missing prerequisites.
The runner records state under the configured results directory; changes to code,
configuration or inputs invalidate previous completion records. Do not adopt
historical artifacts using `--assume-current`.

## HPC and notebooks

`python scripts/package_hpc.py --out dist/tnk1_hpc.tar.gz --with-data --version v3`
builds an archive from the current checkout. Omit `--with-data` when transferring
inputs separately. Existing archives are never overwritten. Trained predictors,
SSL checkpoints, previous stage state and copied Python environments are excluded.

After uploading and extracting, enter `tnk1_pipeline/` and run the following
for training and development evaluation.

```bash
bash hpc/setup_env.sh &&
bash hpc/preflight.sh --models-only &&
bash hpc/run_pipeline.sh full --models-only
```

Use `bash hpc/run_pipeline.sh full --models-only --dry-run` to preview submission.
For full generation, registry checks and docking, follow
[the campaign guide](HPC_COMPLETE_CAMPAIGN.md).

`notebooks/pipeline.ipynb` is an optional interactive launcher. It delegates to
`scripts/run_pipeline.py` and displays a plan by default. It contains no separate
training or scoring implementation.

## Historical evidence

Imported HPC results are at `runs/archive/hpc_export/`. Executed legacy notebooks,
the old notebook generator/launcher and the GAMA reference submission are preserved
in [the legacy archive](archive/legacy_interfaces_2026_12_13.zip).
They are historical records, not current execution instructions.
Read the [reliability guide](PIPELINE_RELIABILITY_UPGRADE_2026_12_11.md) and
[results audit](RESULTS_PIPELINE_NOVELTY_PLAN_2026_12_10.md) before making claims.
