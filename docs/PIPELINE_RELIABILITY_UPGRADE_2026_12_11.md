# Pipeline reliability revision — 11 December 2026

**Layout update, 13 December:** local and HPC execution now share one checkout.
The former source mirror was consolidated; use `scripts/package_hpc.py` for deployment.
See [the current layout](REPOSITORY_LAYOUT.md). Test counts below describe the
11 December validation before consolidation.

This revision implements the highest-priority engineering fixes from the
[results, pipeline and novelty audit](RESULTS_PIPELINE_NOVELTY_PLAN_2026_12_10.md).
It does not establish improved predictive performance or biological activity.
Historical results and checkpoints have been preserved. New model artifacts must
be trained and evaluated before new scientific claims or generation campaigns.

## Changes implemented

| Area | New behavior | Relevant implementation |
|---|---|---|
| Model selection | The whole classical selection procedure is refitted inside every outer scaffold fold, including base hyperparameters and combiner choice. Global neural/zoo OOF predictions are not recycled into nested validation. | `tnk1/zoo/selection.py`, `scripts/run_stage4b_stack.py` |
| Selection reporting | `nested_report` estimates the procedure's development-set performance. Internal `cv_risk` is labelled selection risk. Evaluation and export share the configured model list, metric, tuning policy and seed unless explicitly overridden for an evaluation ablation. | Stage 4b, `scripts/compare_sweeps.py` |
| Deployment | Classical critics load an offline-fitted bundle containing predictor, matching calibrator, applicability model and provenance. Scoring no longer fits a replacement critic on demand. Missing or stale bundles fail closed. | `tnk1/zoo/production.py`, `tnk1/zoo/deployment.py` |
| Calibration | Reserve approximately 25% of development scaffolds before target selection. Exclude calibration and test scaffolds from every panel fit. Calibrate the actual deployed total uncertainty scale on the reserved rows. | `production.fit_bundle` |
| Applicability | The primary target's fitted transforms define the latent space. The second distance uses 2,048-dimensional Morgan counts. | `tnk1/zoo/scoring.py`, `tnk1/uq/applicability.py` |
| Selectivity | Classical/synthetic members no longer imply learned covariance between targets. The penalty uses marginal target/off-target uncertainty; absent panel predictions stop scoring. | `tnk1/selectivity/selectivity.py`, `tnk1/rl/scorer.py` |
| Acceptance | Keep reward recentering separate from the absolute +1.5 predicted margin. Stage 8 records qualification counts; campaign shortlists and final screening enforce the threshold. No qualifying candidates means an empty qualified shortlist. | `run_stage8_cycle.py`, `run_campaign.py`, `configs/final_screen.yaml` |
| ADMET | Local endpoint data use scaffold groups rather than random rows. Each endpoint owns preprocessing fitted on its training partition, records split SMILES, and saves held-out regression or classification metrics. | `tnk1/admet/admet.py`, Stage 5 |
| Neural evaluation | OOF/transfer folds exclude held-out compounds from donor fitting and fit descriptors on the fold's training rows. Reusing global SSL is disabled in these evaluations unless explicitly declared transductive. | `tnk1/context.py`, Stages 3b and 4 |
| Resuming runs | Stage fingerprints include source contents, configuration, command and declared inputs. Legacy state is no longer sufficient evidence that changed code has run. | `scripts/run_pipeline.py` |
| HPC parity | Updated Python source, defaults, tests and helper scripts are synchronized into `TO_RUN_ON_GPU`. Full/fast profiles select the classical backend and export before RL; the small neural smoke profile remains available. | `TO_RUN_ON_GPU/` |

The default prespecified selection library is `rf_fp`, `extratrees`, and
`gp_tanimoto`, with RMSE selection. The larger model zoo remains a separate
benchmark. The exported selected predictor uses a classical off-target companion;
it does not require a neural ensemble or neural applicability artifact.

### Scoring bundle compatibility

Schema 3 binds the predictor, fitted applicability domain and calibrator to one
export. A single winner uses its own scaled features. Stacks concatenate distinct
input representations in member order, once per representation. For example,
`rf_fp` has 2,048 inputs and `rf` adds 200 transformed descriptors. The optional
`critic.zoo_rep` overrides the representation for the zoo model or stack. For
`selected` it affects only the companion panel.

Re-export older classical bundles with `scripts/export_selected_predictor.py`
using the same config, version and backend as RL. Rerun RL before preparing a
pool with the replacement bundle. RL and Stage 8 check panel predictions,
calibrated intervals and both applicability distances before sampling. The
neural path checks its Stage 4 manifest and runs the same scoring checks.

## Interpretation limits

- Reserving calibration scaffolds reduces the already small training set. The
  selected model and its accuracy can change. Stage 4b evaluates the selection
  procedure on development folds; it does not measure the final exported model
  trained on the smaller post-reservation subset.
- Calibrated intervals have an empirical interpretation under scaffold shift.
  Ordinary exchangeability and coverage for adaptively generated molecules are
  not established. Selectivity penalties are heuristics, not simultaneous
  calibrated confidence bounds for the entire kinase panel.
- Pooled labels are pActivity and mix assay types; they are not uniformly pIC50.
  Assay-stratified evaluation and matched target/off-target measurements remain
  necessary. Endpoint Brier/AUC reporting does not itself calibrate probabilities.
- The neural comparator retains its legacy model/calibrator file layout and OOF
  calibration approach. It does not acquire the new classical bundle's independent
  calibration design merely by changing preprocessing. Retrain it in an isolated
  directory for a comparison; legacy descriptor caches now require provenance.
- Global SSL exposure remains possible when explicitly enabled. Record that
  choice and keep strict versus transductive results separate.
- Local structural novelty and docking do not establish biological activity,
  worldwide uniqueness or methodological novelty. The original audit records
  the relevant prior work and remaining evidence gaps.

## Start a clean run

A fresh local configuration has been prepared at
`runs/reliable_20261211/config.yaml`. It contains only verified frozen input data
and the kinase store, with new processed/results destinations. No old predictor,
calibrator, descriptor scaler, ADMET model, SSL encoder or generator was copied.
Its absolute Windows paths are machine-specific; prepare a new configuration
after uploading the HPC package.

To prepare another destination from the repository root:

```bash
python scripts/prepare_reliable_run.py --config configs/default.yaml --version v3 --out runs/reliable_new
```

The helper verifies the frozen table hash and refuses a nonempty destination.
Inspect the planned stages without launching training:

```bash
python scripts/run_pipeline.py --config runs/reliable_20261211/config.yaml --version v3 --only stack export admet prior rl cycle --plan
```

Run the corrected classical evaluation and export first:

```bash
python scripts/run_pipeline.py --config runs/reliable_20261211/config.yaml --version v3 --only stack export --device cpu
```

After reviewing the new nested metrics and calibration metadata, train fresh
endpoint models and the generator prior, then perform the controlled RL run:

```bash
python scripts/run_pipeline.py --config runs/reliable_20261211/config.yaml --version v3 --only admet prior --device cuda
python scripts/run_pipeline.py --config runs/reliable_20261211/config.yaml --version v3 --only rl cycle --device cuda
```

Those are substantial training jobs, not validation commands. They have not been
launched as part of this repair. Do not use `--assume-current` to adopt historical
models into this experiment. Changes to bundle-bound code, data, splits or model
configuration require re-export. A missing off-target model must be fixed before
generation; do not suppress the failure or silently reduce the claimed panel.

## Verification and next experiment

Validation completed locally on 11 December 2026:

| Check | Result |
|---|---|
| Main repository offline suite | 709 passed, 3 skipped, 2 deselected |
| HPC package offline suite | 722 passed, 2 deselected |
| Modified HPC shell scripts | Both pass `bash -n`; no Slurm jobs submitted |
| Zoo real-data scoring smoke | Passed; 12 held-out structures, finite outputs, matching 2,048-dimensional AD |
| Selected real-data smoke | Passed; nested selection on 127 development rows and scoring on 12 held-out structures |
| Fresh-run plan and source parity | Prepared plan uses `selected_bundle.pkl`; mirrored source/config/test files match |

Machine-readable smoke reports are in
`runs/reliability_zoo_20261211/report.json` and
`runs/reliability_selected_20261211/report.json` in the main checkout.
The default suites exclude network and slow tests. These checks do not substitute
for Linux/Slurm execution, full-panel training or a new performance benchmark.

Regression tests cover outer-fold label isolation, independent calibration labels,
critic-specific uncertainty/AD, missing panel models, stale provenance, scaffold
ADMET splits and endpoint serialization, training-only descriptor preprocessing,
run preparation, explicit CPU budgets and Windows path handling.

Real-data CPU smoke tests use the frozen v3 TNK1 rows and a capped TNK2 sample,
then reload the saved bundle and check finite scoring on 12 held-out structures.
The selected smoke additionally exercises nested selection on the real frozen
development folds. The smoke's small forests/library are deliberately different
from the production experiment. Reports are marked **interface validation, not
performance evidence**.

To reproduce either smoke in a new directory:

```bash
python scripts/validate_reliable_critic.py --version v3 --backend zoo --out runs/smoke_zoo_new
python scripts/validate_reliable_critic.py --version v3 --backend selected --out runs/smoke_selected_new
```

Next, freeze the model-selection policy before inspecting the final test set.
Compare the corrected classical procedure and retrained neural comparator on
the same scaffold splits, reporting paired fold effect sizes, interval coverage
and width, and assay strata. Evaluate the final exported bundle once on held-out
measured compounds. Only then compare generation with identical prior, seeds,
budgets and acceptance thresholds, including random/prior sampling controls.
Report zero qualified candidates as a valid negative result. Broader validation
across low-data targets and prospective measurements remain the route to a
stronger research contribution.
