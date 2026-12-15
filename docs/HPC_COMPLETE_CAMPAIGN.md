# Running the HPC campaign

## First run on Slurm

Build the data archive in the canonical checkout. Choose a fresh output name each time.

```bash
python scripts/package_hpc.py --with-data --version v3 --out dist/tnk1_hpc_v3.tar.gz
```

Transfer the archive to a **new directory** on storage shared by the login and compute
nodes. Use the following commands in that directory. The first campaign trains
and evaluates the predictive models on development data, including baselines, the
ensemble, calibration, stacking, [early retrieval](TNK1_SCREENING_STUDY.md), transfer learning and ablations. It leaves the
final holdout, RL, route screening and docking out of this run.

```bash
tar -xzf tnk1_hpc_v3.tar.gz
cd tnk1_pipeline
bash hpc/setup_env.sh &&
bash hpc/preflight.sh --models-only &&
bash hpc/run_pipeline.sh full --models-only
```

The submission targets this project's Slurm cluster with a shard GRES, one job,
36 GPU shards, 16 CPUs, 36 GB host RAM and seven days of wall time by default.
Use `TNK1_SBATCH_ARGS` for site account, partition, memory and time limits. Set
`TNK1_SHARDS` between 1 and 36. Export overrides before both preflight and submission.
On a login node without GPU tools, set `TNK1_TORCH_INDEX` to a CUDA wheel index
compatible with the compute driver if the default wheel is unsuitable. Setup needs
package network access or an existing compatible environment in `TNK1_ENV_DIR`.

Preflight checks imports, data integrity, split coverage and the kinase table.
It runs the offline test suite and asks Slurm to validate the request with
`sbatch --test-only`. The actual CUDA allocation is checked inside the job.
To inspect a submission without setup, tests or queue access, append `--dry-run`
to the launcher. To watch jobs use `squeue -u "$USER"`. The launcher prints the log path.

## Complete screening campaign

The default campaign also evaluates the holdout, trains ADMET and the prior,
and runs all eight RL algorithms. It needs a Linux Vina executable on PATH or
at `TNK1_VINA`, a prepared receptor at the path in `configs/final_screen.yaml`,
and AiZynthFinder installed in the job environment. Replace all four placeholders
in `configs/aizynth.yml` with absolute paths to readable model, template and stock
files on shared storage. Public registry checks need outbound access to PubChem
and UniChem from the compute node. Incomplete audits fail and do not qualify
candidates for the shortlist.

The base setup script installs the chemistry requirements. AiZynthFinder is a
separate dependency. Install it into the same Python environment and check that
the combined requirements resolve before starting a full campaign.

```bash
bash hpc/setup_env.sh
source hpc/_config.sh
activate_env
python -m pip install -r requirements-chem.txt 'aizynthfinder>=4.0'
python -m pip check
```

Check receptor preparation before interpreting a screen. The supplied receptor
contains zero partial charges and hydrogen records marked `UNK`. Preflight and
docking surface these warnings. Record a reviewed receptor path in
`configs/final_screen.yaml` and check the inherited grid against that coordinate
frame. Verify control identities independently.

Once those assets are available, submit a full campaign with the following commands.

```bash
bash hpc/preflight.sh && bash hpc/run_pipeline.sh full
```

Use `--skip-retro` on both commands for a diagnostic campaign that retains generation
and external novelty checks but omits routes and final docking. Each mode uses
a separate results directory. Switching modes retrains models. To resume after
a time limit, repeat the same command with unchanged code, data and settings.
Completed pipeline stages can be reused. Interrupted stages restart. A starting
stage argument such as `full ens` selects the separate legacy job chain.

Outputs are isolated under runs/campaign_<source-config-data-hash>/. Each RL algorithm
has its own configuration, logs, reward centres, checkpoint, candidate pool and novelty
audit. campaign_status.json records subprocess outcomes. Identical campaigns resume;
source/config/data/split changes create a new namespace. Do not change a running campaign.

TNK1 production scoring uses a prespecified classical library and a classical off-target
companion, exported with its own calibration and applicability artifacts. The neural
ensemble is a separate comparator. Fine-tuning strategies are evaluated but are not
exported as selectable production predictors. See the
[reliability revision](PIPELINE_RELIABILITY_UPGRADE_2026_12_11.md).

The final holdout remains outside model selection. Classical export reserves independent
calibration scaffolds; coverage under scaffold shift and adaptive generation remains
empirical. The chosen models still require prospective validation.

Full campaigns require the activity and selectivity floors before the Pareto cap and
route search. The GP agreement check shares training data and may share a model family.
After route screening the shortlist alternates scaffolds, prioritizing in-domain predictions
and ranking by the lower end of the activity interval within each round. Local matches and close analogues are
excluded before querying PubChem and UniChem for up to 40 candidates per algorithm.
novel_route_screened_candidates.csv includes only fully checked registry-absent compounds
that passed route screening. Registry absence does not establish patentability.
Zero candidates is a legitimate outcome; thresholds are not relaxed to fill a quota.
The final screen now docks candidates and reference compounds with three matching seeds
against the same prepared TNK1 receptor and the existing ATP-pocket grid. It rejects
close analogs (Morgan similarity >=0.65), low predicted potency/selectivity, missing
route evidence, severe pose clashes, unstable docking and size-driven scores. A candidate
must improve on the best reference's median Vina score by at least 0.5 kcal/mol. These
are configurable screening hypotheses in configs/final_screen.yaml, not experimentally
validated cutoffs. The three seeds measure search variability, not prediction accuracy.

Read `screen_inputs.json` and `final_screen/summary.json` together. Only use the
shortlist when the manifest is ready, the summary says `complete`, and the
campaign exited successfully. The manifest pins the input tables, protocol,
receptor and Vina executable. Older campaigns need a fresh screen to generate
this evidence. The `pose_id` and `route_file` fields point to the corresponding
artifacts. Identical full InChIKeys share a docking run across algorithms.
`stage5_selectivity_reference.csv` contains the ensemble check. The exported critic
has its own `stage5_selectivity_reference_selected.csv`. Review any unexpected signs.

The final shortlist is final_screen/ranked_candidates.csv. candidate_audit.csv preserves
rejection reasons; reference_docking.csv and candidate_docking.csv preserve seed results.
Pose files and route JSONs accompany each docked candidate. Routes list predicted
transformations and stock-matched precursors, not confirmed yields or live supplier stock.
Validate control identities, receptor preparation and pocket placement before interpretation.
Controls use the shared `data/raw/reference_panel.csv` and pinned InChIKeys.
The old TP-0903 structure was incorrect. Rerun comparisons with the corrected panel.
The controls serve as computational comparators only.
The pipeline does not claim superior biochemical inhibition or guaranteed lab synthesis.

Implementation references: [AiZynthFinder route export API](https://molecularai.github.io/aizynthfinder/aizynthfinder.analysis.html)
and [AutoDock Vina preparation and docking documentation](https://autodock-vina.readthedocs.io/en/stable/docking_basic.html).
This revision has only had static review. HPC execution remains unverified.

## Prospective evaluation

The wet-lab cycle is separate from the computational shortlist. For a cycle
prepared with `scripts/run_stage8_cycle.py prepare`, fill in one `docking_ok`
decision per SMILES in a copy of `docking_request.csv`. Use `select --docking`
with that file and the same version, configuration and cycle number. Diagnostic
pools cannot issue contracts. Each new contract reserves random controls from
the eligible pool before ranked selection. Older cycles drew controls last, so
their comparisons can be biased.

Keep `contract_to_team_b.csv` and `contract_manifest.json` unchanged. Return
`compound_id`, `pact`, `censored` and `purity_pct` in `cycle_NN/results.csv`.
Use IC50 only. A censored row denotes an upper bound on pActivity. If the bound
is missing, the configured `data.censor_tau` is used. Supply the measured bound
when available. Run the report with the configuration that owns these cycles.

```bash
python scripts/run_stage9_report.py --config configs/hpc.yaml
```

The report excludes purity below 95% by default. It counts exact hits strictly
above pActivity 6 or 7. Censored observations that cannot resolve a threshold
are excluded from its denominator. The JSON includes unresolved counts and
descriptive results per cycle. The Holm correction covers the pooled comparisons
at both thresholds. Use `--allow-unverified` only for historical reports lacking a
contract. A contract manifest is required for ingestion. The `ingest` command
writes a new dataset and splits with the original test keys held fixed.
Retraining is a separate step.

## Reporting from recorded observations

The local similarity scanner writes `local_similarity_788k.csv` beside the
selected contract. External registry verification writes separate results
and summary files. Neither command rewrites a contract.

For a wet-lab cycle with saved results, the following optional command uses
Matplotlib and RDKit and writes to a new directory.

```bash
python scripts/generate_paper_figures.py --runs runs --cycle 1 --out reports/cycle_01_review
```

Review old figures 3–7 before citing them. Older plotting code could use
simulated data or literal values. Figure 4 now shows observed distributions of
the exported predictions and retains the old filename for manuscript links.
Figure 5 computes the correlation for successful matched docking results.
Figure 6 displays up to eight compounds ranked by predicted activity.
Figure 7 reports matches and unchecked records separately. Update the manuscript
captions if replacing earlier figures. Missing data panels are marked explicitly.


