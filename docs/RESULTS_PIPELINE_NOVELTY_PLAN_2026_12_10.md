# TNK1 results, pipeline, novelty, and next-step plan

Audit date: 10 December 2026. Scope: the local `ml_research` repository, saved root and HPC-copy results, implementation, default offline test suite, a fresh local chemical novelty scan, and a targeted literature search. No training, cluster retrieval, fresh registry queries, or experimental measurements were performed. Production code and historical outputs were preserved.

## Recommendation

Treat this as a low-data molecular-design reliability study, with TNK1 as the primary case study. The evidence supports a useful computational negative result and a testable improvement strategy. It does not establish discovery of selective TNK1 inhibitors or a new general-purpose learning algorithm. Fix the predictor-to-reward interface and evaluation design before spending more GPU time on generator variants.

The most useful next experiment is a controlled comparison of a neural versus a classical critic, with identical generators, budgets, data, and absolute selection criteria. Use held-out measured compounds to test enrichment first, followed by prospective measurements if laboratory collaboration is available.

## 1. Results review

Recomputed outputs and input SHA-256 hashes are in [audit_metrics.json](../paper/results_analysis_2026_12_10/audit_metrics.json). The [audit script](../paper/results_analysis_2026_12_10/audit_results.py) reads source artifacts without changing them. The five Cycle-01 inputs hashed by the 7 December audit still match that audit.

![Three locally verified results](../paper/results_analysis_2026_12_10/audit_overview.png)

| Check | Verified result | Interpretation |
|---|---|---|
| TNK1 labels | 380 rows; 172 exact, 208 censored; exact labels mix 105 IC50 and 67 KD | Use pActivity for pooled results; assay-specific reporting is necessary. |
| v3 critic, 127 OOF observations | Mean fold RMSE: RF 0.675, XGB 0.696, kNN 0.793, neural ensemble 0.954 | RF has 29.2% lower mean fold RMSE and wins 5/5 paired folds. These are fold means, not pooled RMSE. |
| v3 ranking | Mean fold Spearman: RF 0.686 versus ensemble 0.501 | A classical critic is the first replacement to evaluate. |
| Fold-level statistical test | RF versus ensemble two-sided Wilcoxon p=0.0625 | Report effect size and consistency. Five pairs cannot yield an exact two-sided p below 0.0625. Repeated folds are not independent new datasets. |
| Cycle-01 scored pool | 0/12,000 reach predicted selectivity margin +1.5; median -1.231; maximum +0.250 | Relative reward improvement did not achieve the intended absolute selectivity target. |
| Docked shortlist | All 40 have negative predicted margins; none reach +1.5 | They are computational proposals, not established selective leads. |
| Docking | Mean -7.302 +/- 1.460 kcal/mol; controls average -8.677; 1/40 scores below the best control (-9.40) | The candidates score less favorably on average in this docking setup. This is not measured binding. |
| Potency prediction versus docking | Spearman +0.152, exploratory p=0.349 | No detectable agreement; lower docking scores would imply a negative correlation for agreement. Docking is not ground truth. |
| Chemical novelty, recomputed locally | 0 exact and 0 connectivity matches among 787,283 reference fingerprints; mean maximum Tanimoto 0.40524, peak 0.54167; 22 Murcko scaffolds | Meaningful local structural novelty; no activity or worldwide novelty conclusion follows. |
| Offline tests | 688 passed, 2 failed, 3 skipped, 2 deselected | Default suite is mostly healthy but is not currently all green on Windows. |

Source for paired critic results: `runs/archive/hpc_export/runs/critic_comparison.csv`. The root and HPC-copy folders contain different generations of outputs; they must not be merged by basename.

### What remains unverified here

The v4 model zoo, stacker, fine-tuning ladder, ablations, and 3,000 Cycle-03 candidates are described in `docs/reports/RUN_REPORT_CYCLE03_HPC.md` and the previous audit's T2 sections. Their raw outputs are absent locally. The corrected RL runs and representation sweep reported as submitted on 1 December are also absent. Their present cluster state was not checked in this audit: submitted does not mean completed. The reported RF selection and Cycle-03 selectivity failure are plausible priorities, but are not fresh local recomputations.

The saved external novelty file records zero PubChem/UniChem matches on 10 November. This audit reconfirmed only local novelty. Preserve the query date and query-status evidence; a failed registry request must remain inconclusive. No patentability or freedom-to-operate assessment was made.

### Corrections needed in the existing narrative

- The 7 December briefing says all 12,000 pool margins are negative. The actual count is **11,989**; 11 are nonnegative, and none reaches +0.5 or +1.5.
- The 12,000 pool and 40 docked compounds are disjoint by canonical SMILES. Their local total is 12,040. Adding the reported Cycle-03 3,000 yields 15,040 rows across sources, not a verified globally deduplicated total. The briefing's combined denominator is inconsistent.
- The two freezes reuse TNK1 evidence. They are not independent validation cohorts.
- Root UQ output has ensemble RMSE 0.623, coverage 0.933, error-uncertainty rho +0.223. The HPC copy has RMSE 0.672, raw/calibrated coverage 0.822/0.889, error-uncertainty rho -0.0207. A reported v4 rho of -0.003 belongs to another result set. Qualify every UQ number by artifact and run; do not generalize one table to all runs.
- The 7 December docking significance calculation tests 40 candidate scores against a **fixed mean of three controls**. It is not a replicated experiment demonstrating weaker biological binding or a calibrated comparison between populations of drugs.
- The reward-docking correlation (-0.507) is fragile: descriptive partial rank correlation is +0.241 after adjusting for SA, and +0.359 after SA, molecular weight, and cLogP. But molecular weight itself correlates only -0.053 with docking here. Thus SA-associated sensitivity is supported; a proven molecular-size causal explanation is not.
- Hinge contact and docking affinity come from the same predicted poses. Their association is not independent biological validation of the reward's SMARTS-based hinge motif.
- An ensemble-GP gap is model disagreement. Its association with reward is consistent with optimization exploiting predictor weaknesses, but the GP is not truth and broken RL implementations are not clean scientific controls. Use matched prior/random controls and measured labels to test that hypothesis.

## 2. Pipeline analysis

The implemented flow is: harmonize/censor kinase measurements -> scaffold splits -> classical benchmarks and kinome transfer -> ensemble/OOF calibration -> off-target and ADMET predictions -> SMILES prior/RL -> applicability, disagreement, diversity and synthesis screening -> docking -> proposed assay batch -> measured-return ingestion. Much of this infrastructure is already present. The immediate gaps are in consistent statistical and deployment contracts.

| Priority | Finding and evidence | Required action and acceptance check |
|---|---|---|
| P0 | **Zoo critic / applicability mismatch.** `ZooCritic.latent()` returns Morgan count features; the local stored neural AD has shape (127,500), versus zoo features (n,2048). `rl_min/run_rl.py:116-123` and Stage 8 reuse neural calibration/AD for zoo backends. A warning does not repair this dimensional mismatch. | Fit and bind AD and calibration to each exact critic/representation. A real CPU scoring smoke test must produce finite results and reject a deliberately mismatched bundle before generation. |
| P0 | **Selected-backend uncertainty contract mismatch.** Export calibrates constant residual SD. `SelectedPredictor.predict_members()` adds cross-model spread at inference, so deployed total SD differs from the calibrated SD. It retains neural off-targets and fabricates target member offsets. | Calibrate the exact deployed mean/scale function. Export a versioned bundle of model, features, AD, calibration and dataset/split hashes. Model disagreement is a heuristic until evaluated. |
| P0 | **Selectivity covariance is unsupported after replacement.** The selected target's fabricated member offsets are paired with neural off-target members; zoo uses two synthetic +/-SD members across targets. Memberwise subtraction then implies covariance that these constructions have not learned. | Validate target/off-target pairs on matched assays. Use validated joint resampling or separately calibrated bounds, with joint-error accounting if claiming a panel-wide bound. Do not call arbitrary member alignment covariance-preserving. |
| P0 | **Stack selection is reused for evaluation/calibration.** Stage 4b chooses `dsl` on all OOF labels, then deep-copies that already chosen model into the loop producing `stage4b_stack_oof.csv`. Candidate selection is not rerun within each held-out partition. Base OOF training can also cross the meta partition. | Nest the entire base fitting, model/combiner selection, and meta fitting inside the outer evaluation split. Reserve independent calibration data or implement a suitable CV-based interval procedure. Selected CV risk is not a guarantee of superiority on new data. |
| P0 | **Reward's selectivity center is relative.** `Scorer.calibrate()` resets `sel_c` to a prior quantile, and saved HPC metadata gives -0.455. This makes the term learnable but does not encode +1.5-log selectivity. | Separate optimization desirability from an immutable acceptance target. Report both distributions. If no candidate meets the target, return zero qualified candidates instead of relaxing the threshold to fill a batch. Reconcile final-screen threshold 0.0 with exploit threshold 1.5. |
| P1 | **Local ADMET split is random.** `tnk1/admet/admet.py:load_tdc` shuffles/slices local parquet; the online fallback uses scaffold splits. Reproduced hERG local split: 8,693/1,086/1,088 rows; 465 of 885 test scaffolds occur in training. | Use grouped splits consistently and evaluate endpoint calibration, discrimination, and assay units. Save split IDs. Do not present random-split performance as new-scaffold generalization. |
| P1 | **Shared neural preprocessing needs fold isolation.** `Ctx.desc_scaler()` fits from `self.df` and caches one scaler, rather than receiving the fold's training rows. SSL can also see held-out structures. | Fit supervised preprocessing only on training folds. Declare unlabeled pretraining exposure explicitly and compare strict inductive versus transductive settings where relevant. Audit donor task selection and hyperparameters for the same boundary. |
| P1 | **Conformal scope is overstated.** OOF residuals from several models are calibrated and applied to a production model; row randomization and adaptive generated candidates do not establish ordinary split-conformal exchangeability. | Describe current coverage empirically. Evaluate scaffold/assay/domain strata and interval width; use a justified calibration design and state assumptions for any coverage guarantee. |
| P1 | **Portability tests fail.** `test_error_lists_every_path_tried` assumes slash formatting; `test_tilde_is_expanded` sets HOME while Windows expands using its profile conventions. | Correct platform-aware tests/path behavior and run Windows plus Linux CI. These failures do not overturn the numerical results. |

Source locations are current working-tree references; they do not prove every historical run used the same implementation. Fixes should receive targeted regression and integration tests. Do not equate the large passing unit-test count with scientific validity.

## 3. Novelty assessment

This is a targeted research search as of 10 December 2026, not an exhaustive systematic review. Exact TNK1/generative searches did not establish a directly matching published pipeline, but absence from this search cannot substantiate a “first” claim. TNK1 and TNIK are different targets; TNIK/rentosertib papers must not be presented as TNK1 prior art.

| Proposed contribution | Prior work checked | Assessment |
|---|---|---|
| TNK1 inhibitor discovery as a new target opportunity | The 2021 [TNK1/TP-5801 study](https://www.nature.com/articles/s41467-021-25622-3) already reports a potent inhibitor with biochemical, cellular and in-vivo evidence. | Target choice alone is not novel. Include TP-5801 as a verified target-specific reference where feasible; validate structure identity and assay context. |
| RL generation, augmented likelihood, memory and multi-objective scoring | [REINVENT 4 (2024)](https://link.springer.com/article/10.1186/s13321-024-00812-5) and [Augmented Memory (2024)](https://pubs.acs.org/doi/abs/10.1021/jacsau.4c00066). | Established methods; implementation/integration rather than a new algorithm. |
| Classical models outperforming deep models at small N, with UQ evaluation | [DIONYSUS (2023)](https://pubs.rsc.org/en/content/articlehtml/2023/dd/d2dd00146b). | TNK1-specific confirmation is useful, but the general finding is established. |
| Optimizers exploiting predictive models | [Renz et al., On failure modes](https://doi.org/10.1016/j.ddtec.2020.09.003). | Established problem; quantify and explain it under controlled conditions. |
| Applicability constraints mitigating multi-objective reward hacking | [DyRAMO (2025)](https://www.nature.com/articles/s41467-025-57582-3). | Very close conceptual prior art. A new guard must beat a credible per-property AD baseline rather than claim the basic idea. |
| Conformal reliability for designed molecules | [Feedback covariate shift (2022)](https://pmc.ncbi.nlm.nih.gov/articles/PMC9618043/) and [ConfHit (2026; arXiv page reports ICLR acceptance)](https://arxiv.org/abs/2603.07371). | Conformal plus generation is not new. Any claimed extension needs a distinct method or a clear, assumption-aware empirical contribution. |
| The 40 structures | Fresh local identity and fingerprint scan; historical registry records. | Local structural novelty is supported. Biological activity, synthesizability, global uniqueness and patent conclusions remain separate questions. |

**Defensible current contribution:** a transparent TNK1 case study showing that improved internal generative reward can coexist with weak critic reliability and failure of absolute selectivity objectives, together with an auditable comparison against simpler predictors.

**Stronger future contribution:** demonstrate, across TNK1 and additional low-data kinase tasks, whether selecting and calibrating the deployed critic plus per-property applicability constraints improves measured top-k enrichment and reduces optimization-associated error. If proposing a new disagreement/selection safeguard, compare it directly with simple AD thresholds and existing reliability-aware approaches. A collection of known components alone is insufficient methodological novelty.

## 4. Prioritized plan

Times below are proposed effort windows, not promises about queue times or laboratory availability.

### Phase A — establish one trustworthy experiment record (1–2 working days)

1. Retrieve the raw v4 tables, OOF predictions, configs, checkpoint identifiers, SLURM exit logs and corrected RL outputs. Preserve quarantines and distinguish completed, failed, skipped and missing runs. Do not rerun everything before determining what already exists.
2. Build one run manifest containing code commit/content hashes, dataset and split hashes, label semantics, critic/AD/calibrator identifiers, prior version, reward constants, seed, realized sampling budget and software versions. Deduplicate results by run identity, not filename.
3. Correct README and manuscript claims using the distinctions above. Produce every result table from raw artifacts; label any still-unretrieved T2 result explicitly.

**Exit condition:** each quoted numerical claim has a raw source and run identity, or is visibly marked unverified. No cross-freeze mixture is presented as one experiment.

### Phase B — repair evaluation and the critic interface (3–5 working days)

1. Fix the P0 entries first. Start with a reproducible RF candidate because local evidence favors it; benchmark exact deployed hyperparameters and representation. The reported `rf_fp` winner is not automatically reproduced by default `zoo_model: rf`.
2. Bundle target and off-target predictors with their own applicable preprocessing and uncertainty definitions. Check finite scores, dimensional consistency, row alignment and metadata mismatches on real molecules before submitting training jobs.
3. Standardize assay labels, holdout structure groups, preprocessing, and ADMET splits. Report IC50 and KD strata; obtain matched target/off-target evidence before interpreting predicted selectivity ratios quantitatively.
4. Freeze a primary predictive endpoint (RMSE), secondary ranking/enrichment metrics, and a calibration protocol. Treat the repeatedly inspected 45-row test set as historical evidence, not a fresh confirmatory test.

**Exit condition:** integration tests pass, deployment reproduces offline predictions, calibration uses the deployed scale, and no mismatch is merely converted to a warning. All absolute candidate thresholds are explicit and immutable during evaluation.

### Phase C — run the smallest experiment that answers the question (about one week after B)

Use one data freeze and the same held-out evaluation procedure. First run a **separate retrospective library-screening/active-learning benchmark** with measured labels hidden from the selector, including removal of those compounds from all relevant supervised kinase training data. Compare neural and RF rankings, their safeguards, and random selection. Predeclare top-k enrichment/hit rate against measured labels as its primary endpoint, with scaffold-cluster-aware uncertainty. This can assess predictor error without inventing labels for generated molecules.

After that check, run the following de novo generation pilot. Its generated molecules generally lack labels: report its outcomes as computational yield until prospective assays return. Do not transfer the library benchmark's measured outcomes onto generated structures.

| Factor | Initial experiment |
|---|---|
| Critics | Neural ensemble and a properly validated RF |
| Search strategies | Sample prior and rank; DAP; Augmented Memory |
| Replicates | Five paired seeds per condition: 2 x 3 x 5 = 30 runs |
| Budget | Pilot cap of 10,000 unique uncached oracle evaluations per run, adjusted only before the full experiment if profiling requires it; report total calls, unique structures, cache hits and wall time |
| Shared controls | Same prior, data/splits, reward constants, acceptance criteria, diversity limit and compute accounting |
| Primary pilot outcome | Number of unique scaffold-diverse candidates meeting prespecified computational acceptance criteria at the fixed budget; this is not a measured hit rate |
| Secondary outcomes | Optimizer score versus measured error, selectivity qualification on measured paired panels where available, unique scaffolds, AD failures, cross-model disagreement, validity, interval coverage/width |

Then use the best validated configuration for two incremental safeguard arms: per-property AD constraints; per-property AD plus disagreement penalty. Reuse the base arm and add five seeds per new arm (10 additional runs). Keep an independent audit model out of reward tuning. A model used as a reward penalty is no longer an independent validation model.

Measure disagreement before gates as well as after them, and compare against matched prior molecules. Compare gate thresholds at prespecified values using selection yield versus measured enrichment; do not increase tolerance merely to obtain 1,500 survivors. Avoid interpreting a one-log prediction discrepancy as small: it corresponds to tenfold activity on the logarithmic scale.

**Decision:** proceed to a larger generator comparison only if the intervention improves an independent endpoint. For an efficacy claim about generated molecules, that endpoint must come from prospective measurements; additional models or docking do not substitute for them. If it only raises reward, report that negative result and redirect effort toward data quality and measurement. Recovering the corrected eight-objective results is worthwhile; launching another full eight-objective sweep is not the first priority.

### Phase D — strengthen the scientific contribution (2–4 weeks, partly parallel)

1. Add 3–5 prespecified kinase tasks with adequate held-out evidence; emulate low-data regimes using controlled subsampling. Track scaffold separation, compound overlap across targets and assay type. This tests whether findings generalize beyond TNK1.
2. Run complete identity/registry checks on the final shortlist with timestamps and tri-state statuses. Compare to verified TNK1 references, including TP-5801; add appropriate inactive/decoy controls for structural screening. Validate receptor preparation, seeds and pose plausibility. Docking remains supporting computational evidence.
3. With a laboratory collaborator, prioritize a small balanced pilot of roughly 24–40 compounds: high predicted benefit, informative disagreement/uncertainty cases, and reference controls. Obtain consistent target and counter-target measurements, compound identity/purity and assay-quality checks. Predefine success criteria; save and report negative results as well as positives.
4. If laboratory validation is unavailable, present a computational benchmark/audit paper with measured retrospective endpoints. Do not call candidate suggestions validated inhibitors or an experimentally closed active-learning loop.

**Exit condition:** a measured prospective improvement supports an application paper; a rigorous multi-target retrospective comparison supports a methods/benchmark study. If neither is achieved, retain the reproducible TNK1 negative-result case study and limit claims accordingly.

## 5. Deliverables and verification

- [Recomputed numerical metrics and hashes](../paper/results_analysis_2026_12_10/audit_metrics.json)
- [Read-only recomputation script](../paper/results_analysis_2026_12_10/audit_results.py)
- [Per-compound local novelty rescan](../paper/results_analysis_2026_12_10/local_novelty_recomputed.csv)
- [Reproduced interface and split checks](../paper/results_analysis_2026_12_10/interface_checks.json) and [their script](../paper/results_analysis_2026_12_10/audit_interfaces.py)
- [Overview figure](../paper/results_analysis_2026_12_10/audit_overview.png) and [figure script](../paper/results_analysis_2026_12_10/make_figure.py)
- Default check executed: `python -m pytest -q` from the repository root; 688 passed, 2 failed, 3 skipped, 2 deselected in 39.94 seconds. Network and slow tests were excluded by repository configuration.

Reproduce the numerical audit with `python paper/results_analysis_2026_12_10/audit_results.py`, then regenerate the figure with `python paper/results_analysis_2026_12_10/make_figure.py`. The local novelty scan requires the checked feature stores and NumPy/RDKit dependencies. No claim in this report depends on a fresh training run.
