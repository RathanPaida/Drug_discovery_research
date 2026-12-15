# Does lower prediction error retrieve more TNK1 actives on unfamiliar scaffolds?

## Decision as of 15 December 2026

Start with the development benchmark. The saved results justify testing a hypothesis about screening performance. There are no returned assay files under `runs/cycle_*/results.csv` in this checkout. There is no basis here to call any generated structure a confirmed TNK1 inhibitor. This review covered source code and historical records only. All revised paths still need testing.

The [historical audit](RESULTS_PIPELINE_NOVELTY_PLAN_2026_12_10.md) reports these observations from different experiments. Keep the experiments separate.

| Evidence | What it supports |
|---|---|
| 380 TNK1 observations, 172 exact and 208 censored. Exact rows comprised 105 IC50 and 67 Kd measurements. | Small, mixed-endpoint data. Report pooled results as pActivity and break out inhibition and binding. |
| 127 v3 development observations. Mean fold RMSE was 0.675 for the archived RF and 0.954 for the neural ensemble. Mean Spearman was 0.686 and 0.501. | A reason to benchmark a fingerprint RF. Five paired folds and a reported two-sided Wilcoxon p of 0.0625 give limited evidence. The archived RF recipe need not match the new RF. |
| The historical Cycle 01 pool had 0 of 12,000 at the +1.5 predicted margin. The maximum was +0.250. All 40 shortlisted structures had negative predicted margins. | The old objective failed this selectivity criterion. This says nothing definitive about measured TNK1 inhibition. |
| The 40 proposals contained 22 Murcko scaffolds, with no exact or connectivity matches in the recorded local scan. Peak local similarity was about 0.542. | Evidence of diversity and distance from that reference store. The [stored registry summary](../runs/cycle_01/novelty_verification_summary.json) is a dated record, not a fresh search. |

## Correct the historical interpretation before writing

The previous structure labeled TP-0903 was inconsistent with [NCI's TP-0903 record](https://discover.nci.nih.gov/drugs/cellminercdb/TP-0903_cellminercdb.html) and [PubChem dubermatinib](https://pubchem.ncbi.nlm.nih.gov/compound/56839178). Discard the old TP-0903 comparison and any ranking or superiority claim that depends on it. Repeat all reference and candidate comparisons together after receptor review.

[The shared panel](../data/raw/reference_panel.csv) contains parent structures. The code checks their full InChIKeys against [dasatinib in ChEBI](https://www.ebi.ac.uk/chebi/CHEBI%3A49375), [bosutinib in PubChem](https://pubchem.ncbi.nlm.nih.gov/compound/5328940) and the dubermatinib record above. These compounds are computational comparators. The TP-5801 studied in [the TNK1 paper in Nature Communications](https://www.nature.com/articles/s41467-021-25622-3) is distinct from TP-0903. A [separate AACR abstract on TP-5809](https://aacrjournals.org/cancerres/article/81/13_Supplement/1478/667385/Abstract-1478-TP-5809-a-novel-TNK1-inhibitor) also reports TNK1 inhibition.

The [existing manuscript](../paper/tnk1_ai_discovery_ieee.tex) needs revision before submission. Remove claims of first-in-class discovery, worldwide novelty, freedom from patents, confirmed affinity and readiness for synthesis. Identify the registry snapshots, search dates, missing queries, fingerprints and similarity threshold. A docking score, model interval or predicted route does not establish biological activity. The original manuscript and result archives have been left intact.

## Study design

**Primary comparison.** On the existing development scaffold folds, compare the fingerprint RF (`rf_fp`) with the deep ensemble at a budget of three compounds per eligible fold. The outcome is exact TNK1 IC50 below 1 µM, meaning pIC50 strictly above 6.0. The primary subset has maximum Morgan fingerprint Tanimoto below 0.65 to other development folds' exact TNK1 structures. The fingerprint uses radius 2 and 2048 bits. This shared chemical reference subset measures proximity to labeled TNK1 chemistry only.

**Secondary comparisons.** Include Tanimoto kNN and fully nested classical model selection. Repeat on all held-out scaffolds, and report Kd separately as binding. The nested predictor is refit within each outer split. The production export separately reserves calibration scaffolds. Do not describe benchmark performance as prospective validation of that exported bundle.

**Accounting.** Rank within each fold and endpoint. Average cutoff ties fractionally. Exclude folds containing at most three eligible observations from the ranking denominator and show their counts. Random expected hits in a ranked fold equal three times its observed active fraction. Enrichment divides summed hits by summed random expectation. Null means insufficient support. Report individual fold counts, scaffold counts, precision, absolute hit differences and enrichment. Censored labels are excluded here, so generalization to all screened chemistry remains uncertain.

**Selectivity evidence.** Inspect `offtarget_coverage` separately. It requires matching connectivity, stored SMILES and exact assay type. Missing, censored or differently labeled panel observations cannot establish a passing margin. Matching stored SMILES is conservative and may miss equivalent encodings. The endpoint label alone cannot establish comparable assay conditions. If complete panels are sparse, describe the gap and avoid claims of measured selectivity across the panel.

**Limits and replication.** The hypothesis was motivated by the old results. Treat this as exploratory and freeze the comparisons before a fresh run. Show all folds, including folds with no positives. If the apparent effect depends on one scaffold, if too few folds qualify, or if no positives qualify, report that limitation. Use a new external or time-separated measurement set for confirmation. Keep previously inspected holdouts labeled as such. For stronger evidence, repeat on other data-poor kinases chosen in advance and assess sensitivity to leaving out each scaffold. These extensions have not been run.

## Alternative paper if the screen returns zero candidates

Ask whether increases in the training reward track the fraction of structures that pass fixed activity, selectivity, applicability and novelty criteria. [Prior work on molecular generation failure modes](https://link.springer.com/article/10.1186/s13321-022-00601-y) and [kinase activity and selectivity prediction](https://www.nature.com/articles/s41467-025-65869-8) means a generic generator or a library of predictors alone is a weak novelty claim. The potential contribution is a reproducible TNK1 study connecting measured early retrieval, panel coverage and attrition during generation.

Compare policies with a frozen critic, the same sampling budget and common evaluation settings. Include an unoptimized prior, repeat across independent seeds and report uncertainty across runs. The current campaign compares eight objectives and records prior diagnostics. A matched full screening run for the prior and independent seed replication are still additional experiments. Report total generated, valid, unique, unmeasured, property-qualified, jointly activity/selectivity-qualified and route-screened counts. The registry and docking audits cover a capped subset. A failed job or incomplete registry request cannot count as a biological negative.

## Changes across the pipeline

| Stages | What to check |
|---|---|
| Input preparation and splits | New builds reject missing configured kinome sources and invalid censor flags. Missing assay types cannot silently become IC50. Existing v3 data remain frozen. |
| Baselines, transfer, fine-tuning and ensemble | Paired comparisons retain undefined constant-difference tests in the Holm family conservatively. The benchmark checks prediction hashes and matches row, fold, structure key, assay and label. |
| Stacking and calibration | Outer-fold predictions now carry assay and original fold identifiers. The GP agreement check uses only the exported critic's training keys for a classical bundle. It shares data and potentially a model family with that critic. |
| ADMET, selectivity and RL | Inspect both reference tables and the ADMET held-out metrics. The exported critic and ensemble each have their own comparator results. Relative reward can improve while the absolute margin remains unmet. |
| Candidate selection | Full campaigns apply the existing activity and selectivity floors before the Pareto cap and route search. The computational shortlist takes one pick per scaffold per round, preferring joint applicability, then the activity lower bound, margin and reward. Intervals remain empirical under adaptive selection. Standalone prospective cycles retain exploration and controls. |
| Novelty and docking | Full campaigns filter known local structures and close analogues before sending up to 40 identifiers per policy for registry checks. The final screen verifies identities, route evidence, matched seeds and reference hashes. Review receptor preparation, charge warnings and grid placement before interpreting docking. |
| Assay returns | New contracts specify pActivity. Stage 9 requires the frozen contract and manifest by default. Report IC50 hit rates on resolved, purity-qualified returns and examine missing returns by arm. |

## Run in order

Use the existing verified v3 files for a comparable benchmark. From the repository root in a configured environment, choose a new archive name if the following one exists.

```bash
python -m pytest -q
python scripts/package_hpc.py --with-data --version v3 --out dist/tnk1_study_v3.tar.gz
```

Transfer the archive to a fresh shared HPC directory. Follow the [Slurm setup and resource guide](HPC_COMPLETE_CAMPAIGN.md) for cluster overrides.

```bash
tar -xzf tnk1_study_v3.tar.gz
cd tnk1_pipeline
bash hpc/setup_env.sh && bash hpc/preflight.sh --models-only && bash hpc/run_pipeline.sh full --models-only
```

Check job completion and `campaign_status.json`. Under the matching `runs/campaign_*/` directory inspect `screening_benchmark.json`, `screening_benchmark_rows.csv`, `critic_comparison.csv` and `stage4b_stack.json`. The development run leaves the final holdout, generation and docking aside. Old predictions lack some required pairing and provenance fields and must be regenerated.

Only proceed to full screening after checking model support, configuring the four external assets in `configs/aizynth.yml`, installing compatible AiZynthFinder and Linux Vina dependencies, checking the receptor and confirming access to public registries. The full mode uses a separate output directory and can repeat model training. It queries external registries with candidate identifiers.

```bash
bash hpc/preflight.sh && bash hpc/run_pipeline.sh full
```

Inspect both `stage5_selectivity_reference*.csv` files, `rl_comparison.csv`, each algorithm's `cycle_03/funnel.json`, and `final_screen/summary.json`. Only interpret the ranking alongside a successful campaign and completed screen. Retain zero-candidate outcomes. For prospective follow-up use a separate cycle with controls, the verified compound identities, measured TNK1 concentration-response evidence and matched counter-screen results before making inhibition or selectivity claims.
