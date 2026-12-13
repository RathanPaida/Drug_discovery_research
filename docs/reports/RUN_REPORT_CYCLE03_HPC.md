# TNK1 Pipeline — Cycle-03 Campaign on HPC

**Report date:** 2026-11-30 (status checked 19:17 IST)
**Cluster:** `172.17.120.214` (user3), single node `user`, NVIDIA H100 NVL (95 830 MiB)
**Environment:** `/home/user3/TO_RUN_ON_GPU/envs/tnk1`, Python 3.11, torch 2.14.1+cu130
**Config:** `configs/hpc.yaml` (`max_kinome_rows: null`, `n_members: 10`, `oof_members: 5`, `al.pool_size: 200000`, `al.pareto_keep: 1500`, `al.audit_tol: 1.0`)
**Datasets:** v4 `8fba70ebb270a2f1` (predictor stages) and v3 `76ab324c18254853` (prior / RL / cycle) — see defect D4
**Window covered:** 2026-11-24 15:20 → 2026-11-29 20:38 IST, job ids 2211–2293
**Resource cap:** 36 GPU shards, one job at a time — respected throughout

---

## 0. Status: the run has stopped, and it is not complete

`squeue -u user3` is **empty**. The last job (`dug_cycle_gflownet_fix_2293`) exited at
**2026-11-29 20:38 IST**, 23 h before this check. Nothing is queued, nothing is running,
no job is waiting on a dependency. Quota is 234 GB of 300 GB.

Finished and usable: the 26-model zoo, the 12-candidate stacker selection, the 10-strategy
fine-tuning ladder, the A0–A7 ablation, ADMET, selectivity, the critic comparison, and
**3 of the 8 RL objectives** with two candidate sets of 1500 molecules each.

Not finished:

| Missing | Why |
|---|---|
| Corrected `ppo`, `rloo`, `drgrpo`, `grpo`, `gflownet` runs | the 5 re-run jobs **skipped themselves** (defect D1) |
| `cycle_16` (grpo candidates) | fail-closed: collapsed agent supplied 9 683 of 200 000 pool molecules, and `--allow-small-pool` was not passed |
| Representation sweep (`runs/stage2b_rep_*.json`) | never submitted |
| `gp_minmax_rbf` (1 of 26 zoo models) | `LinAlgError` on all 50 folds (defect D5) |
| Docking / route screening / registry novelty check → `final_screen/ranked_candidates.csv` | never executed; prerequisites absent (defect D3) |
| Campaign-mode isolation (`runs/campaign_<hash>/`, `campaign_status.json`) | `run_campaign.py` was never used; stages were submitted individually |

**All of the above except docking/route screening was fixed and queued on 2026-12-01 — see
§8.** Jobs 2307–2314 are in the queue as one serialised chain.

**Everything that ran, ran cleanly.** 66.8 h of stage wall-clock across 61 jobs, one
hard failure (`cycle_grpo_fix_2286`, correctly fail-closed), no OOM, no path errors, no
sentinel contamination. The gap between "ran cleanly" and "complete" is entirely the two
provenance/prerequisite defects below, not compute.

---

## 1. Executive summary

1. **Five of the eight RL results on the board are the numbers the repo itself forbids
   quoting.** `runs/_broken_sequence_scale_kl/README.txt` and
   `runs/_degenerate_collapse/README.txt` quarantine `ppo`, `rloo`, `drgrpo` (sequence-scale
   PPO ratio / KL) and `grpo`, `gflownet` (policy collapse), and say in terms: *do not report
   these as a property of the algorithm*. The fixes are written, tested and deployed —
   `rl_min/algos/policy_grad.py`, `rl_min/algos/gflownet.py`, `tests/test_pg_token_scale.py`,
   `configs/hpc.yaml` (`gfn_prior_weight: 1.0`), byte-identical across both local trees and the
   cluster. **The re-runs never executed.** `runs/rl_{ppo,rloo,drgrpo,grpo,gflownet}/meta.json`
   are byte-identical to the quarantined copies, and `scripts/compare_sweeps.py` is reading
   exactly those files. The RL table is currently 3 valid rows and 5 stale ones.

2. **The two valid candidate sets are real, novel, diverse — and have no selectivity.**
   1500 molecules each from `augmem` (`runs/cycle_11`) and `ahc` (`runs/cycle_12`): 1107 and
   893 Murcko scaffolds, **zero shared SMILES and zero shared scaffolds** between them, and
   **0 of 3000** whose InChIKey block-1 appears among the 331 620 measured in
   `kinome_long_v3.parquet`. But the median predicted selectivity margin is **−0.04 and +0.04
   log units**, and **not one of the 3000 reaches even +0.5**, against the `al.exploit_min_sel`
   threshold of **1.5**. The shortlist is a potency shortlist wearing a selectivity label.

3. **Reward correlates with the critic's own error, and the two failed objectives are the
   control that proves it.** Among `augmem`/`ahc` survivors the deep ensemble reads **above**
   the independent Tanimoto GP in **98.7 % / 99.5 %** of cases, median **+0.79 / +0.82 log
   units**, and reward tracks the size of that excess (Pearson **+0.62 / +0.32**; the top-40 by
   reward sit at a median gap of 0.90). The objectives that *failed to learn* show no such
   asymmetry — `drgrpo` 45.9 % ensemble-high, `ppo` 32.4 %, correlation ≈ 0. The optimism is
   not a global ensemble-vs-GP calibration offset; it appears exactly where optimisation
   succeeded. The v3 gate rejected all 89 molecules at gaps of 1.18–2.37; it now passes 1500
   because selection over a 200 000-molecule pool can always find molecules just inside
   `audit_tol: 1.0` — the gap distribution is pressed against the tolerance (p99 = 0.996).

4. **The deep ensemble is still the worst predictor in the repository, now on v4 data.**
   Over 5 paired outer folds (`runs/critic_comparison.csv`, n = 127) it has the **worst RMSE in
   all five folds** and the worst Spearman in four: mean ρ 0.446 / RMSE 0.913, against RF
   0.689 / 0.671, XGB 0.678, kNN 0.589. Its σ remains uninformative — error–σ correlation
   **−0.003** (MC-dropout −0.222) versus +0.39 for `rf_fp`, +0.41 for `extratrees`, +0.28 for the
   Tanimoto GP. Every claim in `docs/reports/RUN_REPORT_V3_HPC.md` §1 survives the re-run on a new freeze.

5. **The 26-model zoo and the 12-candidate stacker both say: ship one random forest.** Best
   single model is `svr_rbf_combo` at ρ 0.690 ± 0.110 over 50 folds, with `rf_fp` 0.679 and
   `extratrees` 0.674 behind it; the discrete super learner chose **`single:rf_fp`**
   (CV risk −0.7064) over all 12 combiners, the best of which (`trimmed_mean`, −0.7057) lost.
   `stack_beats_best_single: false`. Separately, all **10** fine-tuning strategies are
   statistically indistinguishable (Holm-adjusted p = **1.0** for all 9 challengers against the
   `l2sp` incumbent, n = 5 folds, ρ 0.652–0.677).

6. **Transfer works; the full stack on top of it does not.** On the held-out 45 rows the
   ablation ladder goes A0 scratch D-MPNN RMSE **1.144** → A5 (Design B + plain fine-tune)
   **0.560**, a 51 % reduction. But A7, the FULL arm (weighting + censored loss + 3-phase
   L2-SP), is **0.587** — no better than A5, and A6 (weighting alone) 0.591 is no better
   either. The pretraining claim holds; the three refinements stacked on it do not pay.
   On those same 45 rows a Morgan-count random forest scores RMSE **0.442** / ρ **0.620**,
   beating every neural arm on both metrics.

**Overall verdict:** the engineering held and the predictor-side science is now properly
powered and consistent across two data freezes. The generative side is one `--force` short
of a complete 8-algorithm comparison, and its 3000 candidates cannot be called selective or
be ranked against a reference until the final screen runs. The headline negative result —
classical model beats the neural ensemble at this data scale, and the generator partially
optimises the critic's error — is unchanged and now better evidenced.

---

## 2. What ran

### 2.1 Stage provenance (`runs/pipeline/state.json`)

| Stage | Dataset | Finished | Wall |
|---|---|---|---|
| baselines | v4 | 11-24 15:28 | 4.9 min |
| taskselect | v4 | 11-24 15:28 | 0.03 min |
| ens | v4 | 11-24 15:56 | 27.6 min |
| oof | v4 | 11-24 16:54 | 57.9 min |
| critic | v4 | 11-24 16:54 | 0.2 min |
| calibrate | v4 | 11-24 16:54 | 0.1 min |
| admet | v4 | 11-24 17:00 | 6.0 min |
| selectivity | v4 | 11-24 23:11 | 0.1 min |
| compare | v4 | 11-24 23:11 | 0.1 min |
| ablate | v4 | 11-29 06:53 | 336.3 min |
| transfer | v4 | 11-29 07:36 | 43.0 min |
| zoo | v4 | 11-29 20:31 | 448.8 min |
| stack | v4 | 11-29 20:31 | 0.05 min |
| prior | v3 | 11-20 06:48 | 24.5 min |
| rl | v3 | 11-29 01:11 | 50.3 min *(entry = gflownet, the last writer)* |
| cycle | v3 | 11-29 13:02 | 173.6 min *(entry = ahc)* |

The `rl` and `cycle` rows are single-slot: each algorithm overwrites the previous one's
provenance. That is defect D1.

### 2.2 RL objectives (`scripts/compare_sweeps.py` §4)

| Run | Algo | score (last 10) | ×prior | validity | uniqueness | scaffolds/128 | min | Status |
|---|---|---|---|---|---|---|---|---|
| `rl_min` | dap | 0.561 | 7.33 | 0.941 | 0.975 | 115.0 | 124 | **valid**, incumbent |
| `rl_ahc` | ahc | 0.509 | 6.65 | 0.983 | 0.951 | 115.7 | 153 | **valid** |
| `rl_augmem` | augmem | 0.485 | 6.33 | 0.927 | 1.000 | 116.7 | 106 | **valid** |
| `rl_grpo` | grpo | 0.220 | 2.87 | 0.996 | 0.125 | 7.3 | 95 | collapsed — do not quote |
| `rl_ppo` | ppo | 0.118 | 1.54 | 0.964 | 1.000 | 114.4 | 177 | invalid PG scale — do not quote |
| `rl_drgrpo` | drgrpo | 0.088 | 1.14 | 0.948 | 1.000 | 118.1 | 157 | invalid PG scale — do not quote |
| `rl_rloo` | rloo | 0.069 | 0.90 | 0.841 | 1.000 | 107.0 | 167 | invalid PG scale — do not quote |
| `rl_gflownet` | gflownet | 0.000 | 0.00 | 0.001 | 1.000 | 0.1 | 39 | collapsed — do not quote |

Prior baseline 0.0766. All eight used the same reward (`weights_v2`: pot 3.0, sel 2.5,
hinge 2.0, ad 1.0, sa 1.5, safety 2.5), seed 42, 1000 steps × batch 128, and the same
runtime calibration (`pot_c` 6.171, `sel_c` −0.460 from 9 638 prior samples).

### 2.3 Candidate funnel

| Dir | Algo | Candidates | Scaffolds | Lineage |
|---|---|---|---|---|
| `runs/cycle_11` | augmem | **1500** (= `pareto_keep` cap) | 1107 | valid |
| `runs/cycle_12` | ahc | **1500** (cap) | 893 | valid, but `--allow-small-pool` |
| `runs/cycle_13` | drgrpo | 1500 | 1256 | from an invalid agent |
| `runs/cycle_14` | rloo | 1500 | 1367 | from an invalid agent |
| `runs/cycle_15` | ppo | 1500 | 1050 | from an invalid agent |
| `runs/cycle_16` | grpo | — | — | stage failed, fail-closed, correct |
| `runs/cycle_17` | gflownet | 0 (header only) | — | collapsed agent |

Both valid sets hit the 1500 Pareto cap exactly, so the true survivor count is unknown —
as are the funnel ratios, because `runs/pipeline/cycle.log` is overwritten per run and now
holds only the failed grpo attempt (defect D6). `cycle_12` ran with `--allow-small-pool`, so
its survival rates are over an unrecorded pool smaller than 200 000.

---

## 3. Results

### 3.1 Model zoo — `runs/stage2b_zoo_summary.csv` (25 of 26 models, 50 folds, n = 127)

| Model | ρ (mean ± sd) | RMSE | err–σ ρ | cNLL |
|---|---|---|---|---|
| svr_rbf_combo | **0.690 ± 0.110** | 0.654 | — | 0.975 |
| rf_fp | 0.679 ± 0.098 | 0.667 | **+0.393** | 0.866 |
| extratrees | 0.674 ± 0.102 | 0.667 | **+0.407** | 0.849 |
| gp_minmax | 0.673 ± 0.109 | 0.680 | +0.320 | 0.940 |
| rf | 0.672 ± 0.085 | 0.659 | +0.390 | 0.845 |
| qrf | 0.670 ± 0.089 | 0.657 | +0.393 | 0.857 |
| … | | | | |
| ard | 0.512 ± 0.145 | 0.899 | +0.208 | 2.032 |
| mean_baseline | — | 0.949 | — | 1.362 |

The spread from best to 20th is 0.690 → 0.590, well inside one standard deviation of any
single row. Model choice among the credible families is not where the signal is; the gap to
the deep ensemble (§3.3) is.

### 3.2 Stacking — `runs/stage4b_stack.json`

`chosen: single:rf_fp`, `metric: spearman`, `stack_beats_best_single: false`,
26 candidate members (25 zoo + DeepEnsemble), 12 combiners.

| Rank | Candidate | CV risk |
|---|---|---|
| 1 | **single:rf_fp** | −0.70639 |
| 2 | stack:trimmed_mean | −0.70574 |
| 3 | single:svr_rbf_combo | −0.70048 |
| 4 | stack:median | −0.70043 |
| 5 | stack:mean | −0.69907 |

Combined σ is usable where the ensemble's is not: `combined_err_unc_rho` **+0.285**,
`combined_cov90` 0.929 against a 0.90 target, mixture NLL 1.492 (uniform) → 0.832
(log-score weights). Quote `discrete_super_learner.cv_risk`, never
`in_sample_report_do_not_quote`.

### 3.3 Critic comparison — `runs/critic_comparison.csv` ← **read this first**

5 paired outer folds, n = 127, same rows for every model.

| Model | ρ (mean) | RMSE (mean) | Folds where it is worst |
|---|---|---|---|
| RF | **0.689** | **0.671** | 0 |
| XGB | 0.678 | 0.709 | 0 |
| kNN | 0.589 | 0.793 | 1 (ρ, fold 4) |
| **DeepEnsemble** | **0.446** | **0.913** | **5 of 5 (RMSE), 4 of 5 (ρ)** |

The ensemble is the model the RL reward is built on. It is also the only model here whose σ
carries no information (`runs/stage4_uq_comparison.csv`, n = 45): err–σ ρ **−0.003** raw and
calibrated, **−0.222** for MC-dropout, against +0.252 for RF and +0.283 for the Tanimoto GP
(`runs/stage2_baselines.csv`). Calibration fixes coverage (cov90 0.867 → 0.933) and nothing
else: it rescales a σ that does not know where the error is. The σ penalty in `r_pot`, the
conformal interval, the applicability domain and EI/UCB acquisition all rest on that σ.

### 3.4 Fine-tuning ladder — `runs/stage3b_transfer.json` (10 strategies, 5 folds)

| Strategy | ρ | RMSE | err–σ ρ | Holm p vs `l2sp` |
|---|---|---|---|---|
| ema | **0.677** | 0.891 | 0.414 | 1.0 |
| swa | 0.671 | 0.877 | 0.387 | 1.0 |
| plain | 0.670 | **0.857** | 0.405 | 1.0 |
| l2sp (incumbent) | 0.669 | 0.864 | **0.541** | — |
| lp_ft | 0.659 | 0.865 | 0.410 | 1.0 |
| mixout | 0.661 | 0.949 | 0.328 | 1.0 |
| head_only / surgical_first | 0.662 | 0.876 | 0.419 / 0.423 | 1.0 |
| surgical_last | 0.661 | 0.876 | 0.421 | 1.0 |
| gradual | 0.652 | 0.891 | 0.400 | 1.0 |

Donor selection (`task_selection`): 466 candidate donor kinases, 339 judged, 290 positively
correlated, 140 strong, 9 anticorrelated; top donor P34947 (ρ 0.876, n = 11), then Q07912
(ρ 0.839, n = 102).

Nine challengers, nine Holm-adjusted p-values of exactly 1.0, mean differences of
±0.02 ρ against a fold-to-fold sd of 0.03–0.05. At n = 5 folds and 127 rows this sweep
cannot separate fine-tuning strategies, and that is the finding: **the incumbent `l2sp` is
not beaten, and nothing here is worth the complexity of switching.** `l2sp` does have the
most informative σ of the ten (+0.541).

### 3.5 Ablation ladder — `runs/stage3_ablation.csv` (held-out 45 rows)

| Arm | Description | RMSE | ρ | offset suspect |
|---|---|---|---|---|
| A0 | Scratch D-MPNN, TNK1 only | 1.144 | 0.183 | yes |
| A1 | SSL + TNK1 fine-tune, no kinome | **5.027** | 0.175 | yes |
| A2 | Kinome multi-head (A), zero-shot | 0.737 | 0.312 | no |
| A3 | Kinome multi-head (A) + fine-tune | 0.584 | 0.349 | no |
| A4 | Target-conditioned (B), zero-shot | 0.751 | **0.355** | no |
| A5 | Design B + plain fine-tune | **0.560** | 0.273 | no |
| A6 | + related-kinase weighting | 0.591 | 0.314 | no |
| A7 | FULL (+ censored loss, 3-phase L2-SP) | 0.587 | 0.328 | no |

A0 → A5 is a **51 % RMSE reduction** from pan-kinome pretraining — the architecture's central
claim, reproduced on the v4 freeze. A5 → A7 is **nothing**: the weighting, the censored loss
and the 3-phase L2-SP schedule together buy −0.027 RMSE and +0.055 ρ, inside the seed spread.
A1 remains the known broken rung (pretrained encoder + random head, no linear probe; RMSE
5.027 ≈ MAE 5.000 is the signature of a constant 5-log offset, with Pearson 0.368 holding —
it ranks like its neighbours and is simply 5 log units low). The `offset_suspect` flag fires
on A0 and A1 and nothing else, which is the detector working.

### 3.6 Candidate quality — `runs/cycle_11`, `runs/cycle_12`

| | augmem (cycle_11) | ahc (cycle_12) |
|---|---|---|
| Candidates / scaffolds | 1500 / 1107 | 1500 / 893 |
| Median R | 0.755 | 0.801 |
| Median predicted pIC50 (`mu`) | 7.232 | 7.743 |
| Median GP (`mu_gp`) | 6.483 | 6.986 |
| **Median selectivity margin (`mu_sel`)** | **−0.039** | **+0.044** |
| `mu_sel` > 0.5 / > 1.0 / > 1.5 | **0 / 0 / 0** | **0 / 0 / 0** |
| `mu_sel` < 0 | 948 | 420 |
| `hinge` term = 1.000 | **1500 / 1500** | **1500 / 1500** |
| `ad` term = 1.000 | 1201 | 1211 |
| MW > 500 / > 550 Da | 79 / 9 | **526 / 108** |
| SA > 4 | 5 | 8 |
| Already measured (InChIKey block-1) | **0** | **0** |

Three things to take from this table.

**The selectivity term is self-referential.** `calibrate_centre` sets `sel_c` to the 70th
percentile of the prior's own `mu_sel` — here **−0.460**, where the config literal is +1.2.
That calibration is a deliberate, documented fix (`tnk1/rl/scorer.py:44-52`: at `sel_c = 1.2`,
above the whole pool's maximum, `r_sel` averaged 0.0089 and bought a flat 0.38× penalty with
no gradient). It does make the term discriminative. It also makes it *relative*: a molecule
with a zero selectivity margin now scores 0.56–0.61 on a term weighted 2.5, because it is
more selective than most of what the prior emits. Downstream, `al.exploit_min_sel` is an
**absolute** 1.5 — and 0 of 3000 candidates clear it. The trainer optimises "better than the
prior"; the selector demands "30× selective"; nothing bridges the two.

**Two of six reward components are saturated at selection time.** `hinge` is exactly 1.000
for all 3000 survivors and `ad` for ~80 % of them. A term that is constant across the
selected population contributes no ranking information, and `ad` is specifically the term
documented (`tnk1/rl/reward.py:16-22`) as "the only thing stopping the policy from optimising
the critic off-distribution". It is not stopping anything here.

**`ahc` inflates molecular weight.** 35 % of its candidates exceed 500 Da (vs 5 % for
`augmem`), its top-40 median MW is 507.5, and reward correlates with MW at Spearman +0.315
(+0.485 for `augmem`). The highest-reward `ahc` series — `COc1ncc(N2CCN(c3ncnc4[nH]nc(Cl)c34)CC2)nc1S(=O)(=O)N1CCN(C)CC1`
and its congeners, R ≈ 0.849 — is one chloro-pyrazolo[3,4-d]pyrimidine core decorated with
sulfonamide/amide piperazines at 452–530 Da. Chemically coherent, and exactly the direction
a size-sensitive potency term pulls.

### 3.7 The optimism asymmetry — the sharpest result in this run

Signed `mu − mu_gp` over each candidate set (positive = deep ensemble more optimistic than
the independent Tanimoto GP):

| Set | Learned? | frac `mu > mu_gp` | median signed gap | Pearson(R, \|gap\|) | gap ≤ 0.5 | gap ∈ (0.9, 1.0] |
|---|---|---|---|---|---|---|
| augmem | **yes** | **0.987** | **+0.788** | **+0.618** | 288/1500 | 423/1500 |
| ahc | **yes** | **0.995** | **+0.821** | **+0.316** | 206/1500 | 441/1500 |
| drgrpo | no | 0.459 | −0.106 | −0.150 | 626/1500 | 217/1500 |
| rloo | no | 0.523 | +0.056 | −0.063 | 637/1500 | 202/1500 |
| ppo | no | 0.324 | −0.360 | −0.081 | 648/1500 | 157/1500 |

The three objectives that failed to learn produce molecules on which the two models agree,
symmetrically, as independent models should. The two that learned produce molecules on which
the ensemble is higher essentially always, by ~0.8 log units, and *more so the higher the
reward* — top-40 median gap 0.902 (augmem) and 0.891 (ahc) against a tolerance of 1.0. The
asymmetry cannot be a global calibration offset between the two models, because it is absent
in the near-prior molecules of the failed runs. What the successful agents learned is partly
where the deep ensemble is wrong, in the direction that pays.

The audit gate is doing its job and is also being gamed by volume: p99 of the gap is 0.996
against `audit_tol: 1.0`. In the v3 run of record the gate rejected all 89 generated molecules
at gaps of 1.18–2.37. Nothing about model agreement improved — the pool grew from 89 to
200 000, and selection over a pool that large will always find molecules just inside any
tolerance. Lowering `audit_tol` to 0.5 would cut the shortlists to 288 and 206.

---

## 4. Defects found during this run

### D1 — `rl` and `cycle` provenance keys ignore the algorithm → silent self-skip (**the reason the campaign is incomplete**)

`scripts/run_pipeline.py:487-491` tests `stage_is_current(state, s.name, …)`, keyed on the
bare stage name, while `present` is computed from algorithm-specific artifacts
(`runs/rl_<algo>/agent.pt`). So the first algorithm to finish writes `state["rl"]`, and every
later re-run of a *different* algorithm sees `present ∧ current` and skips.

Observed exactly that on 11-29. The quarantine had cleared the `cycle` entry only, so:

| Job | Stage | Outcome |
|---|---|---|
| 2275 `cycle_augmem_fix` | cycle 11 | ok, 152.5 min → rewrote `state["cycle"]` |
| 2276 `cycle_ahc_fix` | cycle 12 | ok, 173.6 min → rewrote `state["cycle"]` |
| 2279 `rl_drgrpo_fix` | rl | **skip — already run against v3/76ab324c1825** |
| 2281 `rl_rloo_fix` | rl | **skip** |
| 2283 `rl_ppo_fix` | rl | **skip** |
| 2285 `rl_grpo_fix` | rl | **skip** |
| 2292 `rl_gflownet_fix` | rl | **skip** |
| 2280 / 2282 / 2284 / 2293 `cycle_*_fix` | cycle | **skip** (2275/2276 had just made the entry current) |
| 2286 `cycle_grpo_fix` | cycle 16 | FAILED 6.2 min — pool 9 683 < `al.pool_size` 200 000 |

Every one of those jobs **exited 0**. The batch looks successful in `last_run.json` and in
`squeue` history; five 2.5-hour GPU runs simply did not happen. Fix: include the algorithm in
the state key (`rl:grpo`, `cycle:16`), and make `--only rl` refuse to skip when `--rl-algo`
differs from the recorded one.

### D2 — a collapsed agent cannot reach `al.pool_size`, and only one caller knows it

`grpo` finished at uniqueness 0.125 / 7.3 scaffolds per 128 and could supply 9 683 unique
SMILES. Stage 8 fail-closed, which is right. But `--allow-small-pool` must be passed by hand,
`cycle_ahc_fix` needed it too (so `cycle_12`'s survival rates are over an unrecorded, smaller
pool), and nothing records the realised pool size in a durable artifact. Fix: write the
realised pool size into `candidates_pre_docking.csv` metadata or a per-cycle JSON, and set
`--allow-small-pool` from the agent's measured uniqueness rather than from the operator's memory.

### D3 — the final screen has never run, and its prerequisites are absent from the cluster

`docs/HPC_COMPLETE_CAMPAIGN.md` describes docking against a prepared receptor, AiZynthFinder
route screening, PubChem/UniChem novelty checks, and `final_screen/ranked_candidates.csv`.
On the cluster: `aizynthfinder` is **not installed**, `configs/aizynth.yml` is still the
unedited template, `data/structures/` (the `tnk1_kinase.pdbqt` that `configs/final_screen.yaml`
points at) **does not exist**, and there is no `vina` on `PATH` — the only binary in the repo
is the Windows `tools/vina.exe`. Compounding it, `scripts/run_pipeline.py:359` defaults
`--skip-retro` to **True**, so every cycle in this campaign skipped route screening without
anything in the job summary saying so, while the campaign doc states "Retrosynthesis is
enabled". The 3000 candidates are therefore at `candidates_pre_docking` and cannot be
ranked, route-screened or compared to a reference until this is resolved.

### D4 — v3/v4 split brain

Predictor stages (zoo, stack, transfer, ablate, ens, oof, critic, admet, selectivity, compare)
ran against v4 `8fba70ebb270a2f1`; prior, RL and every cycle ran against v3 `76ab324c18254853`.
Nothing is wrong *within* either half, and the provenance system recorded it honestly, but the
reward that generated the candidates is built on a critic fitted to a different freeze than
the one every model comparison in §3 is computed on. Either re-run prior/RL/cycle on v4 or
state the split explicitly wherever the two halves are reported together.

### D5 — `gp_minmax_rbf` failed on all 50 folds

`LinAlgError: … 13-th leading minor of the array is not positive definite` (MinMax + RBF +
WhiteKernel, noise 0.1). It failed loudly in `zoo.log` ([25/26] on every fold) and is absent
from `stage2b_zoo_summary.csv`, so 25 of 26 planned models are in the table. Fix: raise
`alpha` / add jitter, or drop the kernel from the `core` tag.

### D6 — `runs/pipeline/cycle.log` is overwritten per run

The funnel (pool → hard gate → dual-model audit → Pareto) is the most informative artifact
Stage 8 produces, and it now contains only the failed grpo attempt. The per-job `.out` logs
record just "ok in N min". Every funnel ratio for `cycle_11`–`cycle_15` is unrecoverable
without re-running. Fix: `cycle_<n>.log`, or a `funnel.json` per cycle dir.

---

## 5. What may and may not be claimed

**May:**
- A Morgan-count random forest beats the deep ensemble on TNK1 at this data scale, on paired
  folds, on two independent data freezes (v3 and v4).
- The deep ensemble's σ is uninformative (−0.003); tree and GP σ are informative (+0.25 to +0.41).
- Stacking 26 models does not beat the best single model under the discrete super learner.
- Pan-kinome multi-task pretraining cuts scratch D-MPNN RMSE by 51 % (1.144 → 0.560).
- The three refinements above plain fine-tuning (weighting, censored loss, 3-phase L2-SP) are
  not detectable at n = 5 folds, and neither are any of the 10 fine-tuning strategies against each other.
- `dap`, `augmem` and `ahc` all learn against the production reward (6.3–7.3× prior) and emit
  valid, diverse, previously-unmeasured chemistry.
- Two successfully-trained generators produce molecules on which the critic is systematically
  ~0.8 log units more optimistic than an independent GP, increasingly so with reward, while
  three failed ones do not.

**May not:**
- Any claim about PPO, GRPO, Dr.GRPO, RLOO or GFlowNet. Five of the eight rows are quarantined
  numbers and the corrected runs do not exist.
- Any claim that the candidates are selective. Median margin ≈ 0, and 0 of 3000 reach the
  pipeline's own 1.5-log threshold.
- Any claim that candidates are novel beyond "not in our measured table". The PubChem/UniChem
  check never ran.
- Any claim of synthesisability, docking score, pose quality or improvement over a reference.
  The final screen never ran.
- Any survival-rate or enrichment figure for `cycle_11`–`cycle_15`. The funnel log is gone and
  `cycle_12`'s pool size is unrecorded.
- Any statement that the 11-29 fix batch validated the PG-scale or collapse fixes. It did not
  execute them.

---

## 6. Recommended next steps

In order. (1) and (2) are the whole gap between this run and a complete campaign.

```bash
cd ~/TO_RUN_ON_GPU

# 1. the five corrected RL objectives -- --force is mandatory (defect D1).
#    indices into RL_ALGOS=(dap augmem ahc drgrpo rloo ppo grpo gflownet); %1 keeps the
#    one-job-at-a-time agreement. ~12 h total.
sbatch --array=3-7%1 hpc/submit_array.sh rlalgo --force

# 2. then one cycle per corrected agent, distinct --cycle, --force again.
#    grpo/gflownet also need --allow-small-pool if they still concentrate.
for spec in "drgrpo 23" "rloo 24" "ppo 25" "grpo 26" "gflownet 27"; do
  set -- $spec
  sbatch hpc/submit_gpu.sh cycle --rl-algo "$1" --cycle "$2" --force --allow-small-pool
done

# 3. re-read the sweep once (1) and (2) land; cycle_candidates should stop being 0 for all 8
envs/tnk1/bin/python scripts/compare_sweeps.py

# 4. the representation sweep, the one planned arm never submitted (6 CPU tasks)
sbatch --array=0-5%1 hpc/submit_array.sh zoorep
```

Then, in the code (both trees — `rl_min/tnk1/scripts/tests` exist twice):

1. **D1:** key stage provenance on `stage:variant`. This is the single highest-value fix in
   the list; without it every future per-algorithm sweep silently no-ops on re-run.
2. **D6:** per-cycle `funnel.json` before re-running anything, so this run's successor has
   the numbers this one lost.
3. **Decide what `sel` means.** Either keep the relative calibration and replace
   `al.exploit_min_sel: 1.5` with a percentile of the same distribution, or keep the absolute
   1.5 and add an absolute floor term to the reward. As it stands the generator is rewarded
   for selectivity it is not predicted to have, and the selector rejects everything on a
   criterion the trainer never optimised.
4. **Report the optimism statistic with every shortlist.** `frac(mu > mu_gp)`, median signed
   gap and Pearson(R, |gap|) per candidate set, in the cycle output. Consider `audit_tol: 0.5`
   as a sensitivity arm rather than a replacement (survivors drop to 288 / 206).
5. **D3:** install `aizynthfinder` + public data and the prepared receptor on the cluster, or
   run the final screen locally where `tools/vina.exe` works, and make `--skip-retro` print a
   banner in the stage summary rather than defaulting silently to True.
6. **D5:** jitter `gp_minmax_rbf`'s alpha or drop it from `core`.
7. **D4:** re-run prior/RL/cycle on v4, or label the split in every joint report.

### 6.1 Open items unchanged by this run

- The ensemble remains the production critic despite being the worst predictor measured. Until
  `rf_fp` (or the chosen super-learner member) backs `r_pot`, the reward optimises the weakest
  model in the repository.
- 127 dev + 45 test exact TNK1 measurements is the binding constraint on every comparison here.
  Five-fold paired tests at n = 127 can separate RF from the deep ensemble; they cannot separate
  ten fine-tuning strategies from each other, and no amount of GPU time changes that.

---

## 7. File index

| Path | What |
|---|---|
| `runs/pipeline/state.json` | Per-stage provenance; `rl`/`cycle` entries are single-slot (D1) |
| `runs/pipeline/last_run.json` | Last submission only — the 20:38 `cycle` skip |
| `runs/stage2b_zoo_summary.csv` | 25 models × 50 folds |
| `runs/stage2b_zoo.json` | Includes the `gp_minmax_rbf` failures |
| `runs/stage4b_stack.json` | Super-learner ranking, 26 members, 12 combiners |
| `runs/critic_comparison.csv` | **The paired RF-vs-ensemble comparison** |
| `runs/stage4_uq_comparison.csv` | err–σ correlation, coverage, ECE |
| `runs/stage2_baselines.csv` | RF / XGB / kNN / TanimotoGP on the held-out rows |
| `runs/stage3_ablation.csv` | A0–A7 |
| `runs/stage3b_transfer.json` | 10 strategies, Holm-adjusted comparisons, donor selection |
| `runs/cycle_11/candidates_pre_docking.csv` | 1500 augmem candidates, 29 columns |
| `runs/cycle_12/candidates_pre_docking.csv` | 1500 ahc candidates |
| `runs/rl_{min,augmem,ahc}/` | The three valid agents, histories and `meta.json` |
| `runs/_broken_sequence_scale_kl/README.txt` | Why ppo/rloo/drgrpo/grpo are invalid — read before quoting any PG number |
| `runs/_degenerate_collapse/README.txt` | Why grpo/gflownet collapsed |
| `runs/reward_centres.json` | `pot_c` 6.171, `sel_c` −0.460 |
| `logs/dug_*_fix_*.out` | The nine self-skipped jobs and the one real failure |
| `runs/pipeline/zoo.log` | 506 KB, per-fold per-model trace |

### 7.1 Status check, reproduced

```bash
# on the cluster
squeue -u user3 -o "%.8i %.16j %.2t %.10M %.20b %R"   # empty == nothing running
cd ~/TO_RUN_ON_GPU
envs/tnk1/bin/python scripts/compare_sweeps.py        # all four sweep tables
envs/tnk1/bin/python scripts/run_pipeline.py --version v3 --plan
grep -l "skip - already run" logs/dug_*_fix_*.out     # the jobs that did nothing
```

---

## 8. Fixes applied and work queued, 2026-12-01

### 8.1 Code changes

Applied to **both** source trees and verified byte-identical (LF-normalised) against the
cluster copy. Full suite after the change: **681 passed, 15 skipped**.

| Defect | Change | Files |
|---|---|---|
| **D1** | Stage provenance and logs are keyed per variant — `rl:ppo`, `cycle:23` — instead of one shared `rl` / `cycle` slot. A re-run of one objective can no longer be skipped by another objective's record. | `scripts/run_pipeline.py` (`Stage.pkey` / `.key` / `.log_name`, all 11 call sites, `input_versions` producer map) |
| **D1** | New regression test: a legacy bare `rl` record must not mark `rl:ppo` current, each variant gets its own key and log, and nothing but `rl`/`cycle` is re-keyed. | `tests/test_stage_variant_provenance.py` (7 tests) |
| **D6** | Each variant writes `runs/pipeline/rl_<algo>.log` / `cycle_<n>.log`, so a sweep no longer truncates its own funnel. | `scripts/run_pipeline.py` |
| **D2 / D6** | Stage 8 writes a durable `runs/cycle_<n>/funnel.json`: realised pool size, `allow_small_pool`, every funnel count, the Pareto-cap flag, and the agent it sampled. | `scripts/run_stage8_cycle.py` |
| **§3.7** | The optimism statistic is now recorded and printed at the audit, **before** the gate discards the evidence: `frac_ensemble_above_gp`, median signed gap, `reward_gap_pearson`. Each record says whether it was computed over the audited population or (for backfills) the survivors. | `scripts/run_stage8_cycle.py` |
| **compare_sweeps** | The RL table matched cycles by sort order and `break`ed on `cycle_02`, so it reported `cycle_candidates = 0` for all eight objectives while `cycle_11`/`cycle_12` held 1500 each. It now matches on the agent recorded in `funnel.json`, and reports `audit_pass`, `ens_above_gp`, `gap_med`, `R_vs_gap`, `pool_frac`. No `funnel.json` means a blank cell, never a zero. | `scripts/compare_sweeps.py` (`_cycle_for_agent`) |
| **D5** | `SkGP.fit` escalates the diagonal jitter (1e-6 → 1e-2) when the Cholesky fails, prints what it took, and records `alpha_used_`. This is sklearn's own documented remedy for the exception `gp_minmax_rbf` raised on all 50 folds. | `tnk1/zoo/gp.py` |

Deliberately **not** changed: the reward. Re-centring `sel_c`, or switching
`al.exploit_min_sel` to a percentile, would make the five new RL runs incomparable to
`dap`/`augmem`/`ahc`, which is the entire point of the sweep. The §3.6 selectivity
mismatch is a decision to take between campaigns, not during one. The v3/v4 split (D4) is
left alone for the same reason — the new runs stay on v3 to match the existing agents.

### 8.2 State migration

`runs/pipeline/state.json` backed up to `state.json.bak-20261201T003212`, then given
per-variant records for the five runs that are **valid** (`rl:dap`, `rl:augmem`, `rl:ahc`,
`cycle:11`, `cycle:12`) so the guard still protects them, and a `_migrations` note. The
five invalid objectives were deliberately left with no record, so they re-run. Verified:

```
rl --rl-algo augmem  ->  [done]
rl --rl-algo ppo     ->  [STALE] !! no provenance record
rl --rl-algo grpo    ->  [STALE] !! no provenance record
```

`funnel.json` was backfilled for `cycle_02`, `cycle_02_v3`, `cycle_11`–`cycle_15` and
`cycle_17` from the Slurm job logs and the candidate CSVs, each marked
`"backfilled": true` with its lineage (valid / INVALID + which README) and its audit block
flagged as survivors-only. `cycle_12`'s realised pool size is recorded as unrecoverable.

### 8.3 Queued chain

Submitted 2026-12-01 00:35 IST. One of our jobs resident at a time throughout; GPU jobs
hold `shard:36`, CPU jobs hold none.

| Job | What | Depends on |
|---|---|---|
| `2307_[3-7]` | `dug_rlfix` — the five corrected objectives (`drgrpo`, `rloo`, `ppo`, `grpo`, `gflownet`), `%1` so one task runs at a time | — |
| `2308` | `cycle 23` drgrpo | `afterok:2307_3` |
| `2309` | `cycle 24` rloo | `afterok:2307_4, afterany:2308` |
| `2310` | `cycle 25` ppo | `afterok:2307_5, afterany:2309` |
| `2311` | `cycle 26` grpo `--allow-small-pool` | `afterok:2307_6, afterany:2310` |
| `2312` | `cycle 27` gflownet `--allow-small-pool` | `afterok:2307_7, afterany:2311` |
| `2313` | `dug_zoo_gpfix` — `gp_minmax_rbf` alone on v4 → `runs/stage2b_zoo_gp_minmax_rbf_summary.csv` | `afterany:2312` |
| `2314_[0-5]` | `dug_zoorep` — the 6-representation sweep on v4, `%1` | `afterany:2313` |

Three choices worth recording:

1. **Each cycle depends on `afterok` of its OWN array task**, not on the array as a whole.
   The invalid `agent.pt` files are still on disk, so `afterany` would have let a cycle
   quietly sample the agent whose re-run had just failed — the same class of error as D1.
   `--kill-on-invalid-dep=yes` cancels the cycle instead.
2. **`--sample-seed 2` on every cycle**, matching `cycle_11`/`cycle_12`, so the only
   difference between the eight candidate sets stays the policy and not the pool draw.
3. **`--allow-small-pool` for `grpo` and `gflownet` only.** If the collapse fix worked they
   fill the 200k pool and the flag does nothing; if it did not, we get a starved funnel
   with `pool_realised` recorded rather than another fail-closed hole like `cycle_16`.
   `drgrpo`/`rloo`/`ppo` are left to fail loudly, because a shortfall there would be new.

First task confirmed running and **not** skipping:
`[rl] STALE - outputs exist but no provenance record; re-running`, logging to
`runs/pipeline/rl_drgrpo.log`. Expect ~12 h for the array, ~15 h for the cycles, then the
CPU tail. `tests/test_pg_token_scale.py` pins the trainer end-to-end at
`0.2 < ratio_mean < 5.0`, `0 <= kl < 1.0`, `|loss| < 100` per step for all four
policy-gradient algorithms, and passes against the deployed code, so the on-scale
arithmetic is asserted rather than assumed — but confirm it on the real runs with
`runs/rl_<algo>/history.csv` before quoting any number.

### 8.4 Still blocked: docking and route screening (D3)

Not queued, because it needs a decision rather than a job. The cluster has **meeko**
(`mk_prepare_ligand.py`, `mk_prepare_receptor.py`) but **no Vina engine** — no `vina`
binary and no `vina` Python module — and no `aizynthfinder`. The prepared receptor does
exist, but only locally: `data/structures/tnk1_kinase.pdbqt`, alongside
`runs/cycle_01/docking_poses/` from the earlier Windows run with `tools/vina.exe`.
`scripts/finalize_candidates.py` also wants `--campaign`, a `run_campaign.py` namespace
that this campaign never created.

Two routes:

- **Install Vina (+ AiZynthFinder public data, ~1 GB) on the cluster.** Self-contained
  afterwards, but it mutates the one working conda env, which the project notes say is the
  only copy that runs, and it needs ~1 GB against 66 GB of free quota.
- **Run the final screen locally**, where `vina.exe` and the receptor already work: pull
  the two valid `docking_request.csv` files down and dock the top 40 per algorithm × 3
  seeds. No cluster change, but the shortlist is then produced off-cluster.

Until one is chosen, the 3000 candidates stay at `candidates_pre_docking` and nothing can
be ranked, route-screened or compared against a reference.
