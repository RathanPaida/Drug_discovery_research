# When can a shortlist be repaired?

**Lead result.** In a retrospective 40-kinase study, drawing candidates across scaffolds helped meet moderate activity quotas but hurt under the strictest threshold. The effect concerns selection within measured libraries. It does not establish a general failure rate for de novo generation.

![Comparison of shortlist feasibility and simulated early detection](../runs/shortlist_lab/overview.png)

## What changed with acquisition

Each of 200 target/split combinations supplied 200 held-out molecules. We restricted the available library to 60 using three acquisition policies. Could any list of 20 include 15 measured hits, with no more than two per scaffold? Failure includes inability to fill 20 places. The comparison uses identical test pools. Round robin cycles through ranked scaffold queues, taking one per scaffold per round. It does not see labels. The 60 were selected from a pool scored in full, so this is not a claim of saved scoring cost.

| Measured hit threshold | Highest RF score first | Uniform | Scaffold round robin | Round robin minus highest, percentage points (95% bootstrap interval) |
|---|---:|---:|---:|---:|
| pIC50 ≥ 7 | 15.5% | 9.0% | 1.5% | −14.0 [−19.5, −9.0] |
| pIC50 ≥ 8 | 38.0% | 63.5% | 30.5% | −7.5 [−13.5, −2.0] |
| pIC50 ≥ 9 | 93.0% | 96.0% | 96.0% | +3.0 [+0.5, +6.0] |

At threshold 7 the score-first pools averaged 55.36 hits compared with 43.38 for round robin. However, 30 of 200 score-first pools could not even fill 20 places under the cap. That accounts for 30 of their 31 infeasible cases. At threshold 9 the score-first pools averaged 10.35 hits versus 5.07 for round robin. Activity scarcity dominates. This crossover is an exploratory hypothesis. Thresholds 8 and 9 reuse the RF trained at 7. The paired bootstrap resampled 40 targets, retaining all five splits, 5,000 times. Intervals are descriptive, unadjusted for multiplicity or kinase-family dependence.

## Primary analysis and external replication

The local protocol was saved before the main fits, after feasibility inspection. It was not preregistered. The primary setting used RF, stored scaffold, full 200-item pool, k=20, cap two and q=15 at pIC50 ≥7. **Only 2 of 200 unconstrained lists missed the quota. Both were repairable with label knowledge.** This small denominator precludes the suggested universal headline. The score-ordered cap-aware list met the quota in 191/200 (95.5%, target bootstrap 92.5–98.0%). Seven additional cases could reach it using the label oracle. Two were infeasible, one due to size. These need not be the same cases as the two unconstrained failures.

| Source | Primary evaluation | Interpretation |
|---|---|---|
| Local kinase records | 40 targets × 5 repeated scaffold holdouts × 3 rankers × 3 partitions × 3 caps × 3 quotas = 16,200 queries | Repeated conditions, not independent observations |
| [Strasbourg LIT-PCBA AVE](https://drugdesign.unistra.fr/LIT-PCBA/) | 15 assay tasks, 656,915 retained validation rows across tasks | External retrospective evaluation, with different endpoint definitions, pool sizes and prevalence |

All 15 external uncapped top-20 lists missed q=15. Five pools had fewer than 15 actives in total. Ten could reach the quota with perfect knowledge and cap two. **No external failure at this setting was caused solely by the cap.** For q=1, 5 and 10 the corresponding pool-limited fractions among failures were 0/6, 2/14 and 5/14. A stringent quota can make scarcity nearly tautological. Never present 5/15 as a generator failure rate. The results use the T/V files and research-team processing described in README.md, not official leaderboard results.

## Three-objective audit

The exact dynamic program covers score, eligible count and turnover. A second algorithm solves a requested frontier cell via four-category cut inequalities and a discrete concave overlap search. See THEORY.md. Across 600 RF/grouping folds, the projection agreed with the old turnover calculation for 12,600 quota queries. The 1,308 saved nondominated cells are in frontier.csv. On the 199 size-feasible scaffold folds, the chosen oracle cell agreed with integer optimization in every case. One fold could not fill 20 places. Scores were quantized at 0.00001 for these comparisons.

| Operation | Median wall time | Scope |
|---|---:|---|
| Partition greedy | 0.010 ms | Score only, sorted inputs |
| Cap-only MILP | 3.48 ms | Same feasible set |
| Dense DP | 4.22 ms | Whole frontier |
| Overlap flow | 6.17 ms | One exact cell with witness |
| Joint MILP | 4.08 ms | Fixed turnover and minimum quota |
| Published OPDiv | 27.31 ms | Pairwise exclusion |
| Pairwise MILP | 11.88 ms | Same graph and objective |

Timings are single calls per input in a fixed order during other laptop work. No universal speed advantage follows. The flow search needed only one to three flow solves on these cells. Across 200 paired graphs, the [OPDiv implementation](https://pypi.org/project/opdiv/0.1.0/) and MILP matched optimal utility in every case. Different optimal ties yielded slightly different measured counts. GPDiv filled 199 lists. The clique capacity upper bound was exact on 198/200, with gaps of one and two in the other cases. Most capacities were near 20. This is no guarantee on other graphs.

The weak top-k fairness method reduces to the same greedy solution under upper caps only. Binary all-prefix proportional ranking was tested separately against weak binary bounds. Neither uses measured labels for selection. Crossing scaffold and Butina caps filled 199 lists, of which 190 met quota. A nested integer-grade experiment ran on 40 splits at seed 42. The expected-quota model returned 192 lists, of which 175 met quota. The sufficient risk constraint returned 139, all meeting quota here. Its probability model is hypothetical. No calibration or independence conclusion follows from this selected subset.

## Forecasting and stopping

The original simultaneous intervals were conservative. At 25% of sampled groups the primary scaffold forecast had mean absolute truncated-capacity error 0.136 and Spearman correlation 0.307 with realized capped hit count. The first measure benefits from saturation at 20. The original intervals flagged no external impossibility before the census.

A **post hoc** finite-population test enumerates occupancy patterns under cap two. It flagged four of five impossible external pools before census in one ordering and none of the ten feasible pools. Repeated simulations used the actual group histograms for the five impossible pools and synthetic boundary populations for the other check. They used raw observed sums. The archived single-order replay used the conservative integer upper surrogate described in THEORY.md.

- Over 5,000 orders per impossible pool, average early detection was 67.3%. Rates were 100%, 100%, 5.86%, 48.60% and 81.82% for ADRB2, ESR1 agonist, IDH1, OPRK1 and PPARG.
- The largest simulated false-stop rate over 120 boundary settings was 2.0% (5,000 trials per setting). The formal guarantee comes from the sampling proof.
- This is group sampling from an enumerated pool. No prospective generation savings were measured. A new independent benchmark is needed because the stopping test was developed after examining the first results.

## Generation and policy intervention

Two small autoregressive language models were trained on the training actives for every kinase split, for 400 fits. Sampling was restricted to the 200 held-out structures and evaluated on 60 sampled entries. At threshold 7, GRU and transformer draws each gave 10.0% infeasible pools versus 8.5% under paired uniform sampling. The 95% intervals for the paired differences include zero. The independently sampled uniform control in the earlier acquisition experiment uses another draw.

The RTX 4060 ran a separate TNK1 pilot from the project's prior. Counts below measure distinct eligible canonical SMILES after the scaffold cap under a fixed model reward. They are not experimental activity labels.

| Seed | Prior | Standard DAP | Capacity bonus |
|---|---:|---:|---:|
| 42 | 43 | 41 | 43 |
| 101 | 41 | 43 | 44 |
| 202 | 38 | 41 | 38 |
| 303 | 48 | 57 | 56 |
| 404 | 48 | 50 | 54 |
| Mean | 43.6 | 46.4 | 47.0 |

The bonus improved three of five pairs and lost two. The mean gain was 0.6 slots per 512 draws. The cap rarely bound. This pilot does not justify a claim that cap-aware RL improves molecular discovery. The existing TNK1 positive-margin diagnostic is not used as the primary outcome of this study.

## Submission judgment

The strongest follow-up is a prospective replication of the acquisition tradeoff and stopping rule with a frozen protocol. The proofs and computational evidence support a methods study, without claiming mathematical priority or discovery of a TNK1 inhibitor. The prior IEEE draft is unchanged and these results have not been submitted.
