# TNK1 project — briefing notes, 7 December 2026

**Purpose:** what to tell your professor, what is new since the 3 December briefing,
and what you should be ready to defend.

**One-line summary:** the analysis backlog is now closed on everything held locally;
a new orthogonal (structure-based) audit was run for the first time and it independently
supports the project's central negative finding; one block of results is still sitting
unretrieved on the cluster.

---

## 1. The question you asked: are any results left to analyse?

**Yes — two blocks, and they are very different in kind.**

### Block A — analysable locally. *Now done (this session).*

The 2 December audit deliberately scoped itself to the artefacts it could recompute, and
left out the Cycle-01 structural and registry layer: 40 docked molecules, 3 clinical
controls, a PubChem/UniChem novelty check, and a 12,000-molecule scored pool. Those files
were on this machine the whole time and had **never been through a statistical analysis**.
They have now been analysed, and they produced the strongest new result in the project
(Section 3 below).

### Block B — not analysable here. *Still outstanding.*

The chain of jobs submitted on 1 December (job IDs 2307–2314) has never been pulled down:

| Queued 1 Dec | What it would settle |
|---|---|
| 5 corrected RL objectives (PPO, RLOO, Dr.GRPO, GRPO, GFlowNet) | turns the RL comparison from 3-of-8 into 8-of-8 |
| 5 candidate cycles (23–27) | candidate sets for the corrected agents |
| `gp_minmax_rbf` refit | the 26th zoo model, which failed all 50 folds |
| 6-arm representation sweep | the one planned arm never submitted |

The cluster (`172.17.120.214`) **did not answer on port 22 from this machine today** — the
connection timed out. That is almost certainly a network/VPN issue rather than a dead
cluster, but it means nothing new could be retrieved. Local result files are unchanged
since 20 November; the only things that moved after 1 December were code, the run report
and the paper build.

**What to say:** *"The local analysis backlog is closed. The remaining gap is retrieval,
not analysis — eight jobs finished or are sitting on the cluster and I can't reach it from
my machine."*

### Block C — never run at all

Docking, retrosynthetic route screening and the registry novelty check for the **3,000
Cycle-03 candidates** have never executed, because the cluster has ligand/receptor
preparation tools but **no docking engine and no retrosynthesis package**. This is a
decision for your professor, not a job to queue — see Section 6.

---

## 2. What the paper now contains

A full IEEE-format manuscript covering, in one controlled comparison:

- **26 base models** across 4 molecular representations, 50 folds (25 evaluated, 1 failed)
- **A 12-combiner stacking / discrete super learner** over all 26 candidates
- **The deep-ensemble critic** on 5 paired outer folds, on **two independent data freezes**
- **10 fine-tuning strategies** with Holm correction
- **An 8-rung pretraining / transfer-learning ablation** (A0–A7)
- **8 reinforcement-learning objectives** sharing one trainer, scorer and reward
- **12,040 generated candidates** across two freezes and three generators
- **A 40-molecule orthogonal structural + novelty audit** (new)

Files: `paper/results_analysis_2026_12_07/` — `tnk1_audit_ieee.tex` (the manuscript),
six publication figures, `results_master.json` (every number, with provenance), the
analysis scripts, and a readable `.docx` copy.

---

## 3. The genuinely new findings (from Block A)

These were computed this session from raw files, with SHA-256 hashes recorded. They are
the most defensible numbers in the project, because they were recomputed rather than
transcribed.

**a) The shortlist binds measurably *worse* than clinical drugs.**
Mean Vina affinity of the 40 candidates is **−7.30 ± 1.46 kcal/mol**; the three clinical
controls (dasatinib, bosutinib, TP-0903) average **−8.68**. That is a **1.37 kcal/mol
gap**, Cohen's d = 0.94, p = 6×10⁻⁷. Only 7 of 40 beat the control mean and **only 1 of
40** beats the best control.

> ⚠️ **This corrects the earlier paper.** The November IEEE draft said the candidates
> "closely match clinical controls". They do not. Be ready for this question — it is the
> single most important correction in the set.

**b) The critic's potency ranking is not corroborated by docking.**
Spearman ρ between predicted pIC₅₀ and docking affinity is **+0.152** (95% CI
−0.152 to +0.437, p = 0.35). Because affinity is "more negative = stronger", *agreement*
would require a **negative** ρ. So the point estimate is not just non-significant, it
points the wrong way.

**c) The one apparent agreement is a confound — and you should raise this yourself.**
The composite reward *does* correlate with docking (ρ = −0.507, p = 0.0008). That looks
like validation, but it isn't: **synthetic-accessibility score correlates with docking far
more strongly (ρ = +0.753)**. Bigger, more complex molecules simply score better in Vina.
Raising this before your professor does demonstrates you understand your own result.

**d) The hinge term survives the check.** Molecules contacting the hinge region dock
significantly better (−7.66 vs −6.56 kcal/mol, p = 0.035). This is the one reward
component with independent structural support — a positive finding worth stating.

**e) The selectivity failure is systematic and much older than we thought.**
In Cycle-01: **all 40** docked candidates and **all 12,000** pool candidates have a
*negative* predicted selectivity margin (median −1.23; best in 12,000 is +0.25). Combined
with Cycle-03's 3,000, that is **0 of 12,040 candidates** reaching the pipeline's own 1.5
threshold — across two data freezes and three different generators.

**f) Novelty held up.** 0/40 matched PubChem, 0/40 matched UniChem, mean max Tanimoto
0.405, 22 distinct scaffolds. State this as *registry absence*, **not** as worldwide
novelty or freedom-to-operate.

---

## 4. The four results to lead with

If you only get ten minutes, these are the four.

**1. The critic is the worst model in the pipeline — on two independent datasets.**
Random forest RMSE **0.675** vs deep ensemble **0.954** (29.2% better, wins 5/5 folds) on
v3; **0.671 vs 0.913** on v4. This matters because the deep ensemble is what the RL reward,
the conformal intervals, the applicability domain and the acquisition function are all
built on.

**2. Calibration fixes coverage without fixing anything that matters.**
Temperature scaling moved 90% coverage from 0.867 to 0.933 while the error–σ correlation
stayed at **−0.003**. Tree and GP models get **+0.39 to +0.41** on the same rows. A
well-calibrated interval can still carry zero information about *where* the error is.

**3. Pretraining pays; everything stacked on top does not.**
Pan-kinome pretraining cuts scratch RMSE **1.144 → 0.560 (51%)**. But related-kinase
weighting, censored loss and 3-phase L2-SP give **0.591 and 0.587** — no better. All 10
fine-tuning strategies have **Holm-adjusted p = 1.0**. And a Morgan-count random forest
scores **0.442** on the same held-out rows, beating every neural arm.

**4. The generator partially learns the critic's error — with a clean control.**
On the two objectives that learned, the ensemble reads above an independent GP in **98.7%
and 99.5%** of 1,500 molecules, median **+0.79 / +0.82** log units, and the gap **grows
with reward** (r = +0.62). On the three objectives that *failed* to learn, the models
agree symmetrically (45.9% / 52.3% / 32.4%, r ≈ 0).

> **Why the control is the whole argument:** if this were a global calibration offset
> between two models, it would show up everywhere. It shows up *only* where optimisation
> succeeded. That is what makes this reward hacking rather than miscalibration. If your
> professor pushes on one thing, it will be this — and this is the answer.

---

## 5. Where you are exposed — know these before you walk in

Be the one who raises these.

| Issue | The honest position |
|---|---|
| **Statistical power** | 5-fold Wilcoxon has a *minimum possible* p of 0.0625 at n = 5. It **cannot** reach 0.05 however large the effect. Don't present 0.0625 as significance; present "wins 5/5 folds" and the effect size. The pooled per-row p = 8.6×10⁻⁴ is a *different, more exploratory* estimand. |
| **Two evidence tiers** | The 26-model zoo, stacking, transfer ladder, ablation, RL table and optimism result are **transcribed from the run report** — the raw files are on the cluster. Only the v3 critic comparison, the UQ/conformal diagnostics, the DAP trace and the new Cycle-01 analysis were recomputed from hashed raw files. The manuscript marks every number T1 or T2. **Do not blur this.** |
| **5 of 8 RL rows are quarantined** | PPO/RLOO/Dr.GRPO had a sequence-scale policy-gradient bug; GRPO/GFlowNet collapsed. Fixes are written, tested and deployed; the re-runs have not landed. **Never present these as algorithm comparisons.** They are implementation failures — which is exactly what makes them a valid control. |
| **Split-freeze campaign** | Predictor stages ran on v4, but prior/RL/cycle ran on v3. Any joint statement spans two tables. |
| **Docking is a model, not an assay** | 3 controls is too few to characterise a scoring function, and the Cycle-01 shortlist cannot validate the Cycle-03 candidates. |
| **No biology anywhere** | Nothing has been synthesised or assayed. Reward is an internal predictor score. No claim of inhibition, selectivity, safety or benefit is supported. |

### Corrections to the earlier (November) paper
Flag these explicitly so nobody is working from stale numbers:
- Candidates dock **worse** than controls, not "closely matching".
- pIC₅₀ vs docking is ρ = +0.152 / r = +0.188, **not** r = 0.024.
- Use pActivity: the 172 exact points mix 105 IC₅₀ and 67 K_d.
- The production model uses D-MPNN **+ concatenated features**, not cross-attention.
- The Q05397 off-target is **PTK2/FAK**, not PYK2.
- Different dataset freezes reuse the same target evidence — they are **not** independent
  validation cohorts.
- Local-table absence is **not** worldwide novelty or a patent conclusion.

---

## 6. What to ask your professor to decide

Three decisions, all genuinely his/hers to make:

1. **Retrieval access.** The cluster didn't answer today. Confirm whether VPN/campus
   network access is needed, then pull jobs 2307–2314 and the RL comparison completes.

2. **Docking for Cycle-03 — pick one.** Either (a) install AutoDock Vina + AiZynthFinder
   on the cluster (~1 GB, but it mutates the only working conda environment), or (b) run
   the screen locally, where `vina.exe` and the prepared receptor already work, accepting
   that the shortlist is then produced off-cluster. **Until one is chosen, the 3,000
   candidates cannot be ranked at all.**

3. **What `sel` should mean.** This is the real scientific decision. The trainer rewards
   "more selective than the prior" (a *relative* criterion, centred at −0.46); the selector
   demands an *absolute* 1.5. Nothing bridges them, which is why 0 of 12,040 candidates
   pass. Either make the selector a percentile of the same distribution, or add an absolute
   floor term to the reward. **Changing it mid-campaign would make new RL runs
   incomparable to the existing three**, so this is a between-campaigns decision.

---

## 7. The framing that makes this a strong result, not a disappointing one

Your professor may ask why so much of this is negative. The answer:

> *"The pipeline works as engineering — 66.8 GPU-hours across 61 jobs, no OOM, no path
> errors, one correct fail-closed. What it demonstrates is that at 172 measurements, the
> deep components don't pay for themselves, and the generative stage measurably optimises
> its critic's error. Both findings replicate across two independent data freezes, and the
> second one has an internal negative control. That is a publishable methodological result
> about low-data drug discovery — and it is a far more useful finding than another
> shortlist of molecules nobody has assayed."*

The contribution is **the audit protocol and its findings**, not a drug candidate. The
paper is framed that way throughout.
