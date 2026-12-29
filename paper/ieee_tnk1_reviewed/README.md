# How Much Can Reranking Recover?

IEEEtran journal draft. Open [main.pdf](main.pdf) or upload the contents of this manuscript directory to Overleaf and select main.tex. Use pdfLaTeX twice with IEEEtran installed, or run tectonic main.tex. The manuscript was compiled using Tectonic with the IEEEtran journal class. The references are embedded in references.tex. The class is part of a standard TeX installation and is not bundled. The draft is anonymous, with no journal, volume, date of publication or copyright claim assigned.

## What the theorem shows

Given a finite pool, disjoint scaffold groups, an existing fixed-size list, one binary eligibility criterion and a common group cap, Theorem 1 returns the maximum eligible count and the fewest replacements needed to meet a feasible quota. It does not prove that any particular prediction is correct. It does not establish first publication of this mathematical result. The second derivation in rank.tex establishes a connection with known greedy matroid optimization.

## Reproduce without molecule files

Use a Python environment with pandas, NumPy, SciPy (including scipy.optimize.milp) and Matplotlib. Run the following in this folder.

- python rank_check.py verifies the four-rank identity on three screens and on spanning trees.
- python turnover.py enumerates 229,510 cases and checks every optimum and infeasibility result.
- python check.py solves 56 independent integer programs from tables/group_counts.csv, compares with tables/milp.csv, and repeats the exhaustive test.
- python bootstrap.py repeats the paired scaffold bootstrap from tables/scaffold_errors.csv.
- python summary_check.py checks quota boundaries, ablations, matched controls and repeat-seed statistics.
- python plot.py regenerates four vector figures.

The group_counts columns one, joint, kept and joint_kept are n, e, b and a in the proof. Anonymous rows have no molecular identifiers. In tables/screen.csv the column joint denotes the original strict activity and margin condition and inside_positive denotes the exploratory diagnostic. In methods.csv and group_counts.csv joint denotes the latter. In controls.csv positive_supported counts that diagnostic after profile and measured-key exclusions. Reward is computed before measured-key exclusion on standardized distinct rows and normalized by all draws.

## Project-dependent reruns

The [run-specific scripts](../../runs/full_updated/ieee/) use the repository layout. Run them from the repository root with the processed data and fitted weights in their original relative locations. Work in a separate copy to preserve the frozen outputs.

- replicate.py trains the additional agents, then invokes controls.py. This can take hours on the GPU. The original seed 42 checkpoint is reused.
- controls.py evaluates the prior, random library and accepted agents with one scoring recipe and fixed reward centers. The three training seeds are 42, 101 and 202. New matched draws are separate from the larger original campaign.
- reconstruct.py recreates the post-GP pool. audit.py calculates domain sensitivity, cap scenarios, ranking comparisons and random lists. forest.py computes the 20 paired sensitivity runs.
- The original nested validation, assay results and bootstrap inputs came from the local v3 evaluation and the earlier matched baseline archive. The source hash for the frozen v3 parquet is 76ab324c18254853a8302829ea2b5fc0b1f58024ca02b92e590a452bb22caa52.

## Before submitting

Choose a specific venue and review its length, reference, author, data and AI disclosure requirements. Confirm authorship, affiliations, funding and competing interests, verify reference metadata, and arrange independent mathematical review. The manuscript is an empirical and mathematical study of model-based decisions. It claims neither experimental inhibition nor molecular novelty. The archive does not establish prospective selectivity. Five training seeds completed. Seeds 42, 101 and 202 each supplied a large screen and matched comparisons. Seeds 303 and 404 contributed training and policy evaluation only.


## Extended experiments

This is a revised nine-page IEEEtran draft. The primary tables folder covers the original study. The replication folder contains the multi-seed screens, performance timings, scalability, size sensitivity, grouped counts and kinase results. Run python replication_check.py to check the grouped inputs and reproduce the extra figure. The formula counts one replacement for one removed baseline entry and its substitute.

The Windows orchestration code in [the queue directory](../../runs/full_updated/ieee/queue/) is for the original project layout under runs/full_updated/ieee/queue only. It requires the original data and models. It is not needed to compile the article. For the new screens, ranking uses identical scoring settings with the appropriate checkpoint's prior-based reward centers. The original seed 42 post-GP set was reconstructed. Assume neither cross-run independence of generated entries nor target inhibition from the diagnostic. See [verification.json](replication/verification.json) for pooled duplicate counts. Aggregate outputs omit individual molecular structures.

Solver times include problem assembly from counts. The archived formula implementation uses Python lists and the solver runs through SciPy. The medians of times and the median of their paired ratios need not coincide. The eight comparator kinase benchmarks train target-specific supervised models and do not test the generator on eight new targets.
