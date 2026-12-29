# How Much Can Reranking Recover?

**Exact Shortlist Bounds for TNK1-Directed Molecular Generation**

[Read the manuscript](paper/ieee_tnk1_reviewed/main.pdf) · [LaTeX source](paper/ieee_tnk1_reviewed/main.tex) · [Reproduction notes](paper/ieee_tnk1_reviewed/README.md) · [Aggregate results](paper/ieee_tnk1_reviewed/replication/)

How many predicted candidates can a screening team recover by changing the ranking of a fixed library? For disjoint scaffold groups and a common cap, the paper computes the largest achievable eligible count and the fewest replacements needed to reach a feasible quota. The calculation separates limitations of the generated pool from losses introduced by the ranking.

## What the screens showed

| Training seed | Distinct strings in screen | Scored | Exploratory entries in the 1,500-item list | Best predicted margin |
|---|---:|---:|---:|---:|
| 42 | 200,000 | 174,338 | 51 | 0.710 |
| 101 | 200,000 | 172,342 | 49 | 0.750 |
| 202 | 200,000 | 168,758 | 48 | 0.710 |

See [screens.csv](paper/ieee_tnk1_reviewed/replication/screens.csv) and [capacity.csv](paper/ieee_tnk1_reviewed/replication/capacity.csv). Seeds 303 and 404 contributed training and policy evaluation only. The screens overlap across seeds.

No scored entry reached the prespecified predicted margin of 1.5. The exploratory criterion combines applicability support with a positive predicted margin. With a limit of two entries per scaffold, only 28–31 such entries could fit in a list of 1,500. These model-derived results establish neither molecular novelty nor experimentally confirmed TNK1 inhibition.

## Verify the manuscript on a CPU

Use a fresh Python environment with assertions enabled. From the repository root, run the following commands. The checks use the published aggregate tables and require no model downloads.

~~~sh
python -m pip install numpy pandas "scipy>=1.9" matplotlib
cd paper/ieee_tnk1_reviewed
python summary_check.py
python rank_check.py
python check.py
python replication_check.py
~~~

The last command regenerates a figure. Use a working copy for figure regeneration. Run **tectonic main.tex** from the same directory to rebuild the manuscript. The [paper guide](paper/ieee_tnk1_reviewed/README.md) describes the bootstrap, enumeration and integer-program checks.

## Pipeline and data

| Directory | Role |
|---|---|
| [tnk1](tnk1/) and [rl_min](rl_min/) | Scoring models, applicability, calibration, policy training and generation |
| [scripts](scripts/), [configs](configs/) and [hpc](hpc/) | Pipeline entry points, configuration and cluster packaging |
| [runs/local_gpu_20k](runs/local_gpu_20k/) | Earlier comparison and feature preparation |
| [runs/full_updated](runs/full_updated/) | Evaluation settings, provenance of reused inputs and run-specific analysis |
| [runs/full_updated/ieee](runs/full_updated/ieee/) | Matched controls, reranking, training and multi-seed queue |
| [tests](tests/) | Pipeline regression and integrity tests |

For the core tests, start at the repository root and run **python -m pip install -r requirements-core.txt** followed by **python -m pytest -q**. Some tests require the optional chemistry and deep-learning stack. See [requirements-chem.txt](requirements-chem.txt), the [runbook](docs/RUNBOOK.md) and [data provenance](docs/DATA_PROVENANCE.md) before rebuilding model inputs.

The Git repository includes code, configuration, provenance and grouped evidence. Large feature stores, frozen training tables, weights, generated structures and individual screening records stay local. A clone supports the aggregate checks above. Repeating the training and screening workflow requires preparing the inputs separately and providing compute. The local study retains its original data and run paths relative to this repository. From an equipped checkout run **python -m tnk1.utils.verify_features** and **python runs/full_updated/ieee/queue/verify_run.py** to check saved artifacts before any rerun.

The [license](LICENSE) applies to the repository code. Consult the respective providers for source-data terms.
