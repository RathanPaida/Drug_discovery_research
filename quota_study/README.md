# Early stopping under diversity caps

This supplement contains the local analysis plan, code, aggregate results and an unregistered follow-up design. Paths are relative to the extracted root. Use Python 3.10.20 and the versions in quota_study/requirements.txt. Keep the working directory layout. Run scripts normally without Python optimization so verification assertions remain active.

## Reproduce the paper from aggregate tables

    python quota_study/design.py
    python quota_study/limits.py
    python quota_study/checks.py
    python quota_study/analysis.py
    python quota_study/figure.py

The figure is written to paper/ieee_quota_study/power.pdf. Place it beside main.tex in the separate LaTeX bundle for compilation. The package includes the data needed for the five commands. The exact code checks the byte hash of PROTOCOL.md. Preserve original line endings.

- design.py computes the risk table, tags, costs and matched comparators. limits.py independently enumerates 256 pairs of scalar cutoffs. checks.py checks model-free risks, toy problems, file decisions and agreement across output tables.
- runs/quota_study/panels.csv gives the locked analysis by assay and panel. alternatives.csv contains post hoc replays. The bootstrap in assay_ci.csv resamples entire assays. A minus value of none means an absolute estimate. Other rows subtract the specified method. Rates are proportions. For equal panel counts per assay, averaging panels gives equal overall assay weights. Conditional rates divide the pooled events by the pooled eligible count on each resample.
- reasons.csv and original_counts.csv give distinct denominators for capped ranking failures and uncapped top-20 misses. In acquisition.csv, capped=-1 means inadequate size. In stress.csv, cross_max=-1 means no complete list. Stress analysis uses original holdout order for clustering. The secondary score check in extensions.csv clusters the score-sorted fold. Columns variable, nested and crossing are optimal score sums in units of 0.00001. graded is an integer.
- The locked endpoints are identified in PROTOCOL.md. Exploratory analyses include the second maximal cutoff, the equal-spending replay, analytic power limit, severity bins, and crossing and cap-specific stress analyses. The study is retrospective. See FOLLOWUP.md for proposed independent validation.

## Repeat raw computations

    python quota_study/pcba.py
    python quota_study/kinase.py
    python quota_study/stress.py
    python quota_study/specialized.py

The PCBA script downloads the public archive when missing, verifies SHA-256 and recomputes the original and exploratory policies. It checks existing primary tables for agreement. The 128 task files under runs/quota_study/replication and 48 files under runs/quota_study/kinase are local resume caches. Use a fresh extraction for new runs. The PCBA source is https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/pcba.csv.gz with SHA-256 b429a13ff6310aabb2d5ae1f41ea9d9c025e2c73fbf733cea33a62b4f163db19.

The last three commands require separate local input data. For kinase.py and stress.py use runs/full_updated/processed/kinome_long_v3.parquet matching runs/shortlist_lab/manifest.json. For specialized.py use runs/full_updated/ieee/audit.parquet and runs/full_updated/ieee/queue/{101,202}/audit.parquet. The package contains no structures, model checkpoints or raw training records. The historical protocol.json describes the earlier 40-target study. The new specification is quota_study/PROTOCOL.md.

## Use the single-partition decision tool

    python quota_study/inspect_panel.py plan.csv --freeze members.csv
    python quota_study/inspect_panel.py plan.csv --labels cumulative.csv --look 10

Use a CSV with one group column and one row per member. Freeze once. Keep the resulting group,size,tag plan immutable. At each scheduled look supply one row per due group in a CSV with columns group,measured,hits. The example shows look 10. Use 2, 5, 10, 15, 20 in sequence. Earlier stops are reconstructed from the cumulative data. The program checks due group coverage, full measurement counts and impossible hit counts. Independent custody must ensure the plan and labels have not changed. The tool implements the single partition only. The crossing verification in stress.py is a separate retrospective experiment.
