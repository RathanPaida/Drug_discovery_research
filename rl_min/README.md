# Stage 7 RL generator

Stage 7 trains a SMILES policy against the configured predictive models. Use the
standalone scorer only for a software check. Its reward uses molecular descriptors
and a motif, so a gain on that objective gives no evidence for TNK1 inhibition.

## Run the campaign on Slurm

From the extracted `tnk1_pipeline` directory, with the packaged v3 data available,
the diagnostic campaign includes all eight objectives and candidate generation.

```bash
bash hpc/setup_env.sh &&
bash hpc/preflight.sh --skip-retro &&
bash hpc/run_pipeline.sh full --skip-retro
```

Preflight runs the tests and checks the Slurm request. The last command submits
the job. The diagnostic campaign skips route screening and final docking. External
novelty checks still need registry access. See [HPC setup](../docs/HPC_COMPLETE_CAMPAIGN.md)
for complete screening and cluster settings.

The campaign writes each algorithm under its own directory in
`runs/campaign_<id>/`. Read `campaign_status.json` for stage exits and
`rl_comparison.csv` for the available training histories and matching candidate counts.
A failed stage can leave no history. A missing candidate count means no matching
completed cycle was available. Zero means a completed cycle retained no candidates.

## Run a single objective

Use these commands from the repository root on an allocated GPU node. This example
assumes the configured processed directory already contains frozen v3 data and splits,
the trained ADMET models and the exported critic or calibrated ensemble. Use the same
configuration throughout. The prior stage also needs the configured molecule corpus.

```bash
export TNK1_CONFIG="$PWD/configs/hpc.yaml"
python scripts/run_pipeline.py --version v3 --device cuda --only prior &&
python scripts/run_stage0_check.py --version v3 --require rl --strict &&
python scripts/run_pipeline.py --version v3 --device cuda --only rl --rl-algo dap
```

For a previously prepared shared workspace, `bash hpc/run_sweeps.sh rl` submits the
eight training objectives sequentially. That sweep uses the configured processed
directory. A full campaign stores its artifacts separately.

## What the trainer does

The prior is selected by validation loss. Quality checks use the saved weights,
vocabulary, maximum length and sampling temperature. Production training requires
a passing `prior_qc.json` matching those inputs. Rebuild the prior if an older
checkpoint lacks this record. The diagnostic override `--allow-weak-prior` cannot
authorize a failed prior for pipeline training.

The default objective comes from `rl.strategy`. Use `--rl-algo` through the
pipeline or `--algo` with `python -m rl_min.run_rl`. The command
`python -m rl_min.run_rl --list-algos` lists the accepted configuration keys.

| Objective | Update |
|---|---|
| `dap` | Fit the agent log likelihood to the prior log likelihood plus the scaled reward |
| `augmem` | Repeat the update on randomized representations from the replay buffer |
| `ahc` | Fit the highest-scoring portion of the sampled batch and any replay examples |
| `ppo` | Reuse a sampled batch with clipped action ratios |
| `grpo` | Standardize group advantages and average token objectives per sequence |
| `drgrpo` | Center group advantages and use a fixed token denominator |
| `rloo` | Use a leave-one-out baseline for a single on-policy update |
| `gflownet` | Optimize trajectory balance with a learned partition function and a prior anchor |

The sampler and likelihood use the same temperature and legal tokens. Samples
without an end token receive zero reward. Equivalent SMILES share a canonical
identity for diversity, scoring and replay. Each update uses one reward schedule
step, including when its replay examples are rescored. Policy-gradient trainers
compare the agent and prior distributions over legal next tokens at the sampled
prefixes. `approx_kl` measures movement since the previous policy.

## Read the results

- `baseline.json` records a fresh sample from the frozen prior. When enabled,
  calibration uses a separate sample and the final uncertainty penalties.
- `history.csv` records the training trajectory. The changing reward schedule and
  scaffold filter affect these scores.
- `meta.json` records the algorithm, sampling settings, scoring artifacts, calibration,
  `agent_evaluation`, `reward_delta`, status and any rejection reason. Compare the
  agent and prior under the same fixed reward, seed, temperature and sample count.
  A positive delta describes that sample. Repeat across seeds to assess stability.
- `best_molecules.csv` contains retained examples rescored at the fixed reward.
  Stage 8 draws a new pool from the verified `agent.pt`.
- Aborted runs, collapsed runs and runs with no positive training or evaluation
  rewards return a failure status. A diagnostic `rejected_agent.pt` cannot enter
  Stage 8. Older agents without completion metadata need a fresh RL run.

`novel_frac` in training is the fraction of molecules first seen during that run.
`novel_vs_measured` counts structures absent from the measured dataset by first
InChIKey block. Neither metric establishes global novelty. Measured inhibition
requires experimental testing.
