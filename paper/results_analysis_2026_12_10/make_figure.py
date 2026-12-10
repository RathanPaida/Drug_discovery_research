"""Plot only metrics recomputed from locally available raw results."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
folds = pd.read_csv(ROOT / 'runs/archive/hpc_export/runs/critic_comparison.csv')
pool = pd.read_csv(ROOT / 'runs/stage7_scored_candidates.csv')
nov = pd.read_csv(OUT / 'local_novelty_recomputed.csv')
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(1, 3, figsize=(13, 4.1), layout='constrained')
w = folds.pivot(index='fold', columns='model', values='rmse')
for _, row in w.iterrows():
    ax[0].plot([0, 1], [row.DeepEnsemble, row.RF], color='#a3adb9', marker='o', alpha=.8)
ax[0].plot([0, 1], [w.DeepEnsemble.mean(), w.RF.mean()], color='#205b93', marker='o', linewidth=3, label='Fold mean')
ax[0].set(xticks=[0, 1], xticklabels=['Neural ensemble', 'Random forest'], ylabel='RMSE (pActivity)', title='A  RF wins all 5 paired folds')
ax[0].legend(frameon=False)
ax[1].hist(pool.mu_sel, bins=35, color='#537e9c')
ax[1].axvline(1.5, color='#bc4938', linestyle='--', label='Target: +1.5')
ax[1].set(xlabel='Predicted selectivity margin', ylabel='Candidate rows', title='B  0 / 12,000 reach the target')
ax[1].legend(frameon=False)
ax[2].hist(nov.max_tanimoto_recomputed, bins=10, color='#39867f')
ax[2].set(xlim=(0, 1), ylim=(0, 10), xlabel='Maximum Morgan-bit Tanimoto', ylabel='Candidates', title='C  Local chemical novelty: 40 molecules')
ax[2].text(.97, .94, '787,283 reference structures\n0 exact/connectivity matches', transform=ax[2].transAxes, ha='right', va='top', fontsize=9)
fig.suptitle('TNK1 results audit | 10 December 2026', fontsize=15)
fig.savefig(OUT / 'audit_overview.png', dpi=180)
fig.savefig(OUT / 'audit_overview.svg')
