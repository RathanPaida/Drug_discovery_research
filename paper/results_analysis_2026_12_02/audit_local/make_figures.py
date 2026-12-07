"""Publication figures computed from saved raw v3 artifacts, without model reruns."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[3]
RUNS=ROOT/'TO_RUN_ON_GPU/results_hpc/runs'
OUT=Path(__file__).with_name('figures')
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,
    'axes.titlesize':10,'axes.labelsize':9,'legend.fontsize':8,
    'xtick.labelsize':8,'ytick.labelsize':8,'axes.spines.top':False,
    'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,
    'savefig.facecolor':'white'})

R=pd.read_csv(RUNS/'critic_comparison.csv')
models=['RF','XGB','kNN','DeepEnsemble']
labels=['Random forest','XGBoost','kNN','Deep ensemble']
colors=['#0072B2','#009E73','#E69F00','#CC79A7']
fig,axes=plt.subplots(1,2,figsize=(7.2,3.25),layout='constrained')
for ax,metric,title,ylab in zip(axes,['rmse','spearman'],
                              ['A  Prediction error','B  Rank correlation'],
                              ['RMSE (pActivity units)','Spearman correlation']):
    for fold,g in R.groupby('fold'):
        v=g.set_index('model').loc[models,metric].values
        ax.plot(range(4),v,lw=.8,color='#adb5bd',alpha=.65,zorder=1)
        ax.scatter(range(4),v,s=19,color=colors,edgecolor='white',linewidth=.4,zorder=2)
    means=R.groupby('model')[metric].mean().loc[models]
    ax.scatter(range(4),means,s=58,marker='D',facecolor='black',edgecolor='white',linewidth=.6,zorder=4,label='Mean across folds')
    for i,v in enumerate(means):
        ax.annotate(f'{v:.3f}',(i,v),xytext=(0,8),textcoords='offset points',ha='center',fontsize=8,fontweight='bold')
    ax.set_xticks(range(4),labels,rotation=18,ha='right')
    ax.set_ylabel(ylab)
    ax.set_title(title,loc='left',fontweight='bold')
    ax.grid(axis='y',alpha=.18)
    ax.set_xlim(-.3,3.3)
axes[0].set_ylim(.42,1.11)
axes[1].set_ylim(.28,.88)
axes[0].legend(frameon=False,loc='upper left')
fig.savefig(OUT/'figure1_v3_paired_predictor_evaluation.png',dpi=300)
fig.savefig(OUT/'figure1_v3_paired_predictor_evaluation.pdf')
plt.close(fig)

H=pd.read_csv(RUNS/'rl_min/history.csv')
B=json.loads((RUNS/'rl_min/baseline.json').read_text())
fig,ax=plt.subplots(figsize=(7.2,3.15),layout='constrained')
ax.plot(H.step,H.score_mean,color='#b8cfdf',lw=.6,alpha=.65,label='Batch mean reward')
ax.plot(H.step,H.score_mean.rolling(50,min_periods=1).mean(),color='#0072B2',lw=1.8,label='50-step trailing mean')
ax.axhline(B['score_mean'],color='#8b3d21',ls='--',lw=1.2,label=f"Prior sample mean ({B['score_mean']:.3f})")
ax.set(xlabel='Optimization step',ylabel='Composite model reward',xlim=(1,1000),ylim=(0,.68))
ax.set_title('DAP optimization of the internal model reward',loc='left',fontweight='bold')
ax.grid(axis='y',alpha=.2)
ax.legend(frameon=False,loc='upper left')
last=H.score_mean.tail(10).mean()
ax.annotate(f'Last 10 steps: {last:.3f}\n{last/B["score_mean"]:.2f} times the prior reward',
    xy=(995,last),xytext=(655,.18),fontsize=9,
    arrowprops={'arrowstyle':'-','color':'#666','lw':.8})
fig.savefig(OUT/'figure2_v3_dap_reward_trajectory.png',dpi=300)
fig.savefig(OUT/'figure2_v3_dap_reward_trajectory.pdf')
plt.close(fig)

# Small secondary diagnostic: Gaussian interval calibration versus error ranking.
U=pd.read_csv(RUNS/'stage4_uq_comparison.csv',index_col=0)
T=pd.read_csv(RUNS/'stage2_baselines.csv').set_index('model')
names=['RF','Tanimoto GP','Deep ensemble','Scaled ensemble','MC dropout']
cov=[T.loc['RF','cov90_mean'],T.loc['TanimotoGP','cov90_mean'],U.loc['ensemble_raw','cov90'],U.loc['ensemble_cal','cov90'],U.loc['mc_dropout','cov90']]
rho=[T.loc['RF','err_unc_rho_mean'],T.loc['TanimotoGP','err_unc_rho_mean'],U.loc['ensemble_raw','err_unc_rho'],U.loc['ensemble_cal','err_unc_rho'],U.loc['mc_dropout','err_unc_rho']]
fig,axes=plt.subplots(1,2,figsize=(7.2,3.25),layout='constrained')
for ax,values,title in zip(axes,[cov,rho],['A  Gaussian interval coverage','B  Error ranking']):
    ax.barh(range(5),values,color=['#0072B2','#009E73','#CC79A7','#AA5C9B','#E69F00'],height=.62)
    ax.set_yticks(range(5),names)
    ax.invert_yaxis()
    ax.set_title(title,loc='left',fontweight='bold')
    ax.grid(axis='x',alpha=.18)
    for i,v in enumerate(values):
        if ax is axes[0]:
            ax.text(v-.02,i,f'{v:.3f}',ha='right',va='center',fontsize=8,color='white',fontweight='bold')
        else:
            ax.text(v+(.015 if v>=0 else -.015),i,f'{v:.3f}',ha='left' if v>=0 else 'right',va='center',fontsize=8)
axes[0].axvline(.9,lw=1,color='#444',ls='--')
axes[0].set(xlabel='Empirical coverage at nominal 90%',xlim=(0,1.03))
axes[1].axvline(0,lw=.8,color='#777')
axes[1].set(xlabel='Spearman correlation',xlim=(-.26,.40))
fig.savefig(OUT/'figureS1_v3_gaussian_uq_diagnostics.png',dpi=300)
fig.savefig(OUT/'figureS1_v3_gaussian_uq_diagnostics.pdf')
plt.close(fig)
print(OUT)
