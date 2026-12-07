"""Read-only recomputation of saved TNK1 result artifacts; never trains models.

Run with Python containing numpy, pandas, scipy and pyarrow:
  python recompute_metrics.py --root PATH_TO_ml_research
Optional --runs permits re-auditing a newer downloaded runs directory.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats


def metrics(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    return dict(n=len(y), rmse=float(np.sqrt(np.mean((y-pred)**2))),
                mae=float(np.mean(np.abs(y-pred))),
                spearman=float(stats.spearmanr(y,pred).statistic),
                pearson=float(stats.pearsonr(y,pred).statistic))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[3])
    ap.add_argument('--runs',type=Path)
    ap.add_argument('--out',type=Path,default=Path(__file__).with_name('verified_metrics.json'))
    args=ap.parse_args()
    root=args.root.resolve()
    runs=args.runs.resolve() if args.runs else root/'TO_RUN_ON_GPU/results_hpc/runs'
    used=[]
    def csv(p):
        used.append(p); return pd.read_csv(p)
    def js(p):
        used.append(p); return json.loads(p.read_text(encoding='utf-8'))
    out={'artifact_directory':str(runs),'analysis_date':'2026-12-02',
         'scope':'Recomputation of available artifacts; no new model training or assays.'}
    R=csv(runs/'critic_comparison.csv')
    E=csv(runs/'stage4_oof_predictions.csv')
    P=csv(runs/'critic_comparison_per_row.csv')
    recalculated=[]
    for fold,g in E.groupby('fold'):
        recalculated.append({'fold':fold,'model':'DeepEnsemble',**metrics(g.y,g.mu)})
    for (fold,model),g in P.groupby(['fold','model']):
        recalculated.append({'fold':fold,'model':model,**metrics(g.y,g.pred)})
    RR=pd.DataFrame(recalculated)
    match=R.merge(RR,on=['fold','model'],suffixes=('_saved','_recomputed'),validate='one_to_one')
    out['per_fold_recomputation_max_absolute_difference']={
        c:float(abs(match[c+'_saved']-match[c+'_recomputed']).max())
        for c in ('n','rmse','mae','spearman','pearson')}
    assert max(out['per_fold_recomputation_max_absolute_difference'].values())<1e-10
    args.out.parent.mkdir(parents=True,exist_ok=True)
    RR.to_csv(args.out.with_name('recomputed_fold_metrics.csv'),index=False)
    out['critic_provenance']=js(runs/'critic_comparison.json')
    out['fold_summary']={}
    for model,g in R.groupby('model'):
        out['fold_summary'][model]={m:{'mean':float(g[m].mean()),'sample_sd':float(g[m].std(ddof=1))}
                                    for m in ('rmse','mae','spearman','pearson')}
    out['pooled_oof']={'DeepEnsemble':metrics(E.y,E.mu)}
    out['row_join_checks']={}
    out['paired_tests']={}
    ens=R[R.model=='DeepEnsemble'].set_index('fold')
    for model,b in P.groupby('model'):
        j=E.merge(b,on=['fold','key'],suffixes=('_ens','_base'),validate='one_to_one')
        out['row_join_checks'][model]={'rows':len(j),'unique_keys':j.key.nunique(),
            'max_target_difference':float(np.max(abs(j.y_ens-j.y_base)))}
        out['pooled_oof'][model]=metrics(j.y_base,j.pred)
        d=abs(j.y_ens-j.mu)-abs(j.y_base-j.pred)
        base=R[R.model==model].set_index('fold').loc[ens.index]
        rmse_diff=ens.rmse-base.rmse
        rho_diff=base.spearman-ens.spearman
        out['paired_tests'][model]={
            'rmse_improvement_mean':float(rmse_diff.mean()),
            'rmse_improvement_fraction':float(rmse_diff.mean()/ens.rmse.mean()),
            'rmse_folds_better':int((rmse_diff>0).sum()),
            'rmse_fold_wilcoxon_two_sided':float(stats.wilcoxon(rmse_diff,method='exact').pvalue),
            'spearman_improvement_mean':float(rho_diff.mean()),
            'spearman_folds_better':int((rho_diff>0).sum()),
            'spearman_fold_wilcoxon_two_sided':float(stats.wilcoxon(rho_diff,method='exact').pvalue),
            'absolute_error_improvement_pooled':float(d.mean()),
            'row_wilcoxon_two_sided_exploratory':float(stats.wilcoxon(d).pvalue)}
    idx=np.random.RandomState(0).permutation(len(E))
    a,b=idx[:len(E)//2],idx[len(E)//2:]
    y,mu,sd=E.y.values,E.mu.values,E.sigma_tot.values
    tau=float(np.sqrt(np.mean(((y[a]-mu[a])/np.maximum(sd[a],1e-6))**2)))
    scores=abs(y[b]-mu[b])/np.maximum(tau*sd[b],1e-6)
    k=math.ceil((len(b)+1)*.9)
    q=float(np.sort(scores)[k-1])
    out['calibration_recomputed']={'temperature_n':len(a),'quantile_n':len(b),'tau':tau,'q':q,
        'order_statistic_1based':k,
        'q_times_tau':q*tau,
        'calibration_subset_empirical_coverage':float(np.mean(scores<=q)),
        'oof_error_total_sd_spearman':float(stats.spearmanr(abs(y-mu),sd).statistic),
        'oof_error_epi_sd_spearman':float(stats.spearmanr(abs(y-mu),E.sigma_epi).statistic),
        'warning':'Calibration-subset coverage is in-sample. Test table cov90 uses 1.645*tau*sigma and is Gaussian, not q*tau*sigma conformal coverage.'}
    out['heldout_baseline_table']=csv(runs/'stage2_baselines.csv').replace({np.nan:None}).to_dict('records')
    out['heldout_uq_table']=csv(runs/'stage4_uq_comparison.csv').replace({np.nan:None}).to_dict('records')
    h=csv(runs/'rl_min/history.csv')
    baseline=js(runs/'rl_min/baseline.json')
    best=csv(runs/'rl_min/best_molecules.csv')
    meta=js(runs/'rl_min/meta.json')
    last=h.tail(10)
    out['dap_generation']={'steps':len(h),'prior_baseline':baseline,
        'first_10_mean_score':float(h.head(10).score_mean.mean()),
        'last_10_means':{c:float(last[c].mean()) for c in ('score_mean','validity','uniqueness','novel_frac','n_scaffolds')},
        'reward_multiple':float(last.score_mean.mean()/baseline['score_mean']),
        'best_molecule_rows':len(best),'unique_saved_smiles':best.smiles.nunique(),
        'max_saved_score':float(best.score.max()),'seed':meta['seed'],
        'candidate_rows_after_audit':len(csv(runs/'cycle_02/candidates_pre_docking.csv')),
        'warning':'Reward is an internal predictor score, not measured biological improvement. Last ten steps are not independent replicated training runs.'}
    proc=root/'data/processed'
    p=proc/'kinome_long_v3.parquet'; used.append(p)
    data=pd.read_parquet(p)
    sp=js(proc/'splits_v3.json')
    t=data[data.uniprot_id=='Q13470']
    exact=t[t.censored==0]
    dev=exact[exact.inchikey_block1.isin(sp['dev_keys'])]
    test=exact[exact.inchikey_block1.isin(sp['test_keys'])]
    all_dev=t[t.inchikey_block1.isin(sp['dev_keys'])]
    all_test=t[t.inchikey_block1.isin(sp['test_keys'])]
    sc_overlap=set(all_dev.scaffold.dropna())&set(all_test.scaffold.dropna())
    out['dataset_v3']={'rows':len(data),'targets':data.uniprot_id.nunique(),
        'measured_compounds':data.inchikey_block1.nunique(),'tnk1_rows':len(t),
        'tnk1_unique_compounds':t.inchikey_block1.nunique(),'tnk1_exact':len(exact),
        'tnk1_censored':int(t.censored.sum()),'exact_endpoint_counts':exact.standard_type.value_counts().to_dict(),
        'dev_compound_keys_in_split':len(sp['dev_keys']),'test_compound_keys_in_split':len(sp['test_keys']),
        'exact_dev_rows':len(dev),'exact_test_rows':len(test),
        'exact_dev_endpoint_counts':dev.standard_type.value_counts().to_dict(),
        'exact_test_endpoint_counts':test.standard_type.value_counts().to_dict(),
        'dev_test_key_overlap':len(set(sp['dev_keys'])&set(sp['test_keys'])),
        'dev_test_scaffold_overlap_including_empty':len(sc_overlap),
        'dev_test_nonempty_scaffold_overlap':len(sc_overlap-{''}),
        'oof_key_matches_exact_dev':set(E.key)==set(dev.inchikey_block1),
        'target_range_exact':[float(exact.pact.min()),float(exact.pact.max())]}
    p1=proc/'kinome_long_v1.parquet'; used.append(p1)
    data1=pd.read_parquet(p1)
    target1=data1[data1.uniprot_id=='Q13470']
    same=target1.merge(t,on='inchikey_block1',suffixes=('_v1','_v3'),validate='one_to_one')
    sp1=js(proc/'splits_v1.json')
    out['v1_v3_target_reuse']={'joined_compounds':len(same),
        'max_pactivity_change':float(abs(same.pact_v1-same.pact_v3).max()),
        'censor_flags_equal':bool((same.censored_v1==same.censored_v3).all()),
        'identical_split_partitions':{k:sp1[k]==sp[k] for k in ('dev_keys','test_keys','cv')}}
    oo=E.merge(exact[['inchikey_block1','standard_type','scaffold']],left_on='key',right_on='inchikey_block1',validate='one_to_one')
    out['oof_scaffolds']={'total':oo.scaffold.nunique(),
        'shared_between_outer_folds':int((oo.groupby('scaffold').fold.nunique()>1).sum()),
        'per_fold':oo.groupby('fold').scaffold.nunique().to_dict()}
    out['interpretation_cautions']=[
        'Fold sample SD is descriptive spread, not a confidence interval.',
        'The same scaffold folds recur across model comparisons; folds and per-compound errors are not independent experiments.',
        'Per-row Wilcoxon p values are exploratory because observations may share scaffolds and training sets.',
        'Heldout baseline *_std values are over random seeds evaluated on one fixed set of 45 exact test rows, not five independent test sets.',
        'Mixed IC50 and Kd endpoints require pActivity wording, not universal pIC50.',
        'The ensemble-calibrated cov90 table uses Gaussian intervals; the finite-sample split-conformal guarantee does not directly follow for pooled OOF calibration transferred to a different ensemble.',
        'DeepEnsemble v3 paired comparison uses 5 OOF members while final production ensemble uses 10.',
        'No generated compound has experimentally measured TNK1 inhibition in these artifacts.',
        'Cross-freeze results are not independent replications when TNK1 target rows and splits are reused.',
        'Model disagreement alone does not identify which predictor is biologically correct.'
    ]
    out['inputs']=[{'path':str(p.relative_to(root)) if p.is_relative_to(root) else str(p),
                    'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
                   for p in dict.fromkeys(used)]
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(out,indent=2,default=lambda x:x.item() if hasattr(x,'item') else str(x)),encoding='utf-8')
    print(json.dumps({k:out[k] for k in ('fold_summary','pooled_oof','paired_tests','calibration_recomputed','dap_generation','dataset_v3')},indent=2))
    print('Wrote',args.out)


if __name__=='__main__': main()
