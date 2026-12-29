"""Uncapped selected-critic evaluation for the frozen v3 split."""
import os,sys,time,json,subprocess,traceback
from pathlib import Path
r=Path(__file__).resolve().parent
base=r.parent
repo=base.parents[1]
sys.path.insert(0,str(base))
os.chdir(repo)
sys.path.insert(0,str(repo))
os.environ.update(OMP_NUM_THREADS='3',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='3',TNK1_DESC_CACHE='512')
proc=base/'processed'
out=r/'results'
cfg=str(r/'config.yaml')
def status(step,**extra):
    rec=dict(time=time.strftime('%Y-%m-%d %H:%M:%S'),stage=step,**extra)
    print(rec,flush=True)
    tmp=r/'status.tmp'
    tmp.write_text(json.dumps(rec,indent=2))
    tmp.replace(r/'status.json')
    with (r/'events.jsonl').open('a') as f:print(json.dumps(rec),file=f)
def run(stage):
    with (r/(stage+'.log')).open('a') as f:
        child=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),stage],stdout=f,stderr=subprocess.STDOUT)
        status(stage,pid=child.pid)
        if child.wait(): raise RuntimeError(stage+' failed, see '+stage+'.log')
def main():
    if not (proc/'selected_bundle.json').exists():
        if '--fit' in sys.argv:run('fit')
        else:
            status('fitting selected critic',dataset_rows=1103498)
            while not (proc/'selected_bundle.json').exists():
                time.sleep(20)
                if 'Traceback (most recent call last)' in (r/'export.log').read_text(errors='replace'):
                    raise RuntimeError('export failed, see export.log')
    run('validation')
    if not (out/'rl_min'/'agent.pt').exists():run('rl')
    run('screen')
    status('computational evaluation complete',routes=False,docked=False)
def execute(stage):
    if stage=='fit':
        from tnk1.context import Ctx
        from tnk1.zoo.production import save_bundle
        from tnk1.zoo.critic import ZooCritic
        noise=ZooCritic._estimate_noise
        def progress(self,*args,**kwargs):
            key=list(self.models_)[-1]
            print(time.ctime(),key,'fit complete, estimating noise',self.n_rows_[key],flush=True)
            result=noise(self,*args,**kwargs)
            print(time.ctime(),key,'finished',flush=True)
            return result
        ZooCritic._estimate_noise=progress
        print(save_bundle(Ctx(cfg,'v3','cpu'),'selected'))
        return
    import torch,numpy as np,pandas as pd
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    torch.set_num_threads(3)
    from tnk1.context import Ctx
    from tnk1.utils.common import sha256_file
    from rl_min.artifacts import verify_configured_prior
    from tnk1.rl.scorer import Scorer
    print(time.ctime(),torch.cuda.get_device_name())
    common=['--version','v3','--config',cfg,'--device','cuda']
    prior=proc/'rl_min'
    agent=out/'rl_min'
    if stage=='validation':
        from tnk1.zoo.scoring import predict_panel,applicability_inputs
        from scipy.stats import spearmanr
        c=Ctx(cfg,'v3','cuda')
        assert not c.subsampled and len(c.df)==1103498
        for f,h in json.loads((base/'reuse.json').read_text())['hashes'].items():
            assert sha256_file(base/f)==h
        verify_configured_prior(c.cfg)
        sc=Scorer.from_context(c)
        t=c.tnk1_rows(c.test_keys,False).copy().reset_index(drop=True)
        assert len(t)==45
        smiles=list(t.smiles)
        mu,d=predict_panel(sc.ens,smiles,[c.tnk1]+sc.off)
        assert np.isfinite(mu).all()
        t['pred']=d['mu']
        t['lower'],t['upper']=sc.cal.interval(d['mu'],d['sigma_tot'])
        t['in_domain']=sc.ad.in_domain(*applicability_inputs(smiles,sc.ens))
        assert np.isfinite(t[['pred','lower','upper']].values).all()
        t.to_csv(out/'historical_predictions.csv',index=False)
        rows=[]
        for name,g in [('all',t),*t.groupby('standard_type'),*t.groupby('in_domain')]:
            err=g.pred-g.pact
            rows.append(dict(group=str(name),n=len(g),rmse=np.mean(err**2)**.5,mae=err.abs().mean(),
                rho=spearmanr(g.pred,g.pact).statistic if len(g)>1 else None,
                coverage=g.pact.between(g.lower,g.upper).mean(),width=(g.upper-g.lower).mean()))
        pd.DataFrame(rows).to_csv(out/'historical_metrics.csv',index=False)
        (out/'panel_counts.json').write_text(json.dumps(sc.ens.neural.n_rows_,indent=2))
        print(rows,sc.ens.neural.n_rows_)
        return
    import local_features as lf
    lf.enable()
    try:
        if stage=='rl':
            from rl_min.run_rl import main as train
            code=train(common+['--prior',str(prior/'prior.pt'),'--vocab',str(prior/'vocab.txt'),'--scorer','pipeline','--out',str(agent),'--algo','dap','--seed','42'])
            if code:raise SystemExit(code)
            return
        from scripts import run_stage8_cycle as cycle
        from tnk1.rl.reward import tpp_select
        original=Scorer.score
        sample=cycle.pool_from_agent
        collect=cycle.collect_unique
        raw_count=0
        def extended(sample_fn,n,max_rounds):
            def counted():
                nonlocal raw_count
                batch=sample_fn()
                raw_count+=len(batch)
                return batch
            return collect(counted,n,max_rounds=4*max_rounds)
        cycle.collect_unique=extended
        def draw(*a,**kw):
            pool=sample(*a,**kw)
            pool.to_csv(out/'draws.csv',index=False,header=['smiles'])
            (out/'sampling.json').write_text(json.dumps(dict(raw_draws=raw_count,unique_smiles=len(pool),attempt_budget_multiplier=4)))
            print(time.ctime(),'raw draws',raw_count,'unique SMILES',len(pool),flush=True)
            return pool
        cycle.pool_from_agent=draw
        dest=out/'scored.partial.csv'
        written=0
        def scored(self,smiles,advance=True):
            nonlocal written
            z=original(self,smiles,advance)
            if not advance and len(smiles)<=512 and recording[0]:
                f=pd.DataFrame({'smiles':smiles,**z})
                f['lower'],f['upper']=self.cal.interval(f.mu,np.hypot(f.sigma_epi,f.sigma_ale))
                f['in_domain']=(f.d_lat<=self.ad.d_thr_lat)&(f.d_fp<=self.ad.d_thr_fp)
                f['profile']=tpp_select(f,self.cfg['tpp'])[0]&(f.R>0)
                f['activity_margin']=f.scorable&(f.mu>=6)&(f.mu_sel>=1.5)
                f.to_csv(dest,index=False,mode='a' if written else 'w',header=not written)
                written+=len(f)
                print(time.ctime(),'scored',written)
            return z
        recording=[False]
        standardize=cycle._standardize_pool
        def standard(*a,**kw):
            res=standardize(*a,**kw)
            recording[0]=True
            return res
        cycle._standardize_pool=standard
        Scorer.score=scored
        sys.argv=['stage8','prepare','--cycle','1','--skip-retro','--std-jobs','3','--sample-batch','512','--agent',str(agent/'agent.pt'),'--vocab',str(prior/'vocab.txt')]+common
        cycle.main()
        assert written>0
        f=pd.read_csv(dest,usecols=['profile','activity_margin','in_domain','mu_sel','scorable'])
        stats=dict(draws=raw_count,unique_smiles=200000,scored=written,profile=int(f.profile.sum()),activity_margin=int(f.activity_margin.sum()),
                   in_domain_profile_activity_margin=int((f.profile&f.activity_margin&f.in_domain).sum()),
                   best_margin=float(f.loc[f.scorable,'mu_sel'].max()),routes_checked=False,docking_checked=False)
        dest.replace(out/'scored.csv')
        (out/'summary.json').write_text(json.dumps(stats,indent=2,allow_nan=False))
        metrics=pd.read_csv(out/'historical_metrics.csv')
        meta=json.loads((proc/'selected_bundle.json').read_text())
        training=json.loads((agent/'meta.json').read_text())
        lines=['# Updated TNK1 computational evaluation','',
               'One unparseable Q05397 off-target record was excluded from panel training. The frozen dataset and TNK1 labels are unchanged.','',
               'The frozen v3 table contains 1,103,498 measurements. The selected critic uses eligible target and panel rows after scaffold exclusions. The molecular prior and seven ADMET models were reused. No neural transfer retraining was performed.','',
               f"Dataset SHA-256 `{meta['dataset_sha256']}`  ",
               f"Calibration observations {meta['calibration_n']}  ",
               f"RL updates {training['completed_steps']}  ",
               f"Raw draws {stats['draws']:,}  ",
               f"Unique SMILES before standardization {stats['unique_smiles']:,}  ",
               f"Distinct structures scored after measured-key exclusion {written:,}  ",
               f"Profile and positive reward {stats['profile']:,}  ",
               f"Predicted activity ≥6 and margin ≥1.5 {stats['activity_margin']:,}  ",
               f"Also within domain and passing profile {stats['in_domain_profile_activity_margin']:,}  ",
               f"Best predicted margin {stats['best_margin']:.3f}",'',
               '## Previously inspected historical test','',
               '| Group | n | RMSE | MAE | Spearman | Interval coverage |',
               '|---|---:|---:|---:|---:|---:|']
        for row in metrics.itertuples():
            lines.append(f'| {row.group} | {row.n} | {row.rmse:.3f} | {row.mae:.3f} | {row.rho:.3f} | {row.coverage:.1%} |')
        lines+=['','True and False designate applicability domain membership. Activity is pooled pActivity. The historical evaluation is retrospective. The independent nested development estimates are recorded separately in ../../results/stage4b_stack.json when completed.','',
                'Scored structures are computational hypotheses. No route checks, docking, external novelty searches or assays were performed on this pool.']
        (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    finally:
        lf.pool.shutdown()
if __name__=='__main__':
    if len(sys.argv)>1 and not sys.argv[1].startswith('--'):execute(sys.argv[1])
    else:
        try:main()
        except BaseException as ex:
            status('failed',error=str(ex))
            raise
