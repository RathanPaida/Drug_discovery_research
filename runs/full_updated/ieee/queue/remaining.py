"""Stage 8, shortlist audit and timing. Run via worker.py."""
from worker import root,ie,base,repo,cfg,save,store,msg,progress
from pathlib import Path
import time,json,sys,os,subprocess,shutil
import numpy as np,pandas as pd
from turnover import limits,minimum
def table(path,g):
    tmp=path.with_suffix('.tmp')
    pd.DataFrame(g).to_csv(tmp,index=False)
    tmp.replace(path)
def ranked(g,maxk=5000):
    # Identical six objectives and reward tie-break as Stage 8.
    from tnk1.active_learning.acquisition import top_by_pareto
    data=np.c_[g.mu-g.sigma_epi,g.mu_sel-g.sigma_sel,g.adme,g.ad,g.sa,g.safety]
    if not len(g):return np.array([],int)
    assert np.isfinite(data).all()
    return top_by_pareto(data,min(maxk,len(g)),g.R.to_numpy())
def filter_pool(seed,folder):
    import torch
    from tnk1.context import Ctx
    from scripts.run_stage8_cycle import audit_training_rows
    from tnk1.baselines.models import TanimotoGP
    from tnk1.baselines.features import morgan_count
    torch.set_num_threads(3)
    ctx=Ctx(cfg,'v3','cuda')
    meta=json.loads((ctx.proc/'selected_bundle.json').read_text())
    t=audit_training_rows(ctx,meta)
    assert len(t)==95 and ctx.cfg['al']['audit_tol']==1.0
    al=ctx.cfg['al']
    del ctx
    path=folder/'agreed.parquet'
    if not path.exists():
        d=pd.read_parquet(folder/'scored.parquet')
        g=d[d.profile].reset_index(drop=True)
        del d
        gp=TanimotoGP(device='cuda').fit(morgan_count(t.smiles),t.pact.values)
        values=[]
        for start in range(0,len(g),2048):
            values.extend(gp.predict(morgan_count(g.smiles.iloc[start:start+2048])))
            progress(folder,'gp',len(values),len(g))
        g['mu_gp']=values
        assert np.isfinite(g.mu_gp).all()
        g=g[(g.mu-g.mu_gp).abs()<=al['audit_tol']].reset_index(drop=True)
        store(path,g)
    else:g=pd.read_parquet(path)
    msg('Pareto sort',len(g))
    order=ranked(g)
    g['rank']=0
    g.loc[order,'rank']=np.arange(1,len(order)+1)
    g['kept']=g['rank'].between(1,al['pareto_keep'])
    store(folder/'audit.parquet',g)
    chosen=g[g.kept].sort_values('rank')
    table(folder/'shortlist.csv',chosen)
    result=dict(seed=seed,agreement=len(g),shortlist=len(chosen),domain=int(chosen.in_domain.sum()),
        joint=int((chosen.in_domain&(chosen.mu_sel>0)).sum()),docking=False,routes=False)
    for f in ['sampling','standard','score']:result.update(json.loads((folder/(f+'.json')).read_text()))
    save(folder/'screen.json',result)
    msg(result)
def pool(seed,folder):
    g=pd.read_parquet(ie/'audit.parquet' if seed==42 else folder/'audit.parquet').reset_index(drop=True)
    g['joint']=g.in_domain&(g.mu_sel>0)
    assert g.kept.sum()==min(1500,len(g))
    return g
def counts(g,keep):
    return pd.DataFrame(dict(n=1,e=g.joint.astype(int),b=keep.astype(int),a=(keep&g.joint).astype(int),group=g.scaffold)).groupby('group',dropna=False)[['n','e','b','a']].sum().reset_index(drop=True)
def calc(rows,seed,k):
    arr=rows.to_numpy(int).tolist()
    original=int(rows.a.sum())
    for c in [1,2,3,5,8,9,10,25,50,100,150,200,250,275,500,1500,5000]:
        st=limits(arr,c)
        K,N,E,B,A,U=st
        assert K==k
        q=min(k,E)
        yield dict(seed=seed,k=k,cap=c,total_capacity=N,eligible_capacity=q if N>=k else None,
                   original_joint=original,retained=B,retained_joint=A,free_joint=U,cap_only=minimum(st,0),
                   keep_count=minimum(st,original),at_ceiling=minimum(st,q))
def audit(seed,folder):
    g=pool(seed,folder)
    rows=counts(g,g.kept)
    table(folder/'group_counts.csv',rows)
    tab=list(calc(rows,seed,int(g.kept.sum())))
    if seed==42:
        assert rows.sum().tolist()==[54755,78,1500,51]
        assert tab[1]['eligible_capacity']==28
    table(folder/'capacity.csv',tab)
    from tnk1.rl.reward import aggregate
    import yaml
    w=yaml.safe_load(Path(cfg).read_text())['rl']['weights_v2']
    def rank(drop):
        wt=w.copy()
        if drop:wt[drop]=0
        v=aggregate(g,wt,g.R>0,dict(safety=.1,sa=.05),components=list(wt))
        if not drop:assert np.allclose(v,g.R)
        return np.argsort(-v,kind='stable')[:1500]
    methods=[]
    for label,idx in [('Pareto',np.flatnonzero(g.kept)),('reward',rank(None)),('no_ad',rank('ad')),('no_sel',rank('sel')),('margin',np.argsort(-g.mu_sel.to_numpy(),kind='stable')[:1500])]:
        d=g.iloc[idx]
        methods.append(dict(seed=seed,rule=label,n=len(d),domain=d.in_domain.sum(),positive=(d.mu_sel>0).sum(),
            joint=d.joint.sum(),scaffolds=d.scaffold.nunique(),pool_n=len(g),pool_joint=g.joint.sum(),strict=(d.mu_sel>=1.5).sum()))
    table(folder/'methods.csv',methods)
    msg(methods[0])
def sizes(seed,folder):
    g=pool(seed,folder)
    if seed==42:
        ix=ranked(g)
        assert set(ix[:1500])==set(np.flatnonzero(g.kept))
    else:ix=g[g['rank']>0].sort_values('rank').index.to_numpy()
    records=[]
    for k in [50,100,250,500,1000,1500,2000,3000,5000]:
        if k>len(g):continue
        assert len(ix)>=k
        keep=np.zeros(len(g),bool)
        keep[ix[:k]]=True
        d=g[keep]
        for row in calc(counts(g,keep),seed,k):
            row.update(domain=d.in_domain.sum(),positive=(d.mu_sel>0).sum(),scaffolds=d.scaffold.nunique())
            records.append(row)
    assert len(records)>0
    table(folder/'sizes.csv',records)
    msg(seed,len(records),'size/cap cases')
def train(seed,folder):
    target=ie/f'seed_{seed}'
    meta=target/'meta.json'
    if meta.exists():
        m=json.loads(meta.read_text())
        if m.get('status') in ['complete','rejected'] and m.get('completed_steps')==1000:
            save(folder/'training.json',m)
            return
    if target.exists():
        backup=folder/('previous_'+str(time.time_ns()))
        shutil.copytree(target,backup)
    rc=subprocess.call([sys.executable,'-u',str(ie/'replicate.py'),str(seed)])
    m=json.loads(meta.read_text())
    assert m['seed']==seed and m.get('completed_steps')==1000 and m.get('status') in ('complete','rejected'),rc
    assert (target/m['checkpoint']).is_file()
    save(folder/'training.json',m)
    msg('Training result',seed,m['status'])
def execute(name,seed,folder):
    if name=='filter':filter_pool(seed,folder)
    elif name=='audit':audit(seed,folder)
    elif name=='train':train(seed,folder)
    elif name=='sizes':sizes(seed,folder)
    else:
        import experiments
        getattr(experiments,name)()
