"""Full-data, synthetic and predictive sensitivity checks. All timing is wall time."""
from worker import root,ie,base,repo,cfg,save,msg
from remaining import table
import json,time,sys,os,platform
from pathlib import Path
import pandas as pd,numpy as np
from turnover import limits,minimum
from scipy.optimize import Bounds,LinearConstraint,milp
from scipy.sparse import csr_matrix,vstack
from time import perf_counter_ns as now
def solver(d,cap,q):
    n,e,b,a=d.T
    up=np.column_stack((a,b-a,e-a,n-b-e+a)).ravel()
    ix=np.flatnonzero(up)
    obj=(ix%4>=2).astype(float)
    elig=(ix%2==0).astype(float)
    memberships=csr_matrix((np.ones(len(ix)),(ix//4,np.arange(len(ix)))),shape=(len(n),len(ix)))
    matrix=vstack([memberships,csr_matrix(np.ones((1,len(ix)))),csr_matrix(elig[None,:])])
    k=int(b.sum())
    constraint=LinearConstraint(matrix,np.r_[np.zeros(len(n)),k,q],np.r_[np.full(len(n),cap),k,k])
    fitted=milp(obj,integrality=1,bounds=Bounds(0,up[ix]),constraints=constraint,options={'mip_rel_gap':0.0,'time_limit':90})
    if fitted.status==2:return None
    if fitted.status!=0:raise RuntimeError(fitted.message)
    return int(round(fitted.fun))
def bench(data,cap,q):
    # Shared input: four counts per group, before either method's preprocessing.
    tic=now()
    z=limits(data.tolist(),cap)
    result=minimum(z,q)
    t1=now()-tic
    tic=now()
    for _ in range(1000):minimum(z,q)
    cached=(now()-tic)/1000
    tic=now()
    other=solver(data,cap,q)
    t2=now()-tic
    assert result==other,(result,other,cap,q)
    return dict(groups=len(data),n=int(data[:,0].sum()),cap=cap,quota=q,feasible=result is not None,solution=result,
        formula_ms=t1/1e6,cached_us=cached/1e3,milp_ms=t2/1e6,ratio=t2/t1)
def warm():
    import scipy
    save(root/'environment.json',dict(platform=platform.platform(),processor=platform.processor(),python=sys.version,
        numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__,timer='perf_counter_ns',logical_cpus=os.cpu_count()))
    bench(np.array([[3,2,1,0],[2,1,1,1]]),1,1)
def runtime():
    warm()
    out=root/'runtime.csv'
    rows=[]
    for seed in [42,101,202]:
        path=root/str(seed)/'group_counts.csv'
        if not path.exists():continue
        d=pd.read_csv(path).to_numpy(int)
        for c in [2,10,50,1500]:
            k,N,E,B,A,U=limits(d.tolist(),c)
            for label,q in [('original',int(d[:,3].sum())),('maximum',min(E,k)),('over',min(E,k)+1)]:
                for rep in range(5):
                    rows.append(dict(seed=seed,rep=rep,case=label,**bench(d,c,q)))
                table(out,rows)
            msg('benchmark',seed,c,len(rows))
    assert len(rows)>0
    table(root/'runtime_medians.csv',pd.DataFrame(rows).groupby(['seed','cap','case'],as_index=False)[['formula_ms','milp_ms','cached_us','ratio']].median())
def scaling():
    warm()
    rows=[]
    for n in [1000,10000,100000,1000000]:
        for distribution in ['uniform','skew']:
            for rep in range(5):
                rng=np.random.default_rng(7900+rep)
                m=n//25
                k=n//40
                tic=now()
                group=rng.integers(m,size=n) if distribution=='uniform' else np.minimum((m*rng.random(n)**3).astype(int),m-1)
                eligible=rng.random(n)<.015
                keep=np.zeros(n,bool)
                keep[rng.choice(n,k,replace=False)]=True
                tic2=now()
                d=np.column_stack([np.bincount(group[x],minlength=m) for x in [slice(None),eligible,keep,eligible&keep]])
                d=d[d[:,0]>0]
                tic3=now()
                E=limits(d.tolist(),5)[2]
                query=min(k,int(.8*E))
                rows.append(dict(rep=rep,distribution=distribution,created_ms=(tic2-tic)/1e6,
                    grouping_ms=(tic3-tic2)/1e6,**bench(d,5,query)))
                table(root/'scaling.csv',rows)
            msg('synthetic',n,distribution,rows[-1])
    table(root/'scaling_medians.csv',pd.DataFrame(rows).groupby(['n','distribution'],as_index=False)[['grouping_ms','formula_ms','milp_ms','cached_us','ratio']].median())
def kinases():
    from rdkit import Chem,RDLogger
    from tnk1.baselines.features import morgan_count
    from tnk1.baselines.models import KNNTanimoto
    from sklearn.model_selection import GroupKFold
    from sklearn.ensemble import RandomForestRegressor,ExtraTreesRegressor
    from scipy.stats import spearmanr
    import yaml
    RDLogger.DisableLog('rdApp.*')
    conf=yaml.safe_load(Path(cfg).read_text())
    labels={v:k for k,v in conf['targets']['focus_kinases'].items()}
    labels[conf['targets']['tnk2']]='TNK2'
    split=json.loads((base/'processed/splits_v3.json').read_text())
    blocked=set(split['test_keys'])
    path=base/'processed/kinome_long_v3.parquet'
    exclude=pd.read_parquet(path,columns=['scaffold','inchikey_block1'],filters=[('uniprot_id','=','Q13470')])
    forbidden=set(exclude[exclude.inchikey_block1.isin(blocked)].scaffold)
    dest=root/'transfer'
    dest.mkdir(exist_ok=True)
    allrows=[]
    for uid in conf['offtarget_panel']:
        name=labels[uid]
        d=pd.read_parquet(path,columns=['inchikey_block1','scaffold','smiles','pact'],filters=[('uniprot_id','=',uid),('standard_type','=','IC50'),('censored','=',0)])
        d=d[~d.inchikey_block1.isin(blocked)&~d.scaffold.isin(forbidden)].dropna().drop_duplicates('inchikey_block1')
        for seed in [42,101,202,303,404]:
            f=dest/f'{name}_{seed}.csv'
            if not f.exists():
                # First 127 valid entries of a permuted exact IC50 dataset.
                selected=[]
                for index,smiles in d.sample(frac=1,random_state=seed).smiles.items():
                    if Chem.MolFromSmiles(smiles) is not None:selected.append(index)
                    if len(selected)==127:break
                g=d.loc[selected].reset_index(drop=True)
                assert len(g)==127 and g.scaffold.nunique()>=5
                x=morgan_count(g.smiles)
                for i,(tr,va) in enumerate(GroupKFold(5).split(x,groups=g.scaffold)):
                    assert not set(g.scaffold.iloc[tr])&set(g.scaffold.iloc[va])
                    g.loc[va,'fold']=i
                    for model,est in [('rf',RandomForestRegressor(n_estimators=500,max_features=.3,n_jobs=3,random_state=seed)),
                                      ('et',ExtraTreesRegressor(n_estimators=500,max_features=.3,n_jobs=3,random_state=seed)),
                                      ('knn',KNNTanimoto()),('mean',None)]:
                        pred=est.fit(x[tr],g.pact.values[tr]).predict(x[va]) if est is not None else g.pact.values[tr].mean()
                        g.loc[va,model]=pred
                table(f,g)
            g=pd.read_csv(f)
            for model in ['rf','et','knn','mean']:
                err=g.pact-g[model]
                assert np.isfinite(err).all()
                allrows.append(dict(kinase=name,uid=uid,seed=seed,model=model,n=len(g),scaffolds=g.scaffold.nunique(),
                    rmse=np.mean(err**2)**.5,mae=err.abs().mean(),spearman=spearmanr(g.pact,g[model]).statistic))
            table(root/'kinases.csv',allrows)
            msg(name,seed,len(allrows))
    table(root/'kinase_medians.csv',pd.DataFrame(allrows).groupby(['kinase','model'],as_index=False)[['rmse','mae','spearman']].median())
def summary():
    from supervisor import tasks
    failed=[task for task in tasks if task!='summary' and not (root/'done'/(task+'.json')).exists()]
    data=[]
    refs=base/'retry_lr1e5/results'
    prior=json.loads((refs/'summary.json').read_text())
    for s in [42,101,202]:
        f=root/str(s)/'screen.json'
        if s==42:data.append(dict(seed=42,unique_smiles=prior['unique_smiles'],scored=prior['scored'],profile=prior['profile'],
                        agreement=54755,shortlist=1500,domain=116,joint=51,best=prior['best_margin'],absolute=prior['activity_margin']))
        elif f.exists():data.append(json.loads(f.read_text()))
    cols=['seed','unique_smiles','scored','profile','agreement','shortlist','domain','joint','best','absolute']
    table(root/'screens.csv',pd.DataFrame(data)[cols])
    training=[]
    for s in [42,101,202,303,404]:
        path=(refs/'rl_min' if s==42 else ie/f'seed_{s}')/'meta.json'
        if not path.exists():continue
        m=json.loads(path.read_text())
        if 'agent_evaluation' in m:
            training.append(dict(seed=s,status=m['status'],updates=m['completed_steps'],reward=m['agent_evaluation']['score_mean'],uniqueness=m['degeneracy']['tail']['uniqueness'],scaffold_ratio=m['degeneracy']['tail']['scaffold_frac']))
    table(root/'training.csv',training)
    for file in ['methods','capacity','sizes']:
        records=[pd.read_csv(root/str(seed)/(file+'.csv')) for seed in [42,101,202] if (root/str(seed)/(file+'.csv')).exists()]
        if records:table(root/(file+'.csv'),pd.concat(records,ignore_index=True))
    lines=['# Sequential evaluation','',('Outstanding tasks: '+', '.join(failed)) if failed else 'All scheduled tasks finished.','',
       'Joint is the exploratory in-domain and positive margin count in the 1,500-member shortlist. Absolute counts all scored structures with predicted activity at least 6 and margin at least 1.5. The three screens share the same target predictor and sampling seed. Each agent uses its own prior-based reward centers. No routes, docking or assays were performed.','']
    for title,file in [('Full screens','screens'),('Policy evaluations','training'),('Ranking methods','methods'),('Timing medians','runtime_medians'),('Synthetic scaling medians','scaling_medians'),('Five-fold IC50 benchmark medians','kinase_medians')]:
        path=root/(file+'.csv')
        if path.exists():
            t=pd.read_csv(path).round(5)
            lines.extend(['## '+title,'','| '+' | '.join(t.columns)+' |','|'+'---|'*len(t.columns)])
            lines.extend('| '+' | '.join(map(str,v))+' |' for v in t.itertuples(index=False,name=None))
            lines.append('')
    lines+=['Times compare one formula computation and one integer program including setup from the same counts. Cached queries reuse the precomputed summary. The extra kinase tests are separate supervised models on 127 exact IC50 records per task and seed. They do not establish generalization of the generator.','See sizes.csv and capacity.csv for all caps and list sizes. Blank turnover values indicate infeasible queries.']
    (root/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    msg('Outstanding tasks',failed)
