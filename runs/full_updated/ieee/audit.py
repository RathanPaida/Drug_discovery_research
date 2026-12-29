"""Post hoc audit. Read saved scores without training a new policy."""
import sys,os,json
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[2]))
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import pandas as pd,numpy as np
from turnover import limits,minimum
from tnk1.zoo.features import featurize_or_raise,dense_columns
from tnk1.baselines.features import DescriptorScaler,morgan_count
from tnk1.uq.applicability import ApplicabilityDomain
from tnk1.rl.reward import aggregate
import yaml
g=pd.read_parquet(here/'audit.parquet').reset_index(drop=True)
r=here.parent/'retry_lr1e5'
p=here.parent/'processed'
cfg=yaml.safe_load((r/'config.yaml').read_text())
meta=json.loads((p/'selected_bundle.json').read_text())
t=pd.read_parquet(p/'kinome_long_v3.parquet',columns=['uniprot_id','pact','inchikey_block1','censored','smiles'],filters=[('uniprot_id','=','Q13470')])
t=t[t.inchikey_block1.isin(meta['train_keys'])&t.censored.eq(0)]
rep='ecfp4_desc200'
x=featurize_or_raise(rep,t.smiles.tolist())
ix=dense_columns(rep)
x[:,ix]=DescriptorScaler().fit(x[:,ix]).transform(x[:,ix])
fp=morgan_count(t.smiles)
g['positive']=g.mu_sel>0
dom=[]
for pct in [90,95,97.5,99]:
    ad=ApplicabilityDomain(5,pct).fit(x,fp)
    L=g.d_lat<=ad.d_thr_lat
    F=g.d_fp<=ad.d_thr_fp
    if pct==95:assert (g.in_domain==(L&F)).all()
    for kind,mask in [('target',L),('fingerprint',F),('both',L&F)]:
        dom.append(dict(percentile=pct,rule=kind,lat=ad.d_thr_lat,fp=ad.d_thr_fp,pool=mask.sum(),pool_joint=(mask&g.positive).sum(),kept=(mask&g.kept).sum(),kept_joint=(mask&g.kept&g.positive).sum()))
pd.DataFrame(dom).to_csv(here/'domains.csv',index=False)
print(pd.DataFrame(dom).to_string(index=False))
g['joint']=g.in_domain&g.positive
g['joint_kept']=g.joint&g.kept
g['one']=1
rows=g.groupby('scaffold')[['one','joint','kept','joint_kept']].sum().astype(int)
rows.to_csv(here/'group_counts.csv',index=False)
k=int(g.kept.sum())
records=[]
for c in [1,2,3,5,10,25,50,100,150,200,250,275,500,1500]:
    stats=limits(rows.values.tolist(),c)
    K,N,E,B,A,U=stats
    records.append([c,N,E,B,A,U,minimum(stats,0),minimum(stats,51),minimum(stats,E)])
cap=pd.DataFrame(records,columns=['cap','capacity','joint_ceiling','retained','retained_joint','free_joint','minimum','keeping51','at_ceiling'])
cap.to_csv(here/'capacity.csv',index=False)
print(cap.to_string(index=False))
weights=cfg['rl']['weights_v2']
def rank(drop):
    w=weights.copy()
    if drop:w[drop]=0
    v=aggregate(g,w,g.R>0,cfg['rl']['veto'],components=list(w))
    if not drop:assert np.allclose(v,g.R)
    return np.argsort(-v,kind='stable')[:k]
summ=[]
def summary(name,idx):
    d=g.iloc[idx]
    return dict(method=name,domain=int(d.in_domain.sum()),positive=int(d.positive.sum()),joint=int(d.joint.sum()),scaffolds=d.scaffold.nunique(),largest=d.scaffold.value_counts().max(),overlap=int(d.kept.sum()),median_margin=d.mu_sel.median(),reward=d.R.mean())
for label,idx in [('Pareto',np.flatnonzero(g.kept)),('reward',rank(None)),('no_ad',rank('ad')),('no_sel',rank('sel')),('margin',np.argsort(-g.mu_sel.to_numpy(),kind='stable')[:k])]:
    summ.append(summary(label,idx))
pd.DataFrame(summ).to_csv(here/'methods.csv',index=False)
print(pd.DataFrame(summ).to_string(index=False))
# Independent draws from the fixed post-GP pool. These are not training replicates.
rng=np.random.default_rng(847)
v=g[['in_domain','positive','joint']].to_numpy(dtype=int)
sim=np.array([v[rng.choice(len(g),k,replace=False)].sum(axis=0) for _ in range(10000)])
print('random',v.mean(axis=0)*k,np.quantile(sim,[.025,.975],axis=0))
np.savetxt(here/'random.csv',sim,fmt='%d',delimiter=',',header='domain,positive,joint',comments='')
print('pool scaffold count',len(rows),'GP audit size',len(g))
print('intersection profile vs Pareto',g.groupby(['kept','joint']).size())
