"""Build strictly scaffold-separated retrospective scoring folds."""
from pathlib import Path
import os,json,hashlib
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.ML.Cluster import Butina
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
P=json.loads((HERE/'protocol.json').read_text())
OUT=ROOT/'runs'/'shortlist_lab'
DATA=ROOT/'runs/full_updated/processed/kinome_long_v3.parquet'

def save(df,path):
    tmp=path.with_suffix('.tmp')
    df.to_parquet(tmp,index=False)
    os.replace(tmp,path)

def split(d,seed):
    rng=np.random.default_rng(seed)
    counts=d.scaffold.value_counts().sort_index()
    ids=rng.permutation(counts.index)
    selected=ids[:np.searchsorted(counts.loc[ids].cumsum(),P['pool'])+1]
    mask=d.scaffold.isin(selected)
    train=rng.permutation(np.flatnonzero(~mask))[:P['train_limit']]
    test=rng.permutation(np.flatnonzero(mask))[:P['pool']]
    assert len(test)==P['pool'] and len(train)>0
    assert not set(d.scaffold.iloc[train])&set(d.scaffold.iloc[test])
    assert not set(d.inchikey_block1.iloc[train])&set(d.inchikey_block1.iloc[test])
    return train,test

def cluster(fps):
    distances=np.concatenate([1-np.array(DataStructs.BulkTanimotoSimilarity(fps[i],fps[:i])) for i in range(1,len(fps))])
    groups=Butina.ClusterData(distances,len(fps),1-P['butina_similarity'],isDistData=True,reordering=True)
    labels=np.full(len(fps),-1)
    for j,g in enumerate(groups):labels[list(g)]=j
    assert (labels>=0).all()
    return labels

def prepare(uid,d):
    d=d.reset_index(drop=True)
    gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=P['bits'])
    fp=[gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in d.smiles]
    X=np.array(fp,dtype=np.uint8)
    d['generic']=[Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(Chem.MolFromSmiles(s))) for s in d.scaffold]
    y=(d.pact>=P['threshold']).astype(int).values
    rows=[]
    for seed in P['seeds']:
        tr,te=split(d,seed)
        if len(set(y[tr]))!=2:raise ValueError((uid,seed,'single training class'))
        t=d.iloc[te].copy()
        t['seed']=seed
        t['train_n']=len(tr)
        t['train_active']=int(y[tr].sum())
        t['train_hash']=hashlib.sha256('|'.join(d.inchikey_block1.iloc[tr]).encode()).hexdigest()
        for name,cls in [('rf',RandomForestClassifier),('extra',ExtraTreesClassifier)]:
            model=cls(n_estimators=P['trees'],min_samples_leaf=2,random_state=seed,n_jobs=1)
            t[name]=model.fit(X[tr],y[tr]).predict_proba(X[te])[:,1]
        train=[fp[i] for i in tr]
        t['nearest']=[y[tr[np.argsort(-np.asarray(DataStructs.BulkTanimotoSimilarity(fp[i],train)),kind='stable')[:5]]].mean() for i in te]
        t['butina']=cluster([fp[i] for i in te])
        t['active']=y[te]
        rows.append(t)
    return pd.concat(rows)

def main():
    import concurrent.futures
    path=OUT/'folds'
    path.mkdir(parents=True,exist_ok=True)
    fields=['standard_type','censored','pact','scaffold','uniprot_id','inchikey_block1','smiles']
    raw=pd.read_parquet(DATA,columns=fields)
    d=raw[(raw.standard_type=='IC50')&(raw.censored==0)].dropna()
    d=d[d.scaffold.str.len()>0]
    d=d.groupby(['uniprot_id','inchikey_block1'],as_index=False).agg(scaffold=('scaffold','first'),pact=('pact','median'),smiles=('smiles','first'),variants=('scaffold','nunique'))
    d=d[d.variants==1]
    q=d.assign(pos=d.pact>=P['threshold'],neg=d.pact<P['threshold']).groupby('uniprot_id').agg(n=('pact','size'),groups=('scaffold','nunique'),pos=('pos','sum'),neg=('neg','sum'))
    ok=q[(q.n>=P['min_pairs'])&(q.groups>=P['min_scaffolds'])&(q[['pos','neg']].min(axis=1)>=P['min_class'])]
    chosen=np.random.default_rng(P['target_seed']).choice(ok.index,P['targets'],replace=False).tolist()
    manifest=dict(protocol=P,targets=chosen,eligible_targets=len(ok),data_hash=hashlib.sha256(DATA.read_bytes()).hexdigest(),source_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    stamp=OUT/'manifest.json'
    if stamp.exists() and json.loads(stamp.read_text())!=manifest:raise ValueError('Use a fresh run folder for changed inputs')
    stamp.write_text(json.dumps(manifest,indent=2))
    with concurrent.futures.ProcessPoolExecutor(4) as pool:
        jobs={pool.submit(prepare,u,d[d.uniprot_id==u]):u for u in chosen if not (path/(u+'.parquet')).exists()}
        for job in concurrent.futures.as_completed(jobs):
            uid=jobs[job]
            save(job.result(),path/(uid+'.parquet'))
            print(uid,len(list(path.glob('*.parquet'))),flush=True)
if __name__=='__main__':main()
