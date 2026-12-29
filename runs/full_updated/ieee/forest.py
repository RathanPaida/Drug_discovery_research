"""Isolate algorithmic randomness from changes of the outer scaffold partition."""
from pathlib import Path
import os,sys
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[2]))
from tnk1.baselines.features import morgan_count
from sklearn.ensemble import RandomForestRegressor
from scipy.stats import spearmanr
import numpy as np,pandas as pd
d=pd.read_csv(here.parents[1]/'local_gpu_20k/study/paired_oof.csv')
x=morgan_count(d.smiles)
rows=[]
for seed in [42,101,202,303,404,*range(501,516)]:
    groups=d.groupby('scaffold').size()
    rng=np.random.default_rng(seed)
    # Random tie ordering among same-sized groups, greedy balanced allocation
    labels={}
    load=np.zeros(5,int)
    for k in sorted(rng.permutation(groups.index),key=lambda k:-groups[k]):
        j=int(rng.choice(np.flatnonzero(load==load.min())))
        labels[k]=j
        load[j]+=groups[k]
    for setting,fold,rs in [('fixed',d.fold.values,seed),('regrouped',d.scaffold.map(labels).values,42)]:
        assert pd.DataFrame({'s':d.scaffold,'f':fold}).groupby('s').f.nunique().max()==1
        pred=np.empty(len(d))
        for k in np.unique(fold):
            test=fold==k
            pred[test]=RandomForestRegressor(n_estimators=500,max_features=.3,random_state=rs,n_jobs=1).fit(x[~test],d.y.values[~test]).predict(x[test])
        if setting=='fixed' and seed==42:assert np.allclose(pred,d.rf_fp)
        rows.append(dict(setting=setting,seed=seed,rmse=np.mean((d.y-pred)**2)**.5,rho=spearmanr(d.y,pred).statistic))
        pd.DataFrame(rows).to_csv(here/'forest.csv',index=False)
    print(seed,rows[-1])
print(pd.DataFrame(rows).groupby('setting').agg({'rmse':['min','median','max'],'rho':['min','median','max']}))
