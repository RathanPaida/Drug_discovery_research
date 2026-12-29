from pathlib import Path
import os,sys
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parents[1]))
os.environ.update(TNK1_DESC_CACHE='0',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2')
from tnk1.baselines import features
import numpy as np
raw=features.rdkit_descriptors
pool=None
cache={}
def part(args):
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    return raw(*args)
def cached(smiles,n=200):
    keys=[(s,n) for s in smiles]
    missing=list(dict.fromkeys(k for k in keys if k not in cache))
    if missing:
        tasks=[([s for s,_ in missing[i:i+24]],n) for i in range(0,len(missing),24)]
        blocks=pool.map(part,tasks) if pool and len(tasks)>1 else map(part,tasks)
        cache.update(zip(missing,np.vstack(list(blocks))))
    result=np.stack([cache[k] for k in keys])
    if len(cache)>4096:cache.clear()
    return result
def enable():
    global pool
    from concurrent.futures import ProcessPoolExecutor
    pool=ProcessPoolExecutor(3)
    features.rdkit_descriptors=cached
if __name__=='__main__':
    import pandas as pd
    enable()
    s=pd.read_parquet('data/features/admet_7endpoints.parquet',columns=['canonical_smiles']).canonical_smiles.dropna().unique().tolist()
    for i in range(0,len(s),2000):
        cached(s[i:i+2000])
        print('ADMET descriptors',len(cache),'/',len(s),flush=True)
    np.savez(root/'processed'/'admet_raw.npz',smiles=np.array(s),x=cached(s))
    pool.shutdown()
