"""Local CUDA development run. Invoke with python -u from the checkout."""
import os, sys, time, json
from pathlib import Path
root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parents[1]))
os.environ.update(TNK1_GRAPH_CACHE='20000', TNK1_DESC_CACHE='0')
start = time.monotonic()
def report(*items):
    print(time.strftime('%H:%M:%S'), round(time.monotonic()-start,1), *items, flush=True)

import numpy as np
import torch
from tnk1.baselines import features
from tnk1.models import pipeline
from scripts import run_stage4_uq as stage
from tnk1.zoo.deployment import load_scoring_stack
from tnk1.zoo.scoring import predict_panel, applicability_inputs
torch.set_num_threads(3)
report(torch.cuda.get_device_name(0))

# Cache only raw, label-independent RDKit results. Each fold fits its own scaler.
raw = features.rdkit_descriptors
cache = {}
def descriptors(smiles, n=200):
    keys = [(s,n) for s in smiles]
    missing = list(dict.fromkeys(k for k in keys if k not in cache))
    for i in range(0,len(missing),250):
        part = missing[i:i+250]
        cache.update(zip(part,raw([k[0] for k in part],n)))
        if i % 1000 == 0 or i+250 >= len(missing):
            report('raw descriptors',len(cache))
    return np.stack([cache[k] for k in keys])
features.rdkit_descriptors = descriptors
epochs = pipeline.run_epochs
def timed(model,tr,va,device,count,*args,**kw):
    report('training',len(tr),'rows',count,'epochs',next(model.parameters()).device)
    def progress(row):
        if len(tr)>500 or row['epoch']%10==0:
            report('epoch',row['epoch']+1,'loss',round(row['train_loss'],5))
    kw['log']=progress
    return epochs(model,tr,va,device,count,*args,**kw)
pipeline.run_epochs=timed
cfg = str(root/'config.yaml')
for step in ('train','oof','calibrate'):
    report('starting', step)
    stage.main([step,'--device','cuda','--version','v3','--config',cfg])
    report('finished',step)
c=stage.Ctx(cfg,'v3','cuda')
m,cal,ad=load_scoring_stack(c)
s=list(c.tnk1_rows(c.dev_keys,False).smiles[:12])
mu,d=predict_panel(m,s,[c.tnk1]+c.cfg['offtarget_panel'])
lo,hi=cal.interval(d['mu'],d['sigma_tot'])
dl,df=ad.distances(*applicability_inputs(s,m))
assert all(np.isfinite(a).all() for a in (mu,lo,hi,dl,df))
result=dict(development_only=True, device=torch.cuda.get_device_name(),rows=len(c.df),
            members=len(m.members),folds=len(c.splits['cv']),seconds=time.monotonic()-start,
            checked=len(s),finite=True)
(c.runs/'gpu_check.json').write_text(json.dumps(result,indent=2))
report('completed',result)
