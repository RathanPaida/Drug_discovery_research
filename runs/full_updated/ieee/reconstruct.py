from pathlib import Path
import json,os,sys,time
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2')
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[2]))
import numpy as np,pandas as pd
from rdkit import Chem,RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from tnk1.baselines.features import morgan_count
from tnk1.baselines.models import TanimotoGP
import torch
torch.set_num_threads(2)
RDLogger.DisableLog('rdApp.*')
r=here.parent/'retry_lr1e5/results'
p=here.parent/'processed'
meta=json.loads((p/'selected_bundle.json').read_text())
t=pd.read_parquet(p/'kinome_long_v3.parquet',columns=['uniprot_id','pact','inchikey_block1','censored','smiles'],filters=[('uniprot_id','=','Q13470')])
t=t[t.inchikey_block1.isin(meta['train_keys'])&t.censored.eq(0)]
assert len(t)==95
print(time.ctime(),'GP fit',flush=True)
gp=TanimotoGP(device='cpu').fit(morgan_count(t.smiles),t.pact.values)
a=pd.read_csv(r/'cycle_01/candidates_pre_docking.csv').set_index('smiles')
data=pd.concat([x[x.profile] for x in pd.read_csv(r/'scored.csv',chunksize=8192)],ignore_index=True)
assert len(data)==54765
pred=[]
for i in range(0,len(data),1024):
    pred.extend(gp.predict(morgan_count(data.smiles[i:i+1024])))
    if i%8192==0:print(time.ctime(),'predicted',len(pred))
data['gp']=pred
data['kept']=data.smiles.isin(a.index)
err=(data.set_index('smiles').loc[a.index,'gp']-a.mu_gp).abs().max()
g=data[(data.mu-data.gp).abs()<=1].copy()
print('reconstructed',len(g),'retained overlap',g.kept.sum(),'GP max error shortlist',err,flush=True)
assert len(g)==54755 and g.kept.sum()==1500 and err<.002
def scaffold(s):
    m=Chem.MolFromSmiles(s)
    return Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m),isomericSmiles=False) or Chem.MolToInchiKey(m)[:14]
g['scaffold']=g.smiles.map(scaffold)
assert (g.set_index('smiles').loc[a.index,'scaffold']==a.scaffold).all()
g.to_parquet(here/'audit.parquet',index=False)
print('done',time.ctime())
