"""Read-only cross-check of saved results. Writes aggregate verification only."""
from pathlib import Path
import json,hashlib
import pandas as pd,numpy as np
from rdkit import Chem,RDLogger
RDLogger.DisableLog('rdApp.*')
q=Path(__file__).resolve().parent
ie=q.parent
r=ie.parent/'retry_lr1e5/results'
status=json.loads((q/'status.json').read_text())
assert status['completed']==status['queue'] and not status['failures']
out={'stages':len(status['completed']),'retries':sum(json.loads(line)['state']=='retrying' for line in (q/'events.jsonl').read_text().splitlines())}
a=pd.read_csv(q/'training.csv')
assert len(a)==5 and (a.status=='complete').all() and (a.updates==1000).all()
for s in a.seed:
    p=r/'rl_min' if s==42 else ie/f'seed_{s}'
    meta=json.loads((p/'meta.json').read_text())
    assert hashlib.sha256((p/'agent.pt').read_bytes()).hexdigest()==meta['agent_sha256']
    assert len(pd.read_csv(p/'history.csv'))==1000
assert len(pd.read_csv(q/'runtime.csv'))==180 and len(pd.read_csv(q/'scaling.csv'))==40
assert len(pd.read_csv(q/'sizes.csv'))==459
assert len(pd.read_csv(q/'kinases.csv'))==160
for f in (q/'transfer').glob('*.csv'):
    t=pd.read_csv(f)
    assert len(t)==127 and t.inchikey_block1.is_unique and t.groupby('scaffold').fold.nunique().max()==1
assert len(list((q/'transfer').glob('*.csv')))==40
sets=[];short=[];joint=[]
for record in pd.read_csv(q/'screens.csv').itertuples():
    seed=record.seed
    p=r if seed==42 else q/str(seed)
    g=pd.read_csv(p/'draws.csv',keep_default_na=False)
    assert g.smiles.nunique()==len(g)==200000
    sets.append(set(g.smiles))
    d=pd.read_csv(p/'scored.csv',usecols=['mu_sel','profile','scorable','mu'])
    assert len(d)==record.scored and int(d.profile.sum())==record.profile
    assert np.isclose(d.loc[d.scorable,'mu_sel'].max(),record.best) and (d.mu_sel>=1.5).sum()==0
    t=pd.read_csv(p/('cycle_01/candidates_pre_docking.csv' if seed==42 else 'shortlist.csv'))
    assert len(t)==t.inchikey_block1.nunique()==1500
    m=t.in_domain & (t.mu_sel>0)
    assert m.sum()==record.joint
    short.append(set(t.inchikey_block1))
    joint.append(set(t.loc[m,'inchikey_block1']))
for label,x in [('raw_smiles',sets),('shortlist_connectivity',short),('joint_connectivity',joint)]:
    out[label]=dict(union=len(set.union(*x)),in_all=len(set.intersection(*x)),sum_counts=sum(map(len,x)))
print(out)
(q/'verification.json').write_text(json.dumps(out,indent=2))
