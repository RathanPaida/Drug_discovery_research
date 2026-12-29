from pathlib import Path
import numpy as np
import pandas as pd
from turnover import limits, minimum
p=Path(__file__).resolve().parent/'tables'
rows=pd.read_csv(p/'group_counts.csv').values.tolist()
assert np.sum(rows,axis=0).tolist()==[54755,78,1500,51]
assert limits(rows,8)[2]==50 and limits(rows,9)[2]==52
for x in pd.read_csv(p/'capacity.csv').itertuples():
    v=limits(rows,x.cap)
    assert v[1:]==(x.capacity,x.joint_ceiling,x.retained,x.retained_joint,x.free_joint)
    assert minimum(v,0)==x.minimum and minimum(v,x.joint_ceiling)==x.at_ceiling
    assert minimum(v,51)==(None if pd.isna(x.keeping51) else x.keeping51)
c=pd.read_csv(p/'controls.csv')
assert len(c)==9 and (c.draws==2048).all() and not c.strict.any()
a=c.groupby('arm').sum(numeric_only=True)
assert a.profile.tolist()==[1634,296,330] and a.positive_supported.sum()==25
assert a.distinct.tolist()==[3111,6110,5793]
r=pd.read_csv(p/'replications.csv')
assert r.seed.tolist()==[42,101,202] and (r.status=='complete').all() and (r.updates==1000).all()
assert pd.read_csv(p/'methods.csv').joint.tolist()==[51,74,0,46,5]
assert np.quantile(pd.read_csv(p/'random.csv').joint,[.025,.975]).tolist()==[0,5]
f=pd.read_csv(p/'forest.csv')
assert f.groupby('setting').seed.nunique().tolist()==[20,20]
print(f.groupby('setting').rmse.agg(['min','median','max']))
print('All summary checks passed')
