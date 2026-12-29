"""Verify headline comparisons using only the aggregate tables in this ZIP."""
import numpy as np
import pandas as pd
from pathlib import Path
folder=Path(__file__).resolve().parent/'tables'
v=pd.read_csv(folder/'scaffold_errors.csv').values
assert v.shape==(79,3) and v[:,2].sum()==127
s,f,n=v[np.random.default_rng(42).integers(len(v),size=(5000,len(v)))].sum(1).T
a=np.sqrt(s/n)
b=np.sqrt(f/n)
print('Fixed-prediction scaffold bootstrap intervals')
print('Selected procedure',np.quantile(a,[.025,.975]))
print('Selected minus fixed RF',np.quantile(a-b,[.025,.975]))
d=pd.read_csv(folder/'screen.csv').set_index('group')
fraction=d.inside/d.n
print('Within domain',fraction)
print('Relative enrichment',fraction.Pareto/fraction.Scored)
print('Positive and inside',d.inside_positive.Pareto/d.n.Pareto)
assert d.positive.Pareto-d.inside_positive.Pareto==845
assert d.maximum.max()<1.5
