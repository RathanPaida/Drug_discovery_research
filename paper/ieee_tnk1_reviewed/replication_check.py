"""Check the extension and reproduce the replication figure from grouped counts."""
from pathlib import Path
import pandas as pd,numpy as np
from turnover import limits,minimum
from matplotlib import pyplot as plt
p=Path(__file__).resolve().parent
r=p/'replication'
def read(n):return pd.read_csv(r/(n+'.csv'))
assert len(read('training').query('status=="complete" and updates==1000'))==5
assert len(read('screens'))==3 and read('screens').absolute.sum()==0
v=read('runtime')
z=read('scaling')
assert len(v)==180 and len(z)==40 and len(read('kinases'))==160
d=read('sizes')
assert len(d)==459
for s in [42,101,202]:
    g=read('groups_'+str(s)).values.tolist()
    for c,t in v[v.seed==s].groupby('cap'):
        stat=limits(g,int(c))
        for x in t.itertuples():
            assert minimum(stat,x.quota)==(int(x.solution) if x.feasible else None)
    assert d[(d.seed==s)&(d.k.isin([1000,1500]))].original_joint.nunique()==1
print('Runtime medians',v[['formula_ms','milp_ms','ratio']].median())
print('All extended checks passed')
plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
f,(a,b)=plt.subplots(1,2,figsize=(7.04,2.43),layout='constrained')
for s,c,m in zip([42,101,202],['#007569','#243B64','#AA4323'],['o','s','^']):
    x=d[(d.seed==s)&(d.cap==2)].sort_values('k')
    a.plot(x.k,x.original_joint,marker=m,color=c,ms=3.5,lw=1.2,label=str(s))
a.set(xscale='log',xlabel='List size',ylabel='Joint count')
a.set_xticks([50,100,250,500,1000,2000,5000],['50','100','250','500','1k','2k','5k'])
a.legend(frameon=False,fontsize=7)
for g,ds in [('uniform','-'),('skew','--')]:
    t=z[z.distribution==g].groupby('n')[['formula_ms','milp_ms']].median()
    for label,k,c,m in [('Formula','formula_ms','#007569','o'),('MILP','milp_ms','#AA4323','s')]:
        b.loglog(t.index,t[k],label=label+', '+g,linestyle=ds,marker=m,color=c,lw=1.2,ms=3)
b.set(xlabel='Population size',ylabel='Elapsed time (ms)')
b.legend(frameon=False,fontsize=6.8)
for ax in (a,b):ax.grid(axis='y',alpha=.2)
f.savefig(p/'figures/replication.pdf',bbox_inches='tight')
