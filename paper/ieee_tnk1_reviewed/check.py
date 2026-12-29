"""Cross-check exact counts with integer optimization on the full pool."""
from pathlib import Path
from turnover import limits,minimum,exhaustive
import numpy as np,pandas as pd
from scipy.optimize import Bounds,LinearConstraint,milp
from scipy.sparse import csr_matrix, vstack
here=Path(__file__).resolve().parent/'tables'
d=pd.read_csv(here/'group_counts.csv').to_numpy(dtype=int)
n,e,b,a=d.T
# Columns are membership cells in each group. No relaxation.
upper=np.column_stack((a,b-a,e-a,n-b-e+a)).ravel()
idx=np.nonzero(upper)[0]
cost=(idx%4>=2).astype(float)
qual=(idx%2==0).astype(float)
group=csr_matrix((np.ones(len(idx)),(idx//4,np.arange(len(idx)))),shape=(len(n),len(idx)))
A=vstack([group,csr_matrix(np.ones((1,len(idx)))),csr_matrix(qual[None,:])])
k=b.sum()
tests=[]
for cap in [1,2,3,5,10,25,50,100,150,200,250,275,500,1500]:
    stats=limits(d.tolist(),cap)
    E=stats[2]
    for q in sorted({0,51,E,E+1}):
        con=LinearConstraint(A,np.r_[np.zeros(len(n)),k,q],np.r_[np.full(len(n),cap),k,k])
        res=milp(cost,integrality=1,bounds=Bounds(0,upper[idx]),constraints=con,options={'mip_rel_gap':0})
        assert res.status in [0,2],res.message
        opt=None if res.status==2 else round(res.fun)
        expected=minimum(stats,q)
        assert opt==expected,(cap,q,opt,expected)
        tests.append(dict(cap=cap,quota=q,formula=expected,milp=opt,feasible=res.status==0))
    print(cap,len(tests))
pd.testing.assert_frame_equal(pd.DataFrame(tests),pd.read_csv(here/'milp.csv'),check_dtype=False)
print('small-instance tests and infeasible cases',exhaustive())

