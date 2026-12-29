"""Minimum substitutions for disjoint groups and one binary eligibility quota."""
from itertools import combinations,product
from collections import Counter
def limits(rows,cap):
    """Rows (population, eligible, baseline, eligible in baseline) per group."""
    if cap<1 or int(cap)!=cap:raise ValueError('positive integer cap required')
    k=N=E=B=A=U=0
    for n,e,b,a in rows:
        if not (0<=a<=min(e,b) and max(e,b)<=n and e-a<=n-b):
            raise ValueError('inconsistent counts')
        k+=b
        N+=min(n,cap)
        E+=min(e,cap)
        B+=min(b,cap)
        A+=min(a,cap)
        U+=min(e-a,max(0,cap-b))
    return k,N,E,B,A,U
def minimum(stats,q):
    k,N,E,B,A,U=stats
    if q<0 or int(q)!=q: raise ValueError('non-negative integer quota required')
    if k>N or q>min(k,E):return None
    lost=k-B
    return lost+max(0,q-A-min(lost,U))
def partitions(n,lo=1):
    if not n:
        yield ()
        return
    for i in range(lo,n+1):
        for rest in partitions(n-i,i):yield (i,)+rest
def exhaustive(nmax=7):
    # All group-size partitions and all tables of four cell counts in each
    # group, modulo permutations of groups of identical size and row labels.
    checked=blocked=0
    for n in range(1,nmax+1):
        for sizes in partitions(n):
            cells=[[(t,e,b,a) for b in range(t+1) for e in range(t+1)
                    for a in range(max(0,b+e-t),min(e,b)+1)] for t in sizes]
            for rows in product(*cells):
                if rows!=tuple(sorted(rows)):continue
                data=[]
                for j,(t,e,b,a) in enumerate(rows):
                    data.extend([(j,1,1)]*a+[(j,1,0)]*(e-a)+[(j,0,1)]*(b-a)+[(j,0,0)]*(t-b-e+a))
                k=sum(i[2] for i in data)
                if not k: continue
                opts=[]
                for s in combinations(data,k):
                    opts.append((max(Counter(i[0] for i in s).values()),sum(i[1] for i in s),k-sum(i[2] for i in s)))
                for cap in range(1,max(sizes)+1):
                    stats=limits(rows,cap)
                    for q in range(k+1):
                        want=min((d for c,e,d in opts if c<=cap and e>=q),default=None)
                        got=minimum(stats,q)
                        assert got==want,(rows,cap,q,got,want)
                        checked+=1
                        blocked+=got is None
    return checked,blocked
if __name__=='__main__':print(exhaustive())
