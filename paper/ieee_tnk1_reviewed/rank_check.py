"""Verify the four-rank identity against counts and enumerated spanning trees."""
import csv
from pathlib import Path
from itertools import combinations
from turnover import limits, minimum

root = Path(__file__).resolve().parent / 'replication'

def read(name):
    with (root / (name + '.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def curve(rank, k, sets):
    pool, baseline, eligible, intersection, union = map(rank, sets)
    return [None if pool < k or q > eligible else
            k - min(baseline, intersection + union - q) for q in range(k+1)]

def compare(predicted, actual, context):
    if predicted != actual:
        raise AssertionError((context, next((q, x, y) for q, (x,y) in
            enumerate(zip(predicted,actual)) if x != y)))

def screens():
    cases = feasible = 0
    sizes = read('sizes')
    for seed in (42,101,202):
        rows = [tuple(int(r[key]) for key in 'neba') for r in read('groups_'+str(seed))]
        n,e,b,a = zip(*rows)
        union = [i+j-t for i,j,t in zip(e,b,a)]
        k = sum(b)
        caps = {int(r['cap']) for r in sizes if int(r['seed']) == seed and int(r['k']) == k}
        if k != 1500 or len(caps) != 17:
            raise ValueError('Unexpected grid')
        for c in sorted(caps):
            def rank(counts):
                return min(k,sum(min(c,x) for x in counts))
            predicted = curve(rank,k,(n,b,e,a,union))
            stats = limits(rows,c)
            compare(predicted,[minimum(stats,q) for q in range(k+1)],(seed,c))
            cases += len(predicted)
            feasible += sum(x is not None for x in predicted)
    print('Screen quota checks',cases,'feasible',feasible,'infeasible',cases-feasible)

def graphic():
    # All three-edge baselines and all eligibility sets on the complete graph K4.
    edges = frozenset(combinations(range(4),2))
    def rank(subset):
        component = list(range(4))
        for i,j in subset:
            a,b = component[i],component[j]
            component = [a if t == b else t for t in component]
        return 4-len(set(component))
    triples = list(map(frozenset,combinations(edges,3)))
    # Three edges connect four vertices iff they touch all four vertices.
    trees = [s for s in triples if len(set().union(*s)) == 4]
    cases = 0
    for b in triples:
        for size in range(7):
            for e in map(frozenset,combinations(edges,size)):
                actual = [min((len(b-s) for s in trees if len(s&e)>=q),default=None)
                          for q in range(4)]
                compare(curve(rank,3,(edges,b,e,b&e,b|e)),actual,(b,e))
                cases += 4
    print('Graphic matroid quota checks',cases,'trees',len(trees))

if __name__ == '__main__':
    screens()
    graphic()
