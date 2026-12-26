"""Fixed frontier cell by overlap search and a min-cost integral transportation flow."""

from collections import Counter, defaultdict
from itertools import combinations
from numbers import Integral
from functools import lru_cache
import networkx as nx
from exact import check


def cell(groups, b, e, s, k, c, d, h):
    """Return maximum integer score, witness, overlap interval and number of flow solves."""
    for x in (k, d, h):
        check(x)
    if sum(b) != k or not all(x in (0, 1) for x in list(b) + list(e)):
        raise ValueError("binary flags required")
    buckets = defaultdict(list)
    counts = defaultdict(Counter)
    caps = {}
    for i, (g, x, y, w) in enumerate(zip(groups, b, e, s, strict=True)):
        if not isinstance(w, Integral):
            raise ValueError("integer score required")
        t = 2 * int(x) + int(y)
        counts[g][t] += 1
        caps[g] = check(c[g] if isinstance(c, dict) else c)
        buckets[t, g].append((int(w), i))
    # Cell order: outside negative, outside positive, retained negative, retained positive.
    intercept = (d - h, h, k - d, 0)
    slope = (1, -1, -1, 1)
    lo, hi = max(0, h - d), min(k - d, h)
    for size in range(1, 5):
        for sub in combinations(range(4), size):
            rhs = sum(
                min(caps[g], sum(row[t] for t in sub)) for g, row in counts.items()
            )
            remaining = rhs - sum(intercept[t] for t in sub)
            a = sum(slope[t] for t in sub)
            if a > 0:
                hi = min(hi, remaining // a)
            elif a < 0:
                lo = max(lo, -((-remaining) // a))
            elif remaining < 0:
                return None
    if lo > hi:
        return None
    G = nx.MultiDiGraph()
    G.add_node("sink", demand=k)
    for t in range(4):
        G.add_node(t)
    for g, v in caps.items():
        G.add_edge(("g", g), "sink", capacity=v)
    for (t, g), pairs in buckets.items():
        for w, i in sorted(pairs, reverse=True)[: min(k, caps[g])]:
            G.add_edge(t, ("g", g), key=i, weight=-w, capacity=1)

    @lru_cache(None)
    def opt(j):
        for t in range(4):
            G.nodes[t]["demand"] = -(intercept[t] + slope[t] * j)
        cost, flow = nx.network_simplex(G)
        chosen = [
            i
            for t in range(4)
            for edges in flow[t].values()
            for i, val in edges.items()
            if val
        ]
        assert len(chosen) == k
        return -cost, chosen

    a, z = lo, hi
    while a < z:
        mid = (a + z) // 2
        if opt(mid)[0] < opt(mid + 1)[0]:
            a = mid + 1
        else:
            z = mid
    value, selected = opt(a)
    return value, selected, (lo, hi), opt.cache_info().currsize
