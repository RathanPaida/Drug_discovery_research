"""Exact additive-score auditing. Items are indexed in descending baseline score order."""

import numpy as np
from collections import Counter, defaultdict
from numbers import Integral


def check(v):
    if not isinstance(v, Integral) or v < 0:
        raise ValueError("nonnegative integer required")
    return int(v)


def blocks(groups):
    result = defaultdict(list)
    for i, g in enumerate(groups):
        result[g].append(i)
    return result


def ranks(groups, b, e, k, c):
    """Four ranks and the total truncated rank, in linear time."""
    b = np.asarray(b, dtype=bool)
    e = np.asarray(e, dtype=bool)
    if len(groups) != len(b) or len(b) != len(e) or b.sum() != k:
        raise ValueError("unaligned list")

    def r(mask):
        return min(
            k,
            sum(
                min(c, v)
                for v in Counter(g for i, g in enumerate(groups) if mask[i]).values()
            ),
        )

    return r(np.ones(len(b), bool)), r(b), r(e), r(b & e), r(b | e)


def turnover(r, k, q):
    n, b, e, a, u = r
    if n < k or e < check(q):
        return None
    return k - min(b, a + u - q)


def pareto(table):
    """Rows are exact turnover, columns exact eligible counts. Remove dominated cells."""
    a = np.asarray(table, float)[:, ::-1]
    m = np.maximum.accumulate(np.maximum.accumulate(a, 0), 1)
    best = np.full_like(m, -np.inf)
    best[1:] = m[:-1]
    best[:, 1:] = np.maximum(best[:, 1:], m[:, :-1])
    return np.argwhere((a > best)[:, ::-1])


def score_table(groups, b, e, s, k, c, lower=None):
    """D[d,h] = maximum score with exactly d replacements and h eligible.
    A cap can be scalar or a group dictionary. Missing lower bounds default to zero.
    """
    k = check(k)
    lower = {} if lower is None else lower
    b, e, s = map(np.asarray, (b, e, s))
    if any(a.shape != (len(groups),) for a in (b, e, s)) or not np.isfinite(s).all():
        raise ValueError("invalid arrays")
    if not all(np.isin(x, [0, 1]).all() for x in (e, b)) or b.sum() != k:
        raise ValueError("binary flags and k baseline items required")
    parts = blocks(groups)
    if any(g not in parts and check(v) > 0 for g, v in lower.items()):
        return np.full((k + 1, k + 1), -np.inf)
    dp = np.full((k + 1,) * 3, -np.inf)
    dp[0, 0, 0] = 0
    for g, idx in parts.items():
        cap = min(len(idx), k, check(c[g] if isinstance(c, dict) else c))
        lo = check(lower.get(g, 0))
        # Collapse all items in the same flag cell to a sorted prefix curve.
        queues = defaultdict(list)
        for i in idx:
            queues[(int(not b[i]), int(e[i]))].append(float(s[i]))
        opts = {(0, 0, 0): 0.0}
        for (out, active), values in queues.items():
            prefix = np.cumsum(sorted(values, reverse=True)[:cap])
            tmp = opts.copy()
            for (t, d, h), v in opts.items():
                for j, delta in enumerate(prefix[: cap - t], 1):
                    key = (t + j, d + j * out, h + j * active)
                    tmp[key] = max(tmp.get(key, -np.inf), v + delta)
            opts = tmp
        nxt = dp.copy() if lo == 0 else np.full_like(dp, -np.inf)
        for (t, d, h), v in opts.items():
            if t < lo or t == 0:
                continue
            dest = nxt[t:, d:, h:]
            np.maximum(dest, dp[: k + 1 - t, : k + 1 - d, : k + 1 - h] + v, out=dest)
        dp = nxt
    return dp[k]


def nested_table(paths, b, grades, s, k, bounds):
    """Sparse exact extension. Bounds keyed by path prefixes, including leaves."""
    k = check(k)
    if sum(b) != k or not all(x in (0, 1) for x in b) or not np.isfinite(s).all():
        raise ValueError("invalid inputs")
    children = defaultdict(set)
    items = defaultdict(list)
    for path, base, h, w in zip(paths, b, grades, s, strict=True):
        path = tuple(path)
        for i in range(len(path)):
            children[path[:i]].add(path[: i + 1])
        items[path].append((int(not base), check(h), float(w)))
    if any(
        path not in items and path not in children and lo > 0
        for path, (lo, _) in bounds.items()
    ):
        return {}

    def visit(path):
        lo, hi = map(check, bounds.get(path, (0, k)))
        hi = min(k, hi)
        states = {(0, 0, 0): 0.0}

        def merge(other):
            tmp = {}
            for (t, d, h), v in states.items():
                for (u, x, y), z in other.items():
                    if t + u <= hi:
                        key = (t + u, d + x, h + y)
                        tmp[key] = max(tmp.get(key, -np.inf), v + z)
            return tmp

        for d, h, v in items[path]:
            states = merge({(0, 0, 0): 0.0, (1, d, h): v})
        for ch in sorted(children[path], key=str):
            states = merge(visit(ch))
        return {key: v for key, v in states.items() if lo <= key[0] <= hi}

    return {(d, h): v for (t, d, h), v in visit(()).items() if t == k}


def crossing(left, right, weight, k, c1, c2):
    """Maximum additive integer weight at fixed size with two crossing upper quotas."""
    import networkx as nx

    graph = nx.DiGraph()
    graph.add_node("S", demand=-check(k))
    graph.add_node("T", demand=k)
    for i, (a, b, w) in enumerate(zip(left, right, weight, strict=True)):
        if not isinstance(w, Integral):
            raise ValueError("use integer weights")
        graph.add_edge("S", ("a", a), capacity=check(c1))
        graph.add_edge(("a", a), i, capacity=1, weight=-int(w))
        graph.add_edge(i, ("b", b), capacity=1)
        graph.add_edge(("b", b), "T", capacity=check(c2))
    try:
        flow = nx.min_cost_flow(graph)
    except nx.NetworkXUnfeasible:
        return None
    return [i for i, b in enumerate(right) if flow[i][("b", b)]]


def chance(p, q):
    """Poisson-binomial tail for a frozen list under independent Bernoulli labels."""
    pmf = np.array([1.0])
    for x in p:
        if not 0 <= x <= 1:
            raise ValueError("bad probability")
        pmf = np.convolve(pmf, [1 - x, x])
    return float(pmf[check(q) :].sum())


def solve(
    s, groups, k, c, *, values=None, q=0, outsiders=None, d=None, edges=(), risk=None
):
    """Reference MILP. risk=(p,alpha) uses a sufficient independent-label Hoeffding constraint."""
    from scipy.optimize import milp, LinearConstraint, Bounds
    from scipy.sparse import coo_matrix

    n = len(s)
    if len(groups) != n:
        raise ValueError("unaligned groups")
    ix = []
    jx = []
    data = []
    lo = []
    hi = []

    def row(ids, weights, l, u):
        for i, v in zip(ids, weights, strict=True):
            ix.append(len(lo))
            jx.append(i)
            data.append(v)
        lo.append(l)
        hi.append(u)

    row(range(n), np.ones(n), k, k)
    for ids in blocks(groups).values():
        row(ids, np.ones(len(ids)), 0, c)
    if values is not None:
        row(range(n), values, q, np.inf)
    if d is not None:
        row(range(n), outsiders, d, d)
    if risk is not None:
        p, alpha = risk
        if not 0 < alpha < 1 or not all(0 <= x <= 1 for x in p):
            raise ValueError("bad risk arguments")
        if q > 0:
            row(
                range(n), p, check(q) - 1 + np.sqrt(0.5 * k * np.log(1 / alpha)), np.inf
            )
    for i, j in edges:
        row([i, j], [1, 1], 0, 1)
    matrix = coo_matrix((data, (ix, jx)), shape=(len(lo), n)).tocsc()
    res = milp(
        -np.asarray(s, float),
        integrality=1,
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(matrix, lo, hi),
        options={"mip_rel_gap": 0.0, "time_limit": 60},
    )
    if res.status == 2:
        return None
    if not res.success:
        raise RuntimeError(res.message)
    return np.flatnonzero(res.x > 0.5).tolist()
