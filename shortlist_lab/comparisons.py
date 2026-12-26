"""Paired comparisons on common inputs. Never compare times across different constraints."""

from time import perf_counter
import sys, json
from collections import Counter
import numpy as np, pandas as pd
from prepare import OUT, P
from benchmark import greedy
from exact import (
    solve,
    score_table,
    ranks,
    turnover,
    crossing,
    nested_table,
    chance,
    pareto,
)
from overlap import cell


def closest(g, k, lower, upper):
    """Top-k closest weak fair ranking, stable completion (Chakraborty et al.)."""
    count = Counter()
    take = set()
    for i, v in enumerate(g):
        if count[v] < lower[v]:
            take.add(i)
            count[v] += 1
    if len(take) > k or any(count[v] < l for v, l in lower.items()):
        return None
    for i, v in enumerate(g):
        if len(take) == k:
            break
        if i not in take and count[v] < upper[v]:
            take.add(i)
            count[v] += 1
    return sorted(take) if len(take) == k else None


def proportional(binary):
    """Exact binary proportional prefix IPF objective (Wei et al.), stable interleaving DP."""
    n = len(binary)
    order = [[i for i, x in enumerate(binary) if x == v] for v in (0, 1)]
    m = len(order[1])
    dp = {0: (0, [])}
    for t in range(1, n + 1):
        nxt = {}
        for ones, (cost, prev) in dp.items():
            for v in (0, 1):
                j = ones + v
                if not t * m // n <= j <= (t * m + n - 1) // n:
                    continue
                i = ones if v else t - 1 - ones
                if i >= len(order[v]):
                    continue
                pos = order[v][i]
                value = cost + pos - sum(x < pos for x in prev)
                if j not in nxt or value < nxt[j][0]:
                    nxt[j] = (value, prev + [pos])
        dp = nxt
    return dp[m]


def clique_partition(graph):
    """A disjoint clique cover. Within every block all edges must be present."""
    groups = []
    for i in np.argsort(-graph.sum(axis=1), kind="stable"):
        for group in groups:
            if graph[i, group].all():
                group.append(i)
                break
        else:
            groups.append([i])
    return groups


def timed(f, *args, **kwargs):
    t = perf_counter()
    result = f(*args, **kwargs)
    return result, 1000 * (perf_counter() - t)


def compare(df):
    import opdiv

    df = df.sort_values("rf", kind="stable", ascending=False)
    n = len(df)
    k = P["k"]
    c = P["cap"]
    q = P["quota"]
    s = np.rint(df.rf.to_numpy() * 100000).astype(int)
    g = df.scaffold.tolist()
    e = df.active.to_numpy(int)
    b = np.arange(n) < k
    out = {}

    def measure(name, f, *args, **kwargs):
        val, out[name + "_ms"] = timed(f, *args, **kwargs)
        return val

    def record(name, idx):
        out[name + "_score"] = None if idx is None else float(s[idx].sum() / 1e5)
        out[name + "_hits"] = None if idx is None else int(e[idx].sum())

    cap = {x: c for x in g}
    fair = measure("weak", closest, g, k, Counter(), cap)
    mat = measure("matroid", greedy, g, k, c)
    mip = measure("cap_milp", solve, s, g, k, c)
    assert fair == mat and (
        (mat is None and mip is None)
        or (mat is not None and mip is not None and s[mat].sum() == s[mip].sum())
    )
    for name, idx in [("weak", fair), ("matroid", mat), ("cap_milp", mip)]:
        record(name, idx)
    # Proportional binary fairness over membership in the most frequent scaffold.
    common = Counter(g).most_common(1)[0][0]
    binary = [int(x == common) for x in g]
    m = sum(binary)
    lo = {1: k * m // n, 0: k * (n - m) // n}
    hi = {1: k - lo[0], 0: k - lo[1]}
    kt, order = measure("ipf", proportional, binary)
    weak = measure("weak_binary", closest, binary, k, lo, hi)
    assert sum(binary[i] for i in order[:k]) in range(lo[1], hi[1] + 1)
    assert sum(weak) <= sum(order[:k])
    record("ipf", order[:k])
    record("weak_binary", weak)
    out["ipf_all_inversions"] = kt
    # Oracle score-optimal cell at the smallest possible turnover attaining q, or the ceiling.
    r = measure("rank", ranks, g, b, e, k, c)
    out["capacity"] = r[2]
    if r[0] >= k:
        target = min(q, r[2])
        d = turnover(r, k, target)
        dp = measure("dp", score_table, g, b, e, s, k, c)
        h = target + int(np.argmax(dp[d, target:]))
        out.update(
            turnover=d, requested=target, cell_hits=h, front_size=len(pareto(dp))
        )
        best, idx, interval, calls = measure("flow", cell, g, b, e, s, k, c, d, h)
        out.update(flow_calls=calls, overlap_count=interval[1] - interval[0] + 1)
        opt = measure(
            "joint_milp", solve, s, g, k, c, values=e, q=target, outsiders=~b, d=d
        )
        assert (
            best == s[opt].sum() == dp[d, h]
            and e[idx].sum() == h
            and (~b)[idx].sum() == d
        )
        record("oracle", idx)
    # Probabilistic versions use supplied model scores, not calibrated trial probabilities.
    prob = df.rf.to_numpy()
    for name, kw in [("expected", dict(values=prob)), ("safe", dict(risk=(prob, 0.1)))]:
        choice = measure(name, solve, -(~b).astype(int), g, k, c, q=q, **kw)
        record(name, choice)
        if choice is not None:
            out[name + "_tail"] = chance(prob[choice], q)
            if name == "safe":
                assert out[name + "_tail"] >= 0.9 - 1e-8
    # Genuine crossing caps, not ordinary caps on intersections.
    other = df.butina.tolist()
    both = measure("cross", crossing, g, other, s, k, c, c)
    record("cross", both)
    # Nested groups. Generic graph and exact scaffold nested by joint key.
    paths = list(zip(df.generic, g))
    bounds = {(p,): (0, 3) for p, _ in paths}
    bounds.update({p: (0, c) for p in paths})
    grades = (df.pact.to_numpy() >= 6).astype(int) + e
    if int(df.seed.iloc[0]) == 42:
        nested = measure("nested", nested_table, paths, b, grades, s, k, bounds)
        out["max_grade"] = max((h for d, h in nested), default=None)
    # OPDiv and GPDiv use exactly the same pairwise conflicts as the independent MILP.
    sim = opdiv.tanimoto_similarity(df.smiles.tolist())
    graph = opdiv.conflicts_from_similarity(sim, 0.55)
    pairs = list(zip(*np.where(np.triu(graph, 1))))
    groups = measure("cliques", clique_partition, graph)
    bound = sum(sorted([max(s[t]) for t in groups], reverse=True)[:k])
    out.update(
        edges=len(pairs),
        clique_capacity=min(k, sum(bool(e[t].any()) for t in groups)),
        clique_ceiling=bound / 1e5,
    )
    for method in ["greedy", "optimal"]:
        name = "opdiv" if method == "optimal" else "gpdiv"
        port = measure(name, opdiv.select, s, k, conflicts=graph, method=method)
        out[name + "_status"] = port.status
        record(name, list(port.indices) if port.is_complete else None)
    exact = measure("graph_milp", solve, s, g, k, k, edges=pairs)
    record("graph_milp", exact)
    assert out["graph_milp_score"] == out["opdiv_score"]
    if exact is not None:
        assert s[exact].sum() <= bound
        oracle = measure("conflict_oracle", solve, e, g, k, k, edges=pairs)
        out["conflict_capacity"] = int(e[oracle].sum())
        assert out["conflict_capacity"] <= out["clique_capacity"]
    return out


def main():
    sys.path.insert(0, str(OUT / "vendor"))
    path = OUT / "comparisons"
    path.mkdir(exist_ok=True)
    rows = []
    for u in json.loads((OUT / "manifest.json").read_text())["targets"]:
        df = pd.read_parquet(OUT / "folds" / (u + ".parquet"))
        for seed, t in df.groupby("seed"):
            f = path / f"{u}_{seed}.json"
            if not f.exists():
                x = dict(target=u, seed=int(seed), **compare(t))
                tmp = f.with_suffix(".tmp")
                tmp.write_text(json.dumps(x, default=lambda z: z.item()))
                tmp.replace(f)
            rows.append(json.loads(f.read_text()))
        print(u, len(rows), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "comparisons.csv", index=False)


if __name__ == "__main__":
    main()
