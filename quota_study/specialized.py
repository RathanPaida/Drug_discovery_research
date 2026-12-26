"""Minimum turnover from raw items. Exchange sweep, rank oracle, independent HiGHS MILP."""

from design import OUT, ROOT
from exact import ranks, turnover
from overlap import cell
from collections import defaultdict, Counter
from time import perf_counter
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.optimize import milp, Bounds, LinearConstraint
from itertools import combinations


def exchange(g, b, e, k, c):
    bins = [[], [], [], []]
    for i in range(len(g)):
        bins[2 * (not b[i]) + (not e[i])].append(i)
    used = Counter()
    selected = set()
    removable = defaultdict(set)
    h = 0
    for order in bins:
        for i in order:
            if len(selected) == k:
                break
            if used[g[i]] < c:
                selected.add(i)
                used[g[i]] += 1
                if e[i]:
                    h += 1
                elif b[i]:
                    removable[g[i]].add(i)
    if len(selected) < k:
        return None
    start = selected.copy()
    old = h
    anygroup = set(bins[1]) & selected
    moves = []
    for i in bins[2]:
        if i in selected or not anygroup:
            continue
        label = g[i]
        if used[label] < c:
            j = next(iter(anygroup))
        elif removable[label]:
            j = next(iter(removable[label]))
        else:
            continue
        used[g[j]] -= 1
        used[label] += 1
        removable[g[j]].remove(j)
        anygroup.remove(j)
        moves.append((j, i))
    return start, old, moves


def witness(z, q):
    if z is None:
        return None
    start, h, moves = z
    if q > h + len(moves):
        return None
    chosen = start.copy()
    for old, new in moves[: max(0, q - h)]:
        chosen.remove(old)
        chosen.add(new)
    return list(chosen)


def check_exchange():
    rng = np.random.default_rng(1001)
    checked = 0
    for _ in range(500):
        n = int(rng.integers(2, 11))
        k = int(rng.integers(1, n + 1))
        c = int(rng.integers(1, 4))
        g = rng.integers(0, 5, n).tolist()
        b = rng.permutation(np.arange(n) < k)
        e = rng.integers(0, 2, n).astype(bool)
        cand = [
            list(t)
            for t in combinations(range(n), k)
            if max(Counter(g[i] for i in t).values()) <= c
        ]
        z = exchange(g, b, e, k, c)
        for q in range(k + 1):
            want = min((k - b[t].sum() for t in cand if e[t].sum() >= q), default=None)
            chosen = witness(z, q)
            if chosen is not None:
                assert e[chosen].sum() >= q and sorted(chosen) in cand
            assert (None if chosen is None else k - b[chosen].sum()) == want
            checked += 1
    return checked


def integer(g, b, e, k, c, q, d=None, s=None):
    # Single variable per (group, baseline flag, eligibility flag) for turnover.
    # For arbitrary scores use one binary variable per original item.
    if s is None:
        counts = Counter(zip(g, b, e))
        ids, base, elig = zip(*counts)
        u = np.array(list(counts.values()))
        obj = 1.0 - np.asarray(base, float)
    else:
        ids, base, elig = g, b, e
        u = np.ones(len(g))
        obj = -s.astype(float)
    groups = pd.factorize(np.array(ids))[0]
    n = len(groups)
    m = int(max(groups)) + 1
    cols = np.arange(n)
    i = [groups, np.full(n, m), np.full(n, m + 1)]
    v = [np.ones(n), np.ones(n), np.asarray(elig, float)]
    lo = [0] * m + [k, q]
    hi = [c] * m + [k, k if d is None else q]
    if d is not None:
        i.append(np.full(n, m + 2))
        v.append(1.0 - np.asarray(base, float))
        lo.append(d)
        hi.append(d)
    a = coo_matrix(
        (np.concatenate(v), (np.concatenate(i), np.tile(cols, len(i)))),
        shape=(len(lo), n),
    ).tocsc()
    res = milp(
        obj,
        integrality=1,
        bounds=Bounds(0, u),
        constraints=LinearConstraint(a, lo, hi),
        options={"mip_rel_gap": 0.0, "time_limit": 120},
    )
    if res.status == 2:
        return None
    if not res.success:
        raise RuntimeError(res.message)
    return int(round(res.fun if s is None else -res.fun))


def compressed(g, b, e, s, k, c):
    # Preserve all k baseline items. For each outsider type keep its top k cap-feasible subset.
    retained = list(np.flatnonzero(b))
    for t in [0, 1]:
        ids = np.flatnonzero((~b) & (e == t))
        cnt = Counter()
        total = 0
        for i in ids[np.argsort(-s[ids], kind="stable")]:
            if cnt[g[i]] >= c:
                continue
            retained.append(i)
            cnt[g[i]] += 1
            total += 1
            if total == k:
                break
    return retained


def timed(f, *args):
    start = perf_counter()
    v = f(*args)
    return v, 1000 * (perf_counter() - start)


def main():
    checks = check_exchange()
    print("brute", checks, flush=True)
    source = ROOT / "runs/full_updated/ieee"
    rows = []
    cells = []
    for seed in [42, 101, 202]:
        d = pd.read_parquet(
            (source if seed == 42 else source / "queue" / str(seed)) / "audit.parquet"
        )
        b = d.kept.to_numpy(bool)
        e = (d.in_domain & (d.mu_sel > 0)).to_numpy(bool)
        g = d.scaffold.tolist()
        s = np.rint(d.R.to_numpy() * 100000).astype(int)
        k = int(b.sum())
        assert k == 1500
        for c in (2, 10, 50, 1500):
            rp = []
            xp = []
            for iteration in range(6):
                for method in [0, 1] if iteration % 2 == 0 else [1, 0]:
                    if method == 0:
                        r, t = timed(ranks, g, b, e, k, c)
                        if iteration:
                            rp.append(t)
                    else:
                        z, t = timed(exchange, g, b, e, k, c)
                        if iteration:
                            xp.append(t)
            assert z[1] + len(z[2]) == r[2]
            for q in [int(e[b].sum()), r[2], r[2] + 1]:
                pick = witness(z, q)
                if pick is not None:
                    assert (
                        len(set(pick)) == k
                        and e[pick].sum() >= q
                        and max(Counter(g[i] for i in pick).values()) <= c
                    )
                old = turnover(r, k, q)
                opt, mt = timed(integer, g, b, e, k, c, q)
                assert old == opt == (None if pick is None else k - b[pick].sum())
                rows.append(
                    dict(
                        seed=seed,
                        n=len(b),
                        cap=c,
                        q=q,
                        feasible=old is not None,
                        changes=old,
                        rank_curve_ms=np.median(rp),
                        exchange_curve_ms=np.median(xp),
                        single_milp_ms=mt,
                    )
                )
            h = r[2]
            change = turnover(r, k, h)
            idx, prep = timed(compressed, g, b, e, s, k, c)
            got, ft = timed(
                cell, [g[i] for i in idx], b[idx], e[idx], s[idx], k, c, change, h
            )
            val, pick, interval, calls = got
            chosen = np.array(idx)[pick]
            assert (
                b[chosen].sum() == k - change
                and e[chosen].sum() == h
                and val == s[chosen].sum()
            )
            assert max(Counter(g[i] for i in chosen).values()) <= c
            want, mt = timed(integer, g, b, e, k, c, h, change, s)
            assert val == want
            cells.append(
                dict(
                    seed=seed,
                    c=c,
                    k=k,
                    items=len(b),
                    retained=len(idx),
                    changes=change,
                    h=h,
                    score=val / 1e5,
                    overlap_lo=interval[0],
                    overlap_hi=interval[1],
                    calls=calls,
                    pruning_ms=prep,
                    flow_ms=ft,
                    milp_ms=mt,
                )
            )
            print(seed, c, len(idx), flush=True)
            pd.DataFrame(cells).to_csv(OUT / "scale.csv", index=False)
            pd.DataFrame(rows).to_csv(OUT / "exchange.csv", index=False)
    (OUT / "exchange_checks.txt").write_text(str(checks))


if __name__ == "__main__":
    main()
