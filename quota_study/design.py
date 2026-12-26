"""Exact group-tag boundary enumeration and independent exhaustive tests."""

import itertools
import json
import hashlib
import sys
from pathlib import Path
from math import comb, ceil
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.stats import binom

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "runs/quota_study"
sys.path.insert(1, str(ROOT / "shortlist_lab"))
from stopping import worst_tail  # noqa: E402

LOOKS = (2, 5, 10, 15)


def verify_lock():
    assert (
        hashlib.sha256((HERE / "PROTOCOL.md").read_bytes()).hexdigest()
        == json.loads((OUT / "lock.json").read_text())["sha256"]
    )


def exact(q=15, looks=LOOKS, den=20):
    """Integer weights count partial assignments. Crossed counts include all continuations."""
    populations = [(q - 2 * j, j) for j in range(q // 2 + 1)]
    states = {p: {(0, 0): 1} for p in populations}
    previous = 0
    history = []
    for t, end in enumerate(looks, 1):
        new = {}
        for n1, n2 in populations:
            M = defaultdict(int)
            for (a, b), weight in states[n1, n2].items():
                for x in range(n1 - a + 1):
                    for y in range(n2 - b + 1):
                        M[a + x, b + y] += (
                            weight
                            * comb(n1 - a, x)
                            * comb(n2 - b, y)
                            * (end - previous) ** (x + y)
                        )
            new[n1, n2] = M

        def rejection(p, cut):
            s = sum(p)
            alive = sum(
                v * (den - end) ** (s - a - b)
                for (a, b), v in new[p].items()
                if a + 2 * b > cut
            )
            return 1 - Fraction(alive, den**s)

        limit = Fraction(t, 20 * len(looks))
        cut = max(
            z
            for z in range(-1, q)
            if all(rejection(p, z) <= limit for p in populations)
        )
        for p in populations:
            rate = rejection(p, cut)
            history.append(
                dict(
                    look=end,
                    doubles=p[1],
                    ones=p[0],
                    cut=cut,
                    budget=float(limit),
                    exact_risk=str(rate),
                    risk=float(rate),
                    one_higher=float(rejection(p, cut + 1)),
                )
            )
            states[p] = {ab: w for ab, w in new[p].items() if ab[0] + 2 * ab[1] > cut}
        previous = end
    return pd.DataFrame(history)


def brute():
    checks = 0
    for q in range(1, 7):
        looks = (1, 2, 3)
        df = exact(q, looks, 4)
        for j, t in df.groupby("doubles"):
            z = [2] * j + [1] * (q - 2 * j)
            tags = np.array(list(itertools.product(range(1, 5), repeat=len(z))))
            crossed = np.zeros(len(tags), bool)
            for r in t.itertuples():
                crossed |= (tags <= r.look) @ z <= r.cut
                assert Fraction(int(crossed.sum()), len(tags)) == Fraction(r.exact_risk)
                checks += 1
    return checks


@lru_cache(None)
def boundaries():
    d = exact()
    cuts = d.groupby("look").cut.first().to_numpy()
    simple = [
        max(x for x in range(-1, 9) if binom.cdf(x, 8, t / 20) <= 0.05 / 4)
        for t in LOOKS
    ]
    return cuts, np.array(simple)


@lru_cache(None)
def wor(G):
    # Exact old fixed-count test. Search monotone cumulative count thresholds.
    cuts = []
    for t in LOOKS:
        m = ceil(t * G / 20)
        a = -1
        b = 15
        while b - a > 1:
            mid = (a + b) // 2
            if worst_tail(G, m, 15, mid) <= 0.05 / 4:
                a = mid
            else:
                b = mid
        cuts.append(a)
    return np.array(cuts)


def audit(size, good, index, reps=500):
    size = np.array(size, dtype=np.int32)
    h = np.minimum(np.array(good, dtype=np.int32), 2)
    G = len(h)
    n = int(size.sum())
    if np.any(size < h):
        raise ValueError("bad groups")
    sizes = np.minimum(size, 2)
    rng = np.random.default_rng(26001 + index)
    # Sorting iid tags with random tie breaks = independent uniform group permutation
    # and multinomial batch sizes. Use the same order for fixed sample sizes.
    order = rng.random((reps, G)).argsort(axis=1)
    counts = rng.multinomial(G, [0.10, 0.15, 0.25, 0.25, 0.25], size=reps).cumsum(
        axis=1
    )[:, :4]
    fixed = np.broadcast_to(np.ceil(G * np.array(LOOKS) / 20).astype(int), (reps, 4))

    def read(vals, idx):
        total = np.pad(np.cumsum(vals[order], axis=1, dtype=np.int32), ((0, 0), (1, 0)))
        return np.take_along_axis(total, idx, axis=1)

    hit = read(h, counts)
    ok = (hit >= 15) & (read(sizes, counts) >= 20)
    costs = read(size, counts)
    other = read(h, fixed)
    cuts, simple = boundaries()
    tests = [
        ("accept_only", np.zeros_like(ok), ok, costs),
        ("binomial", read((h > 0).astype(int), counts) <= simple, ok, costs),
        ("path", hit <= cuts, ok, costs),
        ("late", hit <= [-1, -1, 1, 6], ok, costs),
        ("equal", hit <= [-1, -1, 1, 4], ok, costs),
        (
            "known_census",
            other <= wor(G),
            (other >= 15) & (read(sizes, fixed) >= 20),
            read(size, fixed),
        ),
    ]
    results = []
    saved = {}
    for method, reject, accept, cost in tests:
        decision = reject | accept
        when = np.where(decision.any(axis=1), decision.argmax(axis=1), 4)
        idx = np.arange(reps)
        stops = np.column_stack([reject, np.zeros(reps, bool)])[idx, when]
        expense = np.column_stack([cost, np.full(reps, n)])[idx, when]
        saved[method] = n - expense
        results.append(
            dict(
                method=method,
                n=n,
                groups=G,
                raw=int(sum(good)),
                capacity=int(h.sum()),
                size=int(sizes.sum()),
                stop=float(stops.mean()),
                positive=float(((when < 4) & ~stops).mean()),
                labels=float(expense.mean()),
                rounds=float((when + 1).mean()),
                saved=float((n - expense).mean() / n),
                net10=float((n - expense - 10 * when).mean()),
                net50=float((n - expense - 50 * when).mean()),
                incremental=float((saved[method] - saved["accept_only"]).mean() / n),
            )
        )
    return results


if __name__ == "__main__":
    verify_lock()
    d = exact()
    assert (
        d.groupby("look")
        .apply(lambda g: g.one_higher.max() > g.budget.iloc[0], include_groups=False)
        .all()
    )
    d.to_csv(OUT / "boundary.csv", index=False)
    print(d.groupby("look")[["cut", "budget", "risk", "one_higher"]].max())
    print(boundaries(), brute())
