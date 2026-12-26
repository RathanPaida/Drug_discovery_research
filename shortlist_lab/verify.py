"""Independent finite-instance validation. Does not import any experimental labels."""

import itertools, json
from collections import Counter
import numpy as np
from itertools import product
from exact import score_table, nested_table, crossing, ranks, turnover, chance
from overlap import cell
from benchmark import forecast
from comparisons import proportional, closest
from intervention import CapacityReward
from prepare import OUT


def verify(reps=200):
    rng = np.random.default_rng(94173)
    cells = feasible = 0
    for iteration in range(reps):
        n = int(rng.integers(3, 10))
        k = int(rng.integers(1, n + 1))
        g = rng.integers(0, 4, n).tolist()
        a = rng.integers(0, 3, n).tolist()
        b = rng.permutation(np.arange(n) < k)
        y = rng.integers(0, 2, n)
        w = rng.integers(-4, 9, n)
        c = {h: int(rng.integers(0, 4)) for h in set(g)}
        low = {h: int(rng.integers(c[h] + 1)) for h in c}
        caps = int(rng.integers(1, 4))
        allsets = [list(t) for t in itertools.combinations(range(n), k)]
        combos = [
            (t, Counter(g[i] for i in t), Counter(a[i] for i in t)) for t in allsets
        ]
        want = np.full((k + 1, k + 1), -np.inf)
        bounded = want.copy()
        wantnested = {}
        cross = []
        paths = list(zip(g, a))
        bounds = {(x,): (low[x], c[x]) for x in c}
        bounds.update({p: (0, 1) for p in paths})
        for t, u, v in combos:
            if max(u.values()) <= caps and max(v.values()) <= 2:
                cross.append(w[t].sum())
            if any(u[h] > c[h] for h in c):
                continue
            d = int(k - b[t].sum())
            h = int(y[t].sum())
            want[d, h] = max(want[d, h], w[t].sum())
            if any(u[x] < low[x] for x in c):
                continue
            bounded[d, h] = max(bounded[d, h], w[t].sum())
            if len(set(paths[i] for i in t)) == k:
                key = (d, int((y[t] + np.array(a)[t]).sum()))
                wantnested[key] = max(wantnested.get(key, -np.inf), w[t].sum())
        assert np.array_equal(want, score_table(g, b, y, w, k, c))
        assert np.array_equal(bounded, score_table(g, b, y, w, k, c, low))
        assert wantnested == nested_table(paths, b, y + np.array(a), w, k, bounds)
        pick = crossing(g, a, w, k, caps, 2)
        assert (None if pick is None else int(w[pick].sum())) == max(
            cross, default=None
        )
        for d, h in np.ndindex(want.shape):
            res = cell(g, b, y, w, k, c, d, h)
            cells += 1
            if not np.isfinite(want[d, h]):
                assert res is None
            else:
                feasible += 1
                val, t, interval, calls = res
                assert (
                    val == want[d, h] == w[t].sum()
                    and y[t].sum() == h
                    and k - b[t].sum() == d
                )
        flags = y.astype(bool)
        r = ranks(g, b, flags, k, caps)
        oracle = score_table(g, b, flags, w, k, caps)
        for q in range(k + 1):
            assert turnover(r, k, q) == next(
                (d for d in range(k + 1) if np.isfinite(oracle[d, q:]).any()), None
            )
        final = list(forecast(g, flags, b, k, caps, k, rng))[-1]
        assert final["covered"] and final["capacity_error"] == 0
        assert all(final[z + "_lo"] == final[z] == final[z + "_hi"] for z in "NEAU")
        p = rng.random(n)
        if iteration < 20:
            prob = sum(
                np.prod(np.where(mask, p, 1 - p))
                for mask in product([0, 1], repeat=n)
                if sum(mask) >= k
            )
            assert abs(chance(p, k) - prob) < 1e-10
        m = int(y.sum())
        target = proportional(y)[0]
        ideal = np.inf
        for seq in itertools.combinations(range(n), m):
            if all(
                i * m // n <= sum(x < i for x in seq) <= (i * m + n - 1) // n
                for i in range(1, n + 1)
            ):
                ideal = min(
                    ideal, abs(np.array(seq, dtype=int) - np.flatnonzero(y)).sum()
                )
        assert ideal == target
        weak = closest(g, k, Counter(low), c)
        possible = [
            sum(t) for t, u, _ in combos if all(low[x] <= u[x] <= c[x] for x in c)
        ]
        assert (None if weak is None else sum(weak)) == min(possible, default=None)

    def mock(s):
        return dict(
            score=np.full(len(s), 0.4),
            identity=s,
            scaffold=["A"] * len(s),
            valid=[True] * len(s),
        )

    reward = CapacityReward(mock, 0.25)
    assert np.allclose(reward(["x", "x", "y", "z"])["score"], [0.55, 0.30, 0.55, 0.30])
    assert np.isclose(reward(["x"])["score"][0], 0.3)
    return dict(
        instances=reps, cells=cells, feasible=feasible, infeasible=cells - feasible
    )


if __name__ == "__main__":
    result = verify()
    OUT.mkdir(exist_ok=True)
    (OUT / "verified.json").write_text(json.dumps(result))
    print(result)
