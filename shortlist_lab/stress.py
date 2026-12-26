"""Verify the finite-population test and quantify post hoc sampling variation."""

import itertools, math
import numpy as np, pandas as pd
from prepare import OUT
from stopping import worst_tail


def verify():
    cases = 0
    for n in range(1, 8):
        for m in range(1, n + 1):
            subsets = list(itertools.combinations(range(n), m))
            best = np.zeros((2 * n + 1, 2 * m + 1))
            for n2 in range(n + 1):
                for n1 in range(n - n2 + 1):
                    groups = [2] * n2 + [1] * n1 + [0] * (n - n2 - n1)
                    observed = [sum(groups[i] for i in idx) for idx in subsets]
                    cdf = np.bincount(observed, minlength=2 * m + 1).cumsum() / len(
                        subsets
                    )
                    for q in range(n1 + 2 * n2 + 1):
                        best[q] = np.maximum(best[q], cdf)
            for (q, x), v in np.ndenumerate(best):
                assert abs(worst_tail(n, m, q, x) - v) < 1e-10, (n, m, q, x)
                cases += 1
    return cases


def trial(rng, G, total, n2, reps=5000):
    left = np.tile([G - total + n2, total - 2 * n2, n2], (reps, 1))
    seen = np.zeros(reps, dtype=int)
    first = np.ones(reps)
    prev = 0
    for frac in (0.1, 0.25, 0.5, 0.75):
        m = math.ceil(frac * G)
        threshold = max(
            (x for x in range(15) if worst_tail(G, m, 15, x) <= 0.05 / 4), default=-1
        )
        # Sequential hypergeometric draws with remaining populations, without replacement.
        n = m - prev
        two = rng.hypergeometric(left[:, 2], left[:, 0] + left[:, 1], n)
        one = rng.hypergeometric(left[:, 1], left[:, 0], n - two)
        left -= np.stack([n - two - one, one, two], axis=1)
        seen += one + 2 * two
        first[(first == 1) & (seen <= threshold)] = frac
        prev = m
    return dict(
        groups=G,
        total=total,
        double_groups=n2,
        trials=reps,
        stop_rate=float(np.mean(first < 1)),
        mean_group_fraction=float(np.mean(np.ceil(first * G) / G)),
    )


def main():
    print("Exact CDF cases", verify())
    a = pd.read_csv(OUT / "external_audit.csv").query("quota==15")
    rng = np.random.default_rng(88328)
    rows = []
    for task, t in a.groupby("task"):
        G = int(t.scaffolds.iloc[0])
        for n2 in range(8):
            rows.append(dict(task=task, kind="boundary", **trial(rng, G, 15, n2)))
        cap = t.set_index("cap").ceiling
        if cap[2] < 15:
            rows.append(
                dict(
                    task=task,
                    kind="observed",
                    **trial(rng, G, int(cap[2]), int(cap[2] - cap[1])),
                )
            )
    z = pd.DataFrame(rows)
    z.to_csv(OUT / "stopping_stress.csv", index=False)
    print(z.groupby("kind").stop_rate.agg(["min", "mean", "max"]))
    print(z.query("kind=='observed'")[["task", "stop_rate", "mean_group_fraction"]])
    rows = []
    for name, key, arm in [
        ("policies", "policy", "score"),
        ("language", "arch", "uniform"),
    ]:
        d = pd.read_csv(OUT / (name + ".csv"))
        for threshold, t in d.groupby("threshold"):
            rates = t.groupby(["target", key]).impossible.mean().unstack()
            for other in rates:
                if other == arm:
                    continue
                delta = (rates[other] - rates[arm]).to_numpy()
                boot = rng.choice(delta, (5000, len(delta))).mean(axis=1)
                rows.append(
                    dict(
                        dataset=name,
                        threshold=threshold,
                        reference=arm,
                        other=other,
                        difference=delta.mean(),
                        lo=np.quantile(boot, 0.025),
                        hi=np.quantile(boot, 0.975),
                    )
                )
    z = pd.DataFrame(rows)
    print(z.query("threshold==7"))
    z.to_csv(OUT / "paired.csv", index=False)


if __name__ == "__main__":
    main()
