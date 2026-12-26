"""Exact worst-case finite-population lower-tail test at cap two."""

import math
from functools import lru_cache
from scipy.stats import hypergeom
import numpy as np, pandas as pd
from prepare import OUT


@lru_cache(None)
def worst_tail(G, m, q, observed):
    # Null total >=q. Decreasing any entry can only increase the lower tail.
    # Enumerate all populations of zeros, ones and twos summing to q.
    if not (0 <= m <= G and q >= 0 and observed >= 0):
        raise ValueError()
    if q > 2 * G:
        return 0.0
    if observed >= q:
        return 1.0
    if m == G:
        return 0.0
    worst = 0.0
    for doubles in range(max(0, q - G), q // 2 + 1):
        ones = q - 2 * doubles
        t = np.arange(max(0, m - G + doubles), min(m, doubles, observed // 2) + 1)
        if not len(t):
            continue
        mass = hypergeom.pmf(t, G, doubles, m)
        conditional = (
            hypergeom.cdf(observed - 2 * t, G - doubles, ones, m - t)
            if G > doubles
            else np.ones(len(t))
        )
        worst = max(worst, float(mass @ conditional))
    return min(worst, 1.0)


def benchmark(data, keys):
    rows = []
    for key, d in data.groupby(keys):
        d = d.sort_values("fraction")
        stop = 1.0
        for x in d.itertuples():
            # E_lo is at least the observed sum by construction,
            # hence floor(E_lo) is safe for a monotone lower-tail test.
            safe_obs = int(math.floor(x.E_lo + 1e-8))
            if (
                x.N < 20
                or worst_tail(int(x.groups), int(x.sampled_groups), 15, safe_obs)
                <= 0.05 / 4
            ):
                stop = x.fraction
                break
        rows.append(
            dict(
                zip(keys, key if isinstance(key, tuple) else (key,)),
                impossible=bool(d.impossible.iloc[0]),
                first_stop=stop,
            )
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    for f, keys in [("external_", ["task"]), ("", ["target", "seed", "group"])]:
        r = benchmark(pd.read_csv(OUT / (f + "forecast.csv")), keys)
        r.to_csv(OUT / (f + "stopping.csv"), index=False)
        print(pd.crosstab(r.impossible, r.first_stop))
