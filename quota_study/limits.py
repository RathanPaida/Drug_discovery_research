"""Enumerate scalar cutoffs on this fixed grid without a spending restriction."""

from stress import arrival
from design import OUT
import pandas as pd
from fractions import Fraction
from math import comb
from itertools import product
from functools import lru_cache


@lru_cache(None)
def times(s, j):
    # Number of assignments to four equal windows, collapsed to half and 3/4.
    d = {}
    for n in (s, j):
        d[n] = [
            (a, b + a, comb(n, a) * comb(n - a, b) * 2**a)
            for a in range(n + 1)
            for b in range(n - a + 1)
        ]
    M = {}
    for (a, b, p), (x, y, v) in product(d[s], d[j]):
        k = a + 2 * x, b + 2 * y
        M[k] = M.get(k, 0) + p * v
    assert sum(M.values()) == 4 ** (s + j)
    return M


def risk(s, j, a, b):
    return Fraction(
        sum(n for (x, y), n in times(s, j).items() if x <= a or y <= b), 4 ** (s + j)
    )


def run():
    rows = []
    for a, b in product(range(-1, 15), repeat=2):
        rate = max(risk(15 - 2 * j, j, a, b) for j in range(8))
        rows.append(
            dict(half=a, late=b, worst=float(rate), valid=rate <= Fraction(1, 20))
        )
    d = pd.DataFrame(rows)
    valid = d[d.valid]
    pairs = [(a, b) for a, b in zip(valid.half, valid.late)]
    front = sorted(
        [
            (a, b)
            for a, b in pairs
            if not any(c >= a and f >= b and (a, b) != (c, f) for c, f in pairs)
        ]
    )
    print(front)
    d.to_csv(OUT / "rules.csv", index=False)
    assert front == [(1, 6), (2, 5)]
    print(d[(d.half.isin([-1, 1, 2, 3])) & d.late.isin([-1, 5, 6, 7])])
    for s, j in [(h - 2 * j, j) for h in range(21) for j in range(h // 2 + 1)]:
        assert risk(s, j, 2, 5) == arrival(s, j)[1]
    print(
        [
            (s, j, float(risk(s, j, 2, 5)), float(risk(s, j, 1, 6)))
            for s, j in [(6, 0), (7, 0), (9, 0), (14, 0), (0, 7)]
        ]
    )


if __name__ == "__main__":
    run()
