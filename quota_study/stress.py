"""Exploratory stress test: correlated groups and binding caps. No tuning."""

from design import OUT, ROOT, verify_lock, boundaries
from prepare import DATA, P, split, cluster
from kinase import mip
from exact import crossing
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from collections import Counter
from itertools import product
from functools import lru_cache
from fractions import Fraction
from math import comb
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import json
import hashlib
import networkx as nx


@lru_cache(None)
def arrival(n, m):
    # Independent of boundary DP: multinomial paths at 1/2, 3/4, 1.
    def terms(t, w):
        for a in range(min(t, 5 // w) + 1):
            for b in range(min(t - a, (5 - a * w) // w) + 1):
                yield a * w, (a + b) * w, comb(t, a) * comb(t - a, b) * 2**a

    early = sum(
        comb(n, x) * comb(m, y)
        for x in range(min(n, 2) + 1)
        for y in range(min(m, 1) + 1)
        if x + 2 * y <= 2
    )
    late = sum(
        p * s
        for (a, b, p), (c, d, s) in product(terms(n, 1), terms(m, 2))
        if a + c > 2 and b + d <= 5
    )
    return Fraction(early, 2 ** (n + m)), Fraction(early, 2 ** (n + m)) + Fraction(
        late, 4 ** (n + m)
    )


def low(edges, b):
    # A greedy matching is a lower bound; resolve every ambiguous case by integral flow.
    left_count = Counter()
    r = Counter()
    count = 0
    for a, c in edges:
        if left_count[a] < 2 and r[c] < 2:
            left_count[a] += 1
            r[c] += 1
            count += 1
            if count > b:
                return False
    if len(edges) <= b:
        return True
    g = nx.DiGraph()
    for (a, c), w in Counter(edges).items():
        g.add_edge("s", ("left_count", a), capacity=2)
        g.add_edge(("left_count", a), ("r", c), capacity=w)
        g.add_edge(("r", c), "t", capacity=2)
    return nx.maximum_flow_value(g, "s", "t") <= b


def run(pair):
    uid, d = pair
    d = d.reset_index(drop=True)
    fp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    rows = []
    for seed in P["seeds"]:
        _, ix = split(d, seed)
        t = d.iloc[ix]
        g = pd.factorize(t.scaffold)[0].tolist()
        cl = cluster(
            [fp.GetFingerprint(Chem.MolFromSmiles(s)) for s in t.smiles]
        ).tolist()
        tags = np.random.default_rng(seed + 85000).integers(1, 21, (500, max(g) + 1))
        for threshold in [7, 8, 9]:
            e = (t.pact.to_numpy() >= threshold).astype(int)
            z = Counter(g[i] for i in np.flatnonzero(e))
            ones = sum(x == 1 for x in z.values())
            twos = len(z) - ones
            h = ones + 2 * twos
            p = float(arrival(ones, twos)[1])
            sol = crossing(g, cl, e, 20, 2, 2)
            best = int(e[sol].sum()) if sol is not None else -1
            assert best == mip(e, [(a, {v: (0, 2) for v in set(a)}) for a in (g, cl)])
            edges = [(g[i], cl[i]) for i in np.flatnonzero(e)]

            def reject(row):
                for t, b in ((10, 2), (15, 5)):
                    if low([(a, c) for a, c in edges if row[a] <= t], b):
                        return True
                return False

            stop = sum(reject(row) for row in tags) / len(tags)
            reason = (
                "size"
                if best < 0
                else "raw"
                if e.sum() < 15
                else "cap"
                if h < 15
                else "cross"
                if best < 15
                else "feasible"
            )
            rows.append(
                dict(
                    target=uid,
                    seed=seed,
                    threshold=threshold,
                    raw=int(e.sum()),
                    size=sum(min(2, x) for x in Counter(g).values()),
                    capacity=h,
                    cross_max=best,
                    reason=reason,
                    exact_single=p,
                    sim_cross=stop,
                )
            )
    return rows


if __name__ == "__main__":
    verify_lock()
    assert boundaries()[0].tolist() == [-1, -1, 2, 5]
    for r in pd.read_csv(OUT / "boundary.csv").itertuples():
        assert Fraction(r.exact_risk) == (
            0 if r.look < 10 else arrival(r.ones, r.doubles)[int(r.look == 15)]
        )
    m = json.loads((ROOT / "runs/shortlist_lab/manifest.json").read_text())
    assert hashlib.sha256(DATA.read_bytes()).hexdigest() == m["data_hash"]
    raw = pd.read_parquet(
        DATA,
        columns=[
            "standard_type",
            "censored",
            "pact",
            "scaffold",
            "uniprot_id",
            "inchikey_block1",
            "smiles",
        ],
    )
    ids = pd.read_csv(OUT / "extensions.csv").target.tolist()
    d = raw[
        (raw.standard_type == "IC50") & (raw.censored == 0) & raw.uniprot_id.isin(ids)
    ].dropna()
    d = (
        d[d.scaffold.str.len() > 0]
        .groupby(["uniprot_id", "inchikey_block1"], as_index=False)
        .agg(
            scaffold=("scaffold", "first"),
            pact=("pact", "median"),
            smiles=("smiles", "first"),
            variants=("scaffold", "nunique"),
        )
    )
    with ProcessPoolExecutor(3) as pool:
        rows = [
            x
            for target in pool.map(run, d[d.variants == 1].groupby("uniprot_id"))
            for x in target
        ]
    a = pd.DataFrame(rows)
    a.to_csv(OUT / "stress.csv", index=False)
    print(
        a.groupby(["threshold", "reason"]).agg(
            n=("raw", "size"), one=("exact_single", "mean"), two=("sim_cross", "mean")
        )
    )
    print(
        a[(a["size"] >= 20) & (a.raw >= 15) & (a.capacity < 15)]
        .groupby("threshold")
        .exact_single.agg(["size", "mean"])
    )
