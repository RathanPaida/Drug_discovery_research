"""Aggregate local study results. No compound identities in exported tables."""

import json
import numpy as np, pandas as pd
from prepare import OUT, P
from benchmark import greedy
from exact import ranks


def bootstrap(df):
    """Resample whole targets with all five folds together."""
    df = df.copy()
    df["blocked"] = df.failed & (df.cause != "attainable")
    df["repair_hit"] = df.capped >= df.q
    df["retrievable"] = (df.cause == "attainable") & ~df.repair_hit
    df["oracle_gap"] = df.capacity - df.capped
    rng = np.random.default_rng(8794)
    z = (
        df.groupby("target")[
            ["failed", "blocked", "repair_hit", "retrievable", "oracle_gap"]
        ]
        .mean()
        .to_numpy()
    )
    sims = z[rng.integers(0, len(z), (3000, len(z)))].mean(axis=1)
    out = {}
    for i, name in enumerate(
        ["failed", "blocked", "repair_hit", "retrievable", "oracle_gap"]
    ):
        out[name] = z[:, i].mean()
        out[name + "_lo"], out[name + "_hi"] = np.quantile(sims[:, i], [0.025, 0.975])
    out["total_failed"] = int(df.failed.sum())
    out["total_blocked"] = int(df.blocked.sum())
    return out


def policies():
    rows = []
    for uid in json.loads((OUT / "manifest.json").read_text())["targets"]:
        df = pd.read_parquet(OUT / "folds" / (uid + ".parquet"))
        for seed, t in df.groupby("seed"):
            t = t.sort_values("rf", ascending=False, kind="stable")
            rng = np.random.default_rng(seed)
            # Three acquisition policies on the same measured universe. No generator claim.
            diverse = []
            for _, ix in t.groupby("scaffold", sort=False):
                diverse.append(t.index.get_indexer(ix.index))
            diverse = [
                idx[j]
                for j in range(max(map(len, diverse)))
                for idx in diverse
                if j < len(idx)
            ]
            for policy, idx in [
                ("uniform", rng.permutation(len(t))),
                ("score", np.arange(len(t))),
                ("round_robin", diverse),
            ]:
                subset = t.iloc[sorted(idx[:60])]
                for threshold in [7, 8, 9]:
                    e = subset.pact.to_numpy() >= threshold
                    k = 20
                    c = 2
                    q = 15
                    gs = subset.scaffold.tolist()
                    r = ranks(gs, np.arange(60) < k, e, k, c)
                    g = greedy(gs, k, c)
                    rows.append(
                        dict(
                            target=uid,
                            seed=seed,
                            policy=policy,
                            threshold=threshold,
                            available=int(e.sum()),
                            feasible=r[0] >= k,
                            capacity=r[2],
                            missed=e[:k].sum() < q,
                            attained=int(e[g].sum()) if g is not None else None,
                            impossible=r[0] < k or r[2] < q,
                        )
                    )
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "policies.csv", index=False)
    d.groupby(["threshold", "policy"])[
        ["available", "feasible", "capacity", "missed", "attained", "impossible"]
    ].mean().to_csv(OUT / "policy_summary.csv")


def main():
    a = pd.read_csv(OUT / "audit.csv")
    assert len(a) == 16200
    result = []
    for key, df in a.groupby(["ranker", "group", "c", "q"]):
        result.append(dict(zip(["ranker", "group", "c", "q"], key), **bootstrap(df)))
    pd.DataFrame(result).to_csv(OUT / "bootstrap.csv", index=False)
    primary = a.query('ranker=="rf" and group=="scaffold" and c==2 and q==15')
    print(bootstrap(primary))
    z = pd.read_csv(OUT / "comparisons.csv")
    assert len(z) == 200
    z.filter(regex="_ms$").agg(["count", "median", "mean"]).T.to_csv(OUT / "timing.csv")
    stats = []
    for name in [
        "weak",
        "matroid",
        "cap_milp",
        "weak_binary",
        "ipf",
        "gpdiv",
        "opdiv",
        "graph_milp",
        "cross",
        "oracle",
        "expected",
        "safe",
    ]:
        h = z[name + "_hits"]
        stats.append(
            dict(
                method=name,
                complete=h.count(),
                mean_hits_completed=h.mean(),
                met_quota=(h >= 15).sum(),
                mean_score=z[name + "_score"].mean(),
            )
        )
    pd.DataFrame(stats).to_csv(OUT / "method_summary.csv", index=False)
    f = pd.read_csv(OUT / "forecast.csv")
    f["wrong_stop"] = f.stop & ~f.impossible
    f["wrong_guarantee"] = f.guaranteed & f.impossible
    f.groupby(["group", "fraction"])[
        [
            "covered",
            "stop",
            "guaranteed",
            "capacity_error",
            "wrong_stop",
            "wrong_guarantee",
        ]
    ].mean().to_csv(OUT / "forecast_summary.csv")
    print(
        "joint band coverage",
        f.groupby(["target", "seed", "group"]).covered.all().mean(),
    )
    # Predictive link with matched pools. Do not use full-pool labels for the policy.
    first = f[f.fraction == 0.25].merge(
        a.query('ranker=="rf" and c==2 and q==15'),
        on=["target", "seed", "group", "ranker"],
    )
    first["forecast_limit"] = first.E_hat.clip(upper=P["k"])
    first.groupby("group")[["forecast_limit", "capacity", "capped"]].corr(
        method="spearman"
    ).to_csv(OUT / "predictive.csv")
    policies()
    rl = pd.DataFrame(
        json.loads(x.read_text()) for x in sorted((OUT / "rl").glob("*.json"))
    )
    if len(rl) == 15:
        rl.to_csv(OUT / "intervention.csv", index=False)
        print(rl.pivot(index="seed", columns="arm", values="capacity"))


if __name__ == "__main__":
    main()
