"""Run on prepared out-of-fold scores. All label-aware quantities are retrospective oracles."""

import json, math, time
import pandas as pd
import numpy as np
from prepare import OUT, P
from exact import ranks, turnover, score_table, pareto, blocks


def greedy(groups, k, c):
    used = {}
    out = []
    for i, g in enumerate(groups):
        if used.get(g, 0) < c:
            out.append(i)
            used[g] = used.get(g, 0) + 1
            if len(out) == k:
                return out
    return None


def forecast(groups, e, b, k, c, q, rng):
    # Sample whole groups without replacement. Group sizes and the original list are known.
    # Columns N,E,A,U sum group capacities, eligible, overlap and free additions.
    rows = []
    for idx in blocks(groups).values():
        a = int((b[idx] & e[idx]).sum())
        h = int(e[idx].sum())
        old = int(b[idx].sum())
        rows.append(
            [min(c, len(idx)), min(c, h), min(c, a), min(h - a, max(0, c - old))]
        )
    z = np.array(rows)[rng.permutation(len(rows))]
    G = len(z)
    total = z.sum(axis=0)
    cap = total[0]
    for frac in [0.1, 0.25, 0.5, 0.75, 1.0]:
        m = math.ceil(G * frac)
        seen = z[:m].sum(axis=0)
        # Union bound over 3 unknown sums and all 5 looks. Known N has zero width.
        radius = G * c * np.sqrt(np.log(2 * 3 * 5 / 0.05) / (2 * m))
        low = np.maximum(seen, seen * G / m - radius)
        high = np.minimum(seen + cap - seen[0], seen * G / m + radius)
        est = np.clip(seen * G / m, low, high)
        est[0] = low[0] = high[0] = cap
        out = dict(
            fraction=frac,
            sampled_groups=m,
            groups=G,
            covered=bool(((low <= total) & (total <= high)).all()),
            impossible=bool(cap < k or total[1] < q),
            stop=bool(cap < k or high[1] < q),
            guaranteed=bool(cap >= k and low[1] >= q),
            capacity_error=abs(min(k, est[1]) - min(k, total[1])),
        )
        for i, key in enumerate("NEAU"):
            out.update(
                {
                    key: total[i],
                    key + "_hat": est[i],
                    key + "_lo": low[i],
                    key + "_hi": high[i],
                }
            )
        yield out


def analyze(uid):
    data = pd.read_parquet(OUT / "folds" / (uid + ".parquet"))
    rows = []
    front = []
    casts = []
    k = P["k"]
    b = np.arange(P["pool"]) < k
    for seed, fold in data.groupby("seed"):
        for name in P["rankers"]:
            df = fold.sort_values(name, ascending=False, kind="stable")
            scores = df[name].to_numpy()
            e = df.active.to_numpy(bool)
            hit = int(e[:k].sum())
            for label in P["groups"]:
                gs = df[label].tolist()
                base = dict(target=uid, seed=seed, ranker=name, group=label)
                for c in P["caps"]:
                    idx = greedy(gs, k, c)
                    r = ranks(gs, b, e, k, c)
                    got = int(e[idx].sum()) if idx is not None else None
                    if got is not None:
                        assert got <= r[2]
                    for q in P["quotas"]:
                        cause = (
                            "size"
                            if r[0] < k
                            else "pool"
                            if e.sum() < q
                            else "cap"
                            if r[2] < q
                            else "attainable"
                        )
                        rows.append(
                            dict(
                                **base,
                                c=c,
                                q=q,
                                n_active=e.sum(),
                                original=hit,
                                capped=got,
                                capacity=r[2],
                                cause=cause,
                                failed=hit < q,
                                min_changes=turnover(r, k, q),
                                greedy_score=scores[idx].sum()
                                if idx is not None
                                else np.nan,
                            )
                        )
                if name != "rf":
                    continue
                c = P["cap"]
                q = P["quota"]
                r = ranks(gs, b, e, k, c)
                for x in forecast(
                    gs,
                    e,
                    b,
                    k,
                    c,
                    q,
                    np.random.default_rng(
                        [seed, sum(map(ord, uid)), P["groups"].index(label)]
                    ),
                ):
                    casts.append(dict(**base, **x))
                start = time.perf_counter()
                dp = score_table(gs, b, e, scores, k, c)
                # Sum-order noise must not turn ties into frontier points.
                choices = pareto(np.round(dp, 10))
                elapsed = time.perf_counter() - start
                for quota in range(k + 1):
                    good = np.flatnonzero(np.isfinite(dp[:, quota:]).any(axis=1))
                    if (int(good[0]) if len(good) else None) != turnover(r, k, quota):
                        raise AssertionError((uid, seed, label, quota))
                for d, h in choices:
                    front.append(
                        dict(
                            **base,
                            changes=d,
                            hits=h,
                            score=dp[d, h],
                            lost=scores[:k].sum() - dp[d, h],
                            seconds=elapsed,
                        )
                    )
    return rows, front, casts


def main():
    targets = json.loads((OUT / "manifest.json").read_text())["targets"]
    for target in targets:
        file = OUT / (target + ".json")
        if not file.exists():
            rows = analyze(target)
            tmp = file.with_suffix(".tmp")
            tmp.write_text(json.dumps(rows, default=lambda x: x.item()))
            tmp.replace(file)
        print(target, flush=True)
    data = [json.loads((OUT / (u + ".json")).read_text()) for u in targets]
    for j, name in enumerate(["audit", "frontier", "forecast"]):
        frame = pd.DataFrame([x for d in data for x in d[j]])
        frame.to_csv(OUT / (name + ".csv"), index=False)


if __name__ == "__main__":
    main()
