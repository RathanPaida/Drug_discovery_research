"""Unused kinase targets, fixed calibration partition, constrained extensions."""

from design import OUT, ROOT, verify_lock
from prepare import DATA, P, split, cluster
from exact import score_table, nested_table, crossing
import json
import hashlib
from collections import Counter
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import csr_matrix
from concurrent.futures import ProcessPoolExecutor, as_completed


def greedy(groups, k, c):
    counts = Counter()
    chosen = []
    for i, g in enumerate(groups):
        if counts[g] < c:
            counts[g] += 1
            chosen.append(i)
            if len(chosen) == k:
                break
    return chosen


def baseline(groups, name, seed):
    if name == "score":
        return list(range(60))
    if name == "uniform":
        return sorted(np.random.default_rng(seed).permutation(len(groups))[:60])
    if name == "cap_first":
        chosen = greedy(groups, 60, 2)
        return sorted(
            (chosen + [i for i in range(len(groups)) if i not in chosen])[:60]
        )
    order = {}
    count = Counter()

    def rank(i):
        g = groups[i]
        count[g] += 1
        return count[g], order.setdefault(g, i)

    return sorted(sorted(range(len(groups)), key=rank)[:60])


def evaluate(groups, e):
    k = 20
    q = 15
    hit = int(e[:k].sum())
    total = int(e.sum())
    picked = greedy(groups, k, 2)
    maximum = min(
        k, sum(min(2, z) for z in Counter(g for g, v in zip(groups, e) if v).values())
    )
    reason = (
        "size"
        if len(picked) < k
        else "raw"
        if total < q
        else "cap"
        if maximum < q
        else "attainable"
    )
    observed = int(e[picked].sum()) if len(picked) == k else -1
    return dict(
        original=hit,
        capped=observed,
        raw=total,
        ceiling=maximum,
        reason=reason,
        ranking_failure=bool(reason == "attainable" and observed < q),
    )


def mip(w, partitions):
    rows = [np.ones(len(w))]
    low = [20]
    high = [20]
    for keys, limits in partitions:
        for g, (lo, hi) in limits.items():
            rows.append([x == g for x in keys])
            low.append(lo)
            high.append(hi)
    res = milp(
        -w.astype(float),
        integrality=1,
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(csr_matrix(rows), low, high),
        options={"mip_rel_gap": 0.0},
    )
    if res.status == 2:
        return -1
    if not res.success:
        raise ValueError(res.message)
    return int(round(-res.fun))


def extensions(df, similarity):
    exact = df.scaffold.tolist()
    group = df.generic.tolist()
    paths = list(zip(group, exact))
    score = np.rint(1e5 * df.rf).to_numpy(int)
    grade = (df.pact.to_numpy() >= 7).astype(int) + (df.pact.to_numpy() >= 8).astype(
        int
    )
    b = np.arange(len(df)) < 20
    # Data-independent constraints based on sizes and scaffold identities only.
    sizes = Counter(exact)
    mandatory = set(sorted(sizes)[:3])
    limits = {g: (int(g in mandatory), 1 + int(n >= 3)) for g, n in sizes.items()}
    genlims = {g: (0, 3) for g in set(group)}
    bounds = {(g,): v for g, v in genlims.items()}
    bounds.update({p: limits[p[1]] for p in paths})
    dp = score_table(
        exact,
        b,
        grade == 2,
        score,
        20,
        {g: h for g, (lower, h) in limits.items()},
        {g: lower for g, (lower, h) in limits.items()},
    )
    nested = nested_table(paths, b, grade, score, 20, bounds)
    cross = crossing(exact, similarity, score, 20, 2, 2)
    test = {
        "variable": int(dp.max()) if np.isfinite(dp).any() else -1,
        "nested": max(nested.values(), default=-1),
        "graded": max((h for d, h in nested), default=-1),
        "crossing": int(score[cross].sum()) if cross is not None else -1,
    }
    specs = [(exact, limits), (group, genlims)]
    truth = {
        "variable": mip(score, specs[:1]),
        "nested": mip(score, specs),
        "graded": mip(grade, specs),
        "crossing": mip(
            score, [(v, {g: (0, 2) for g in set(v)}) for v in [exact, similarity]]
        ),
    }
    assert test == truth, (test, truth)
    return test


def reliability(p, e, g):
    bins = np.minimum((p * 10).astype(int), 9)
    ece = sum(abs((p[bins == j] - e[bins == j]).sum()) for j in range(10)) / len(e)
    # Ranking by estimated probability maximizes the sum under a partition cap.
    idx = greedy(g, 20, 2)
    mean = p[idx].sum()
    return dict(
        brier=float(np.mean((p - e) ** 2)),
        logloss=log_loss(e, p, labels=[0, 1]),
        ece=ece,
        expected=bool(len(idx) == 20 and mean >= 15),
        safe=bool(len(idx) == 20 and mean >= 14 + np.sqrt(10 * np.log(10))),
        observed=bool(len(idx) == 20 and e[idx].sum() >= 15),
    )


def run(uid, d):
    d = d.reset_index(drop=True)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    fp = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in d.smiles]
    X = np.asarray(fp, dtype=np.uint8)
    y = (d.pact.to_numpy() >= 8).astype(int)
    d["generic"] = [
        Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(Chem.MolFromSmiles(s)))
        for s in d.scaffold
    ]
    rows = []
    measures = []
    extra = []
    for seed in P["seeds"]:
        tr, te = split(d, seed)
        groups = d.scaffold.to_numpy()
        ordered = np.random.default_rng(seed + 990).permutation(np.unique(groups[tr]))
        mask = np.isin(groups[tr], ordered[: max(1, len(ordered) // 5)])
        fit, cal = tr[~mask], tr[mask]
        assert not set(groups[fit]) & set(groups[cal]) and len(fit)
        model = RandomForestClassifier(
            n_estimators=48, min_samples_leaf=2, n_jobs=1, random_state=seed
        )
        if len(set(y[fit])) < 2:
            raw = np.full(len(te), float(y[fit][0]))
            p = raw
            fallback = True
        else:
            model.fit(X[fit], y[fit])
            raw = model.predict_proba(X[te])[:, 1]
            fallback = len(set(y[cal])) < 2
            if fallback:
                p = raw
            else:
                z = model.predict_proba(X[cal])[:, 1]
                platt = LogisticRegression(C=1.0, solver="lbfgs").fit(
                    z[:, None], y[cal]
                )
                p = platt.predict_proba(raw[:, None])[:, 1]
        for name, prob in [("raw", raw), ("calibrated", p)]:
            ix = np.argsort(-prob, kind="stable")
            measures.append(
                dict(
                    target=uid,
                    seed=seed,
                    method=name,
                    fallback=bool(fallback),
                    n_fit=len(fit),
                    n_cal=len(cal),
                    **reliability(prob[ix], y[te[ix]], groups[te[ix]]),
                )
            )
        ix = te[np.argsort(-raw, kind="stable")]
        df = d.iloc[ix].copy()
        df["rf"] = np.sort(raw)[::-1]
        if seed == 42:
            extra.append(
                dict(
                    target=uid, **extensions(df, cluster([fp[j] for j in ix]).tolist())
                )
            )
        g = groups[ix].tolist()
        for policy in ["full", "uniform", "score", "round_robin", "cap_first"]:
            sub = list(range(200)) if policy == "full" else baseline(g, policy, seed)
            for threshold in [7, 8, 9]:
                e = df.pact.to_numpy()[sub] >= threshold
                rows.append(
                    dict(
                        target=uid,
                        seed=seed,
                        policy=policy,
                        threshold=threshold,
                        **evaluate([g[i] for i in sub], e),
                    )
                )
    file = OUT / "kinase" / f"{uid}.json"
    tmp = file.with_suffix(".tmp")
    tmp.write_text(json.dumps([rows, measures, extra], default=lambda x: x.item()))
    tmp.replace(file)
    return uid


def main():
    verify_lock()
    folder = OUT / "kinase"
    folder.mkdir(exist_ok=True)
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
    d = raw[
        (raw.standard_type == "IC50")
        & (raw.censored == 0)
        & (~raw.uniprot_id.isin(m["targets"]))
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
    d = d[d.variants == 1]
    q = (
        d.assign(pos=d.pact >= 7, neg=d.pact < 7)
        .groupby("uniprot_id")
        .agg(
            n=("pact", "size"),
            groups=("scaffold", "nunique"),
            pos=("pos", "sum"),
            neg=("neg", "sum"),
        )
    )
    targets = q.query(
        "n>=1000 and groups>=100 and pos>=100 and neg>=100"
    ).index.tolist()
    assert len(targets) == 48 and not set(targets) & set(m["targets"])
    with ProcessPoolExecutor(3) as pool:
        jobs = [
            pool.submit(run, x, d[d.uniprot_id == x])
            for x in targets
            if not (folder / f"{x}.json").exists()
        ]
        for job in as_completed(jobs):
            print(job.result(), flush=True)
    data = [json.loads((folder / f"{x}.json").read_text()) for x in targets]
    for j, name in enumerate(["acquisition", "calibration", "extensions"]):
        pd.DataFrame([r for task in data for r in task[j]]).to_csv(
            OUT / f"{name}.csv", index=False
        )


if __name__ == "__main__":
    main()
