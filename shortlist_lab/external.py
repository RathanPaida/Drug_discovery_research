"""Retrospective audit on the Strasbourg AVE files. Outputs contain no structures."""

import tarfile, json, hashlib
from concurrent.futures import ProcessPoolExecutor
import pandas as pd, numpy as np
from sklearn.ensemble import RandomForestClassifier
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from prepare import OUT
from benchmark import greedy, forecast
from exact import ranks, turnover

SHA = "031703fec8f155a02a7ea0ffc851c0a6e4d57c489756faf9883e8e63a6918ac1"
URL = "https://drugdesign.unistra.fr/LIT-PCBA/Files/AVE_unbiased.tgz"


def run(task, files):
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    rng = np.random.default_rng(32810)

    def rows(split):
        x = []
        for status in ["active", "inactive"]:
            for row in files[status + "_" + split + ".smi"].splitlines():
                if row.strip():
                    sm, cid = row.split()[:2]
                    x.append((sm, cid, int(status == "active")))
        a = pd.DataFrame(x, columns=["sm", "cid", "hit"])
        a = a[~a.cid.duplicated(keep=False) & ~a.sm.duplicated(keep=False)]
        return a.iloc[rng.permutation(len(a))]

    test = rows("V")
    train = rows("T")
    train = train[~train.sm.isin(test.sm) & ~train.cid.isin(test.cid)]
    tr = pd.concat([train[train.hit == 1], train[train.hit == 0].head(4000)])
    # Canonical non-isomeric graph check against training molecules used.
    train_keys = set()
    x = []
    y = []
    for sm, label in zip(tr.sm, tr.hit):
        m = Chem.MolFromSmiles(sm)
        if m is None:
            continue
        key = Chem.MolToSmiles(m, isomericSmiles=False)
        if key in train_keys:
            continue
        train_keys.add(key)
        x.append(gen.GetFingerprintAsNumPy(m))
        y.append(label)
    if len(set(y)) < 2:
        raise ValueError((task, "no binary training set"))
    model = RandomForestClassifier(
        n_estimators=48, min_samples_leaf=2, n_jobs=1, random_state=32810
    )
    model.fit(np.asarray(x), y)
    hits = []
    groups = []
    pred = []
    batch = []
    keys = set()
    overlap = invalid = dupes = 0

    def flush():
        if batch:
            pred.extend(model.predict_proba(np.asarray(batch))[:, 1])
            batch.clear()

    for sm, label in zip(test.sm, test.hit):
        m = Chem.MolFromSmiles(sm)
        if m is None:
            invalid += 1
            continue
        key = Chem.MolToSmiles(m, isomericSmiles=False)
        if key in train_keys:
            overlap += 1
            continue
        if key in keys:
            dupes += 1
            continue
        keys.add(key)
        batch.append(gen.GetFingerprintAsNumPy(m))
        hits.append(label)
        groups.append(MurckoScaffold.MurckoScaffoldSmiles(mol=m) or key)
        if len(batch) >= 2048:
            flush()
    flush()
    order = np.argsort(-np.asarray(pred), kind="stable")
    g = [groups[i] for i in order]
    e = np.asarray(hits, dtype=bool)[order]
    k = 20
    b = np.arange(len(e)) < k
    rows = []
    for c in (1, 2, 4):
        r = ranks(g, b, e, k, c)
        sel = greedy(g, k, c)
        for q in (1, 5, 10, 15):
            rows.append(
                dict(
                    task=task,
                    training=len(y),
                    train_positive=sum(y),
                    n=len(e),
                    invalid=invalid,
                    overlap=overlap,
                    duplicates=dupes,
                    active=sum(hits),
                    scaffolds=len(set(g)),
                    cap=c,
                    quota=q,
                    original=int(e[:k].sum()),
                    capped=int(e[sel].sum()) if sel is not None else None,
                    ceiling=r[2],
                    cause="size"
                    if r[0] < k
                    else "pool"
                    if sum(hits) < q
                    else "cap"
                    if r[2] < q
                    else "attainable",
                    min_changes=turnover(r, k, q),
                )
            )
    estimates = [dict(task=task, **z) for z in forecast(g, e, b, 20, 2, 15, rng)]
    target = OUT / "external" / (task + ".json")
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps([rows, estimates], default=lambda x: x.item()))
    tmp.replace(target)
    return task


def main():
    folder = OUT / "external"
    folder.mkdir(parents=True, exist_ok=True)
    path = OUT / "LIT_AVE.tgz"
    if not path.exists():
        import requests

        r = requests.get(URL, timeout=120)
        r.raise_for_status()
        if hashlib.sha256(r.content).hexdigest() != SHA:
            raise ValueError("unexpected AVE release")
        path.write_bytes(r.content)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA
    tasks = {}
    with tarfile.open(path) as t:
        for f in t:
            if f.name.endswith(".smi"):
                task, name = f.name.split("/")
                if not task.replace("_", "").isalnum():
                    raise ValueError(task)
                tasks.setdefault(task, {})[name] = t.extractfile(f).read().decode()
    assert len(tasks) == 15
    with ProcessPoolExecutor(5) as pool:
        futures = [
            pool.submit(run, u, t)
            for u, t in tasks.items()
            if not (folder / (u + ".json")).exists()
        ]
        for job in futures:
            print(job.result(), flush=True)
    tables = [json.loads((folder / (u + ".json")).read_text()) for u in tasks]
    for j, name in enumerate(["external_audit", "external_forecast"]):
        pd.DataFrame([r for data in tables for r in data[j]]).to_csv(
            OUT / (name + ".csv"), index=False
        )


if __name__ == "__main__":
    main()
