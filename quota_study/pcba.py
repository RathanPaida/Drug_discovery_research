"""Fixed external assay sampling; no local structures leave the machine."""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import defaultdict
from functools import lru_cache
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from design import OUT, verify_lock, audit

SHA = "b429a13ff6310aabb2d5ae1f41ea9d9c025e2c73fbf733cea33a62b4f163db19"
URL = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/pcba.csv.gz"


@lru_cache(maxsize=150000)
def scaffold(sm):
    m = Chem.MolFromSmiles(sm)
    if m is None:
        return None
    return MurckoScaffold.MurckoScaffoldSmiles(mol=m)


def run(j, name, rows):
    RDLogger.DisableLog("rdApp.*")
    results = []
    for i, panel in enumerate(rows):
        groups = defaultdict(lambda: [0, 0])
        selected = 0
        invalid = 0
        for cid, sm, hit in panel:
            group = scaffold(sm)
            if group is None:
                invalid += 1
                continue
            group = group or cid
            groups[group][0] += 1
            groups[group][1] += int(hit)
            selected += 1
            if selected == 1000:
                break
        if selected != 1000:
            raise RuntimeError("insufficient reserve " + name)
        sizes, active = zip(*groups.values())
        for record in audit(sizes, active, 5 * j + i):
            results.append(dict(task=name, panel=i, invalid=invalid, **record))
    path = OUT / "replication" / f"{name}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(results))
    tmp.replace(path)
    return name


def main():
    verify_lock()
    path = OUT / "pcba.csv.gz"
    if not path.exists():
        import requests

        r = requests.get(URL, timeout=180)
        r.raise_for_status()
        if hashlib.sha256(r.content).hexdigest() != SHA:
            raise ValueError("PCBA release mismatch")
        path.write_bytes(r.content)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA
    folder = OUT / "replication"
    folder.mkdir(exist_ok=True)
    columns = list(pd.read_csv(path, nrows=0).columns[:-2])
    d = pd.read_csv(path, dtype={k: "float32" for k in columns}).drop_duplicates(
        "mol_id"
    )
    assert d.mol_id.notna().all() and d.smiles.notna().all() and len(columns) == 128
    print("unique ids", len(d), flush=True)
    available = {}
    with ProcessPoolExecutor(4) as pool:
        jobs = []
        for j, name in enumerate(columns):
            z = d[name].to_numpy()
            ix = np.flatnonzero(np.isfinite(z))
            assert np.isin(z[ix], [0, 1]).all()
            available[name] = len(ix)
            if len(ix) < 1000 or (folder / f"{name}.json").exists():
                continue
            panels = []
            for seed in range(17301, 17306):
                sample = np.random.default_rng(seed).permutation(ix)[:1100]
                panels.append(
                    list(
                        d.iloc[sample][["mol_id", "smiles", name]].itertuples(
                            index=False, name=None
                        )
                    )
                )
            jobs.append(pool.submit(run, j, name, panels))
        for job in as_completed(jobs):
            print(job.result(), flush=True)
    pd.Series(available, name="labelled").rename_axis("task").to_csv(
        OUT / "available.csv"
    )
    allrows = [
        r
        for name, n in available.items()
        if n >= 1000
        for r in json.loads((folder / f"{name}.json").read_text())
    ]
    combined = pd.DataFrame(allrows)
    extra = combined.method.isin(["late", "equal"])
    original = combined[~extra].reset_index(drop=True)
    if (OUT / "panels.csv").exists():
        pd.testing.assert_frame_equal(original, pd.read_csv(OUT / "panels.csv"))
    else:
        original.to_csv(OUT / "panels.csv", index=False)
    combined[extra].to_csv(OUT / "alternatives.csv", index=False)


if __name__ == "__main__":
    main()
