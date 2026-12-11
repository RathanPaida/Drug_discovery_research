"""Sec 8.1 step 8.4: stratified 40-compound batch (16 exploit / 12 explore / 8 novel-scaffold / 4 control) over
Butina clusters with at most 2 analogs per cluster."""
from __future__ import annotations
import numpy as np
import pandas as pd
from ..utils.validation import flags, numbers, require_columns


def butina_clusters(fps_or_smiles, cutoff=0.40) -> np.ndarray:
    """Butina sphere-exclusion on Morgan(r=2, 2048) Tanimoto distance; returns cluster id per molecule.
    cutoff=0.40 distance <=> similarity >= 0.60 to the centroid."""
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.ML.Cluster import Butina
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in fps_or_smiles]
    d = []
    for i in range(1, len(fps)):
        d.extend(1 - np.array(DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])))
    cl = Butina.ClusterData(d, len(fps), cutoff, isDistData=True)
    ids = np.zeros(len(fps), int)
    for c, members in enumerate(cl):
        ids[list(members)] = c                    # members[0] is the centroid
    return ids


def select_batch(pool: pd.DataFrame, n=None, max_per_cluster=2, known_scaffolds=(), seed=0, exploit_min_sel=1.5, explore_min_mu=6.3) -> pd.DataFrame:
    """pool columns: smiles, cluster, scaffold, mu, sigma_epi, mu_sel, ei, ucb, lcb, passes_filters (bool),
    rf_pred (optional, for control). Returns the batch with a `batch_slice` column.
    Reserve controls at random from the eligible pool before ranking other arms.
    All arms share a single per-cluster cap and molecule exclusion set."""
    if n is None:
        n = dict(exploit=16, explore=12, novel=8, control=4)
    if (set(n) != {"exploit", "explore", "novel", "control"}
            or any(type(k) is not int or k < 0 for k in n.values())
            or type(max_per_cluster) is not int or max_per_cluster < 1
            or not np.isfinite([exploit_min_sel, explore_min_mu]).all()):
        raise ValueError("Invalid batch quotas, thresholds or cluster cap")
    require_columns(pool, ["smiles", "cluster", "scaffold", "passes_filters"])
    pool = pool.loc[flags(pool.passes_filters)].reset_index(drop=True)
    identity = "inchikey_block1" if "inchikey_block1" in pool else "smiles"
    if (pool[["smiles", "cluster", identity]].isna().any().any()
            or pool[identity].astype(str).str.strip().eq("").any()):
        raise ValueError("Missing structure identity or cluster")
    used, per_cluster, chosen = set(), {}, []
    known = set(known_scaffolds)
    batch_scaf = set()

    if "mu" not in pool.columns and "mu_tnk1" in pool.columns:
        pool["mu"] = pool["mu_tnk1"]
    require_columns(pool, ["mu", "mu_sel", "lcb", "ucb", "ei"])
    for field in ("mu", "mu_sel", "lcb", "ucb", "ei"):
        pool[field] = numbers(pool[field])

    def take(cands: pd.DataFrame, k, label):
        got = 0
        for idx, r in cands.iterrows():
            if got >= k: break
            if r[identity] in used or per_cluster.get(r.cluster, 0) >= max_per_cluster: continue
            if label == "DIVERSITY":
                if r.scaffold in batch_scaf:
                    continue
                batch_scaf.add(r.scaffold)
            used.add(r[identity]); per_cluster[r.cluster] = per_cluster.get(r.cluster, 0) + 1
            chosen.append((idx, label)); got += 1
        return got

    # Sampling the leftovers as controls biases the comparison against controls.
    ctrl = pool.drop_duplicates(identity).sample(frac=1.0, random_state=seed)
    take(ctrl, n["control"], "CONTROL")
    n_control = len(chosen)
    exploit_pool = pool[pool.mu_sel >= exploit_min_sel].sort_values("lcb", ascending=False, kind="stable")
    take(exploit_pool, n["exploit"], "EXPLOIT")

    explore_pool = pool[pool.mu >= explore_min_mu].sort_values("ei", ascending=False, kind="stable")
    take(explore_pool, n["explore"], "EXPLORE")

    # centroids of Murcko scaffolds not represented in the training/in-house data or in the batch so far
    batch_scaf.update(pool.at[i, "scaffold"] for i, _ in chosen)
    nov = pool[pool.scaffold.notna() & ~pool.scaffold.isin(known | batch_scaf)]
    nov = nov.sort_values("ucb", ascending=False, kind="stable")
    take(nov, n["novel"], "DIVERSITY")
    chosen = chosen[n_control:] + chosen[:n_control]  # Keep contract order stable.
    out = pool.loc[[i for i, _ in chosen]].copy(); out["batch_slice"] = [l for _, l in chosen]
    return out
