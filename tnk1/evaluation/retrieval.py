"""Descriptive early retrieval on scaffold-held-out TNK1 development observations."""
import numpy as np
import pandas as pd

BUDGET = 3
ACTIVE_ABOVE = 6.0
DISTANT_BELOW = 0.65


def training_similarity(rows):
    """One common support measure against the other folds' exact TNK1 structures."""
    from rdkit import Chem, DataStructs
    from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

    if (rows.empty or rows.fold.nunique() < 2 or rows.row.duplicated().any()
            or rows[["key", "smiles", "scaffold", "fold", "assay"]].isna().any().any()
            or rows.assign(assay=rows.assay.str.strip().str.upper()).duplicated(["key", "assay"]).any()):
        raise ValueError("Incomplete or duplicate development observations")
    for column in ("key", "scaffold", "smiles"):
        if rows.groupby(column).fold.nunique().gt(1).any():
            raise ValueError(f"{column} crosses development folds")
    gen = GetMorganGenerator(radius=2, fpSize=2048)
    fps = []
    for smi in rows.smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is None or not mol.GetNumAtoms():
            raise ValueError("Invalid development structure")
        fps.append(gen.GetFingerprint(mol))
    values = np.empty(len(rows))
    for fold in rows.fold.unique():
        test = rows.fold.to_numpy() == fold
        reference = [fps[i] for i in np.flatnonzero(~test)]
        for i in np.flatnonzero(test):
            values[i] = max(DataStructs.BulkTanimotoSimilarity(fps[i], reference))
    return values


def expected_hits(scores, active, k):
    """Average over random tie breaks at the last selected rank."""
    boundary = np.partition(scores, -k)[-k]
    above, tied = scores > boundary, scores == boundary
    return float(active[above].sum() + (k - above.sum()) * active[tied].mean())


def panel_coverage(rows, measurements, panel, margin):
    """Count like-for-like exact comparisons. Unmeasured targets give no positive evidence."""
    if not panel or len(panel) != len(set(panel)) or not np.isfinite(margin):
        raise ValueError("Invalid selectivity panel or margin")
    off = measurements.loc[
        measurements.inchikey_block1.isin(rows.key) & measurements.uniprot_id.isin(panel)
        & measurements.censored.eq(0),
        ["inchikey_block1", "uniprot_id", "standard_type", "smiles", "pact"]].copy()
    off["endpoint"] = off.standard_type.astype("string").str.strip().str.upper()
    results = []
    for endpoint in ("IC50", "KD"):
        target = rows[rows.assay.str.strip().str.upper() == endpoint]
        same = off[off.endpoint == endpoint]
        # Require the same stored structure as well as connectivity to avoid
        # attributing a different stereoisomer's off-target result to the query.
        pairs = pd.MultiIndex.from_arrays([target.key, target.smiles],
                                          names=["inchikey_block1", "smiles"])
        if same.empty:
            wide = pd.DataFrame(index=pairs, columns=panel, dtype=float)
        else:
            wide = same.pivot_table(index=["inchikey_block1", "smiles"], columns="uniprot_id",
                                    values="pact", aggfunc="median", observed=True)
            wide = wide.reindex(index=pairs, columns=panel)
        complete = wide.notna().all(axis=1).to_numpy()
        observed = wide.notna().any(axis=1).to_numpy()
        best_off = wide.max(axis=1).to_numpy(dtype=float, na_value=np.nan)
        y = target.y.to_numpy(float)
        passes = (y - best_off) >= margin
        results.append(dict(assay=endpoint, n=len(target), n_any=int(observed.sum()),
                            n_complete=int(complete.sum()), n_complete_meeting_margin=int((complete & passes).sum()),
                            n_complete_active_and_selective=int((complete & passes & (y > ACTIVE_ABOVE)).sum()),
                            n_incomplete=int((~complete).sum()),
                            per_target={t: int(wide[t].count()) for t in panel}))
    return {"margin": float(margin), "results": results,
            "scope": "Exact matching endpoint and stored structure. Assay conditions may differ."}


def summarize(rows, models):
    """Use a separate budget per fold. Never rank scores across different fits."""
    if not np.isfinite(rows[["y", "train_similarity", *models]].to_numpy(float)).all():
        raise ValueError("Missing or nonfinite labels, similarities or scores")
    if not rows.train_similarity.between(0, 1).all():
        raise ValueError("Invalid training similarity")
    endpoint = rows.assay.str.strip().str.upper()
    reports = []
    for assay in ("IC50", "KD"):
        observations = rows[endpoint == assay]
        for stratum in ("all", "distant"):
            eligible = observations
            if stratum == "distant":
                eligible = observations[observations.train_similarity < DISTANT_BELOW]
            by_fold = []
            for f in sorted(rows.fold.unique()):
                group = eligible[eligible.fold == f]
                n = len(group)
                active = group.y.to_numpy(float) > ACTIVE_ABOVE
                positives = int(active.sum())
                entry = dict(fold=int(f), n=n, n_scaffolds=int(group.scaffold.nunique()),
                             positives=positives, ranked=n > BUDGET)
                if n > BUDGET:
                    entry["random_hits"] = BUDGET * positives / n
                    entry["hits"] = {model: expected_hits(group[model].to_numpy(float), active, BUDGET)
                                     for model in models}
                by_fold.append(entry)
            ranked = [r for r in by_fold if r["ranked"]]
            total = BUDGET * len(ranked)
            random = sum(r["random_hits"] for r in ranked)
            metrics = {}
            for model in models:
                hits = sum(r["hits"][model] for r in ranked)
                metrics[model] = dict(hits=hits if total else None,
                                      precision=hits / total if total else None,
                                      enrichment=hits / random if random else None)
            reports.append(dict(assay=assay, stratum=stratum, n=len(eligible),
                                n_ranked_folds=len(ranked), budget_used=total,
                                random_hits=random if total else None, models=metrics, folds=by_fold))
    return reports
