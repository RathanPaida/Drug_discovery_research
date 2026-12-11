"""Validate measured returns and evaluate the frozen contract before extending the dataset."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .contract import COLUMNS, SLICES, validate_contract
from ..utils.common import sha256_file
from ..utils.validation import flags, numbers, require_columns
from ..uq.metrics import rmse, spearman


def attach_contract(results, folder, cycle, dataset_sha=None, *, censor_tau=None):
    """Match each returned ID once. Only the issued contract supplies predictions."""
    folder = Path(folder)
    path = folder / "contract_to_team_b.csv"
    stamp = folder / "contract_manifest.json"
    if not stamp.exists() and dataset_sha is not None:
        raise ValueError("Missing frozen contract manifest")
    if stamp.exists():
        record = json.loads(stamp.read_text())
        if censor_tau is not None and record.get("censor_tau", censor_tau) != censor_tau:
            raise ValueError("Censoring bound changed after selection")
        if record["sha256"] != sha256_file(path) or (dataset_sha and record["dataset"] != dataset_sha):
            raise ValueError("Contract or source dataset changed after selection")
    contract = pd.read_csv(path)
    validate_contract(contract)
    if contract.inchikey.str[:14].duplicated().any():
        raise ValueError("Repeated structure in the frozen contract")
    if not contract.cycle_id.eq(cycle).all():
        raise ValueError("Contract belongs to another cycle")
    require_columns(results, ["compound_id", "purity_pct", "censored", "pact"])
    ids = results.compound_id
    if ids.duplicated().any() or not ids.isin(contract.compound_id).all():
        raise ValueError("Duplicate or unknown returned compound ID")
    frozen = contract.set_index("compound_id").loc[ids.tolist()].reset_index()
    out = results.reset_index(drop=True).copy()
    for key in COLUMNS + ["scaffold", "prediction_endpoint", "predicted_pic50", "pred_mu_sel", "sa_score", "qed_score",
                          "tox_herg_prob", "tox_ames_prob"]:
        if key not in frozen:
            if key in out and key.startswith("pred"):
                raise ValueError(f"Returned {key} was not issued in the frozen contract")
            continue
        if key in out:
            if (key.startswith("pred") and key != "prediction_endpoint") or key in {"cycle_id", "sa_score", "qed_score", "tox_herg_prob", "tox_ames_prob"}:
                match = np.allclose(numbers(out[key]), numbers(frozen[key]), rtol=1e-7, atol=1e-8)
            else:
                match = out[key].eq(frozen[key]).fillna(False).all()
            if not match:
                raise ValueError(f"Returned {key} differs from frozen contract")
        out[key] = frozen[key]
    return out


def validate_returns(results, censor_tau=5.0):
    """The assay protocol defines censored pActivity values as upper bounds."""
    r = results.copy()
    require_columns(r, ["batch_slice", "pact", "purity_pct", "censored"])
    if not r.batch_slice.isin(SLICES).all():
        raise ValueError("Missing or unrecognized batch slice")
    if "compound_id" in r and (r.compound_id.isna().any() or r.compound_id.duplicated().any()
                               or r.compound_id.astype(str).str.strip().eq("").any()):
        raise ValueError("Missing or duplicate compound ID")
    for field in ("assay_type", "standard_type"):
        if field in r and not r[field].astype(str).str.strip().str.upper().eq("IC50").all():
            raise ValueError("IC50 reporting cannot pool other assay types")
    r["purity_pct"] = numbers(r.purity_pct, low=0, high=100)
    r["censored"] = flags(r.censored).astype(int)
    if not np.isfinite(censor_tau) or censor_tau <= 0:
        raise ValueError("Invalid censoring bound")
    r["pact"] = numbers(r.pact.astype(object).mask(r.censored.eq(1) & r.pact.isna(), censor_tau))
    if (r.pact <= 0).any():
        raise ValueError("Expected a measured positive pActivity or censoring bound")
    return r


def save_cycle_returns(source, folder):
    """Preserve the input exactly for Stage 9. Never silently replace a prior return."""
    source = Path(source)
    dest = Path(folder) / "results.csv"
    if dest.exists():
        if sha256_file(dest) != sha256_file(source):
            raise FileExistsError(f"Conflicting results for the same cycle: {dest}")
    else:
        with dest.open("xb") as stream:
            stream.write(source.read_bytes())
    return dest


def count_hits(group, threshold):
    # IC50 below the stated concentration means pIC50 strictly above its threshold.
    exact = group.censored.eq(0)
    resolved = exact | group.pact.le(threshold)
    return int((exact & group.pact.gt(threshold)).sum()), int(resolved.sum())


def evaluate_prospective(results: pd.DataFrame, calibrator=None, censor_tau=5.0) -> dict:
    r = validate_returns(results, censor_tau)
    r = r[r.purity_pct >= 95].copy()
    for key in ("pred_mu_tnk1", "pred_ci90_low", "pred_ci90_high"):
        r[key] = numbers(r[key])
    if not r.pred_mu_tnk1.between(r.pred_ci90_low, r.pred_ci90_high).all():
        raise ValueError("Invalid prediction intervals")
    ex = r[r.censored == 0]
    inside = ex.pact.between(ex.pred_ci90_low, ex.pred_ci90_high)

    def counts(g):
        h1, n1 = count_hits(g, 6.0)
        h2, n2 = count_hits(g, 7.0)
        return dict(n=len(g), hit_1uM=h1, n_1uM=n1, hit_100nM=h2, n_100nM=n2)

    return {**counts(r), "n_exact": len(ex), "n_excluded_purity": len(results) - len(r),
            "rmse": rmse(ex.pact, ex.pred_mu_tnk1) if len(ex) else np.nan,
            "spearman": spearman(ex.pact, ex.pred_mu_tnk1) if len(ex) > 2 else np.nan,
            "cov90_actual": float(inside.mean()) if len(ex) else np.nan,
            "by_slice": {key: counts(g) for key, g in r.groupby("batch_slice", observed=True)}}


def to_training_rows(results: pd.DataFrame, inhouse_weight=3.0, tnk1_uniprot="Q13470", censor_tau=5.0):
    from ..data.standardize import standardize_smiles
    if not np.isfinite(inhouse_weight) or inhouse_weight <= 0:
        raise ValueError("Invalid in-house sample weight")
    r = validate_returns(results, censor_tau)
    r = r[r.purity_pct >= 95].copy()
    identities = [standardize_smiles(s) for s in r.canonical_smiles]
    if any(not info or info["inchikey"] != k for info, k in zip(identities, r.inchikey)):
        raise ValueError("Returned structure and frozen InChIKey disagree")
    return pd.DataFrame({"smiles": [m["smiles"] for m in identities],
                         "inchikey_block1": r.inchikey.str[:14],
                         "scaffold": [m["scaffold"] for m in identities],
                         "uniprot_id": tnk1_uniprot, "standard_type": "IC50", "pact": r.pact,
                         "censored": r.censored, "n_rep": 1, "sigma_rep": np.nan, "source": "inhouse",
                         "weight": inhouse_weight}).reset_index(drop=True)
