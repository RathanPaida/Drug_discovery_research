"""Shared Team A <-> Team B data contract (frozen Week 1)."""
from __future__ import annotations
import numpy as np, pandas as pd

SLICES = {"EXPLOIT", "EXPLORE", "DIVERSITY", "CONTROL", "REF_STD"}
COLUMNS = ["compound_id", "cycle_id", "canonical_smiles", "inchikey", "batch_slice",
           "pred_mu_tnk1", "pred_sigma_epi", "pred_ci90_low", "pred_ci90_high"]


def build_contract(batch: pd.DataFrame, cycle: int, calibrator, ik_fn) -> pd.DataFrame:
    if not np.isclose(calibrator.alpha, 0.10):
        raise ValueError("The CI90 contract requires alpha=0.10")
    mu_vals = batch.mu.values if "mu" in batch.columns else batch.mu_tnk1.values
    sig_epi = batch.sigma_epi.values
    sig_ale = batch.sigma_ale.values if "sigma_ale" in batch.columns else 0.0
    lo, hi = calibrator.interval(mu_vals, np.sqrt(sig_epi ** 2 + sig_ale ** 2))
    df = pd.DataFrame({
        "compound_id": [f"TNK1-C{cycle:02d}-{i + 1:03d}" for i in range(len(batch))], "cycle_id": cycle,
        "canonical_smiles": batch.smiles.values, "inchikey": [ik_fn(s) for s in batch.smiles],
        "batch_slice": batch.batch_slice.values, "pred_mu_tnk1": mu_vals,
        "prediction_endpoint": "pActivity",
        "pred_sigma_epi": sig_epi, "pred_ci90_low": lo, "pred_ci90_high": hi})
    for key in ("scaffold", "mu_sel", "sa_score", "qed_score", "tox_herg_prob", "tox_ames_prob"):
        if key in batch:
            df["pred_mu_sel" if key == "mu_sel" else key] = batch[key].values
    if "ppid_score" in batch.columns:
        df["ppid_score"] = batch.ppid_score.values
        df["ppi_score"] = batch.ppi_score.values if "ppi_score" in batch.columns else batch.ppid_score.values
    validate_contract(df); return df


def validate_contract(df: pd.DataFrame) -> None:
    # Explicit exceptions remain active when Python is invoked with -O.
    missing = set(COLUMNS) - set(df.columns)
    if missing or df.empty:
        raise AssertionError(f"Missing contract rows or columns: {missing}")
    if df[COLUMNS].isna().any().any() or not df.compound_id.is_unique:
        raise AssertionError("Missing contract values or duplicate compound_id")
    if not df.compound_id.str.fullmatch(r"TNK1-C\d{2,}-\d{3,}").all():
        raise AssertionError("Invalid compound_id")
    cycle = df.compound_id.str.split("-").str[1].str[1:].astype(int)
    if not cycle.eq(df.cycle_id).all() or cycle.nunique() != 1 or (cycle < 1).any():
        raise AssertionError("Contract cycle does not match compound IDs")
    if not df.inchikey.str.fullmatch(r"[A-Z]{14}-[A-Z]{10}-[A-Z]").all():
        raise AssertionError("Invalid InChIKey")
    if not df.batch_slice.isin(SLICES).all():
        raise AssertionError("Invalid batch_slice")
    if (not np.isfinite(df[COLUMNS[5:]].to_numpy(float)).all() or (df.pred_sigma_epi < 0).any()
            or not df.pred_mu_tnk1.between(df.pred_ci90_low, df.pred_ci90_high).all()):
        raise AssertionError("Invalid prediction, uncertainty or interval")
