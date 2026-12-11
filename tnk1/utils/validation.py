"""Strict readers for tables passed between screening and reporting stages."""
from __future__ import annotations

import numpy as np
import pandas as pd


def require_columns(table, names):
    missing = set(names) - set(table.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")


def flags(series):
    """Parse explicit yes/no values. Reject blanks and unknown encodings."""
    codes = {"true": True, "1": True, "1.0": True, "yes": True, "y": True,
             "false": False, "0": False, "0.0": False, "no": False, "n": False}
    result = series.astype("string").str.strip().str.lower().map(codes)
    if result.isna().any():
        raise ValueError(f"Missing or invalid boolean flag in {series.name}")
    return result.astype(bool)


def numbers(series, *, low=None, high=None):
    result = pd.to_numeric(series, errors="coerce").astype(float)
    if (not np.isfinite(result).all() or (low is not None and (result < low).any())
            or (high is not None and (result > high).any())):
        raise ValueError(f"Missing, nonfinite or out-of-range values in {series.name}")
    return result
