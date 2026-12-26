"""Shared prediction and applicability contract for export, RL and Stage 8."""
import numpy as np

from ..baselines.features import morgan_count
from ..uq.decomposition import decompose


def applicability_inputs(smiles, predictor):
    return predictor.latent(smiles), morgan_count(smiles)


def predict_panel(predictor, smiles, panel):
    mu, lv = predictor.predict_members(smiles, panel)
    if (mu.ndim != 3 or not len(mu) or mu.shape[1:] != (len(smiles), len(panel))
            or lv.shape != mu.shape):
        raise ValueError("Target panel prediction shape mismatch")
    if not np.isfinite(mu).all() or not np.isfinite(lv).all():
        raise ValueError("A panel model is absent or nonfinite; refusing to score")
    target = decompose(mu[..., 0], lv[..., 0])
    if not np.isfinite(target["sigma_tot"]).all():
        raise ValueError("Nonfinite target uncertainty")
    return mu, target


def validate_stack(ctx, predictor, cal, ad):
    """Run the inference path on fixed structures before drawing any candidates."""
    from ..uq.applicability import ApplicabilityDomain
    from ..uq.calibration import Calibrator
    uq = ctx.cfg["uq"]
    if (not isinstance(cal, Calibrator) or cal.alpha != uq["alpha"]
            or not isinstance(ad, ApplicabilityDomain)
            or (ad.k, ad.pct) != (uq["ad_k"], uq["ad_percentile"])):
        raise ValueError("Calibration or applicability settings mismatch")
    if (not hasattr(ad, 'Z') or not np.isfinite([ad.d_thr_lat, ad.d_thr_fp, ad.scale]).all()
            or min(ad.d_thr_lat, ad.d_thr_fp) < 0 or ad.scale <= 0
            or ad.Z.ndim != 2 or ad.FP.ndim != 2 or len(ad.Z) != len(ad.FP)
            or len(ad.Z) < 2 or ad.k_fit != min(ad.k, len(ad.Z) - 1)
            or ad.mu.shape != ad.sd.shape or ad.mu.shape != (ad.Z.shape[1],)
            or not np.isfinite(ad.sd).all() or np.any(ad.sd <= 0)
            or not np.isfinite(ad.Z).all() or not np.isfinite(ad.FP).all() or (ad.FP < 0).any()):
        raise ValueError("Invalid applicability reference or thresholds")
    panel = [ctx.tnk1, *ctx.cfg["offtarget_panel"]]
    if len(panel) < 2 or len(set(panel)) != len(panel):
        raise ValueError("Scoring requires a distinct target and off-target panel")
    smiles = ["CCO", "CC(=O)Oc1ccccc1C(=O)O"]
    _, target = predict_panel(predictor, smiles, panel)
    bounds = cal.interval(target["mu"], target["sigma_tot"])
    distances = ad.distances(*applicability_inputs(smiles, predictor))
    if any(x.shape != (len(smiles),) or not np.isfinite(x).all() for x in (*bounds, *distances)):
        raise ValueError("Nonfinite or misaligned calibration or applicability results")
