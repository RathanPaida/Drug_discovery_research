"""Sec 4.2: variance temperature scaling + split-conformal prediction on normalised residuals (numpy only)."""
from __future__ import annotations
import math
import warnings
import numpy as np
from .metrics import prediction_vectors


def fit_temperature(y, mu, sigma_tot) -> float:
    """argmin_tau Gaussian NLL of N(mu, (tau*sigma)^2) has the closed form tau^2 = mean(((y-mu)/sigma)^2)."""
    y, mu, sigma_tot = prediction_vectors(y, mu, sigma_tot)
    r2 = ((y - mu) / np.maximum(sigma_tot, 1e-6)) ** 2
    return float(math.sqrt(max(r2.mean(), 1e-12)))


def conformal_quantile(y_cal, mu_cal, sigma_cal, alpha=0.10, strict=False) -> float:
    """Split-conformal on normalised nonconformity s = |y-mu|/sigma_cal with finite-sample correction
    q_hat = the ceil((n+1)(1-alpha))/n empirical quantile.

    The 1-alpha marginal guarantee requires ceil((n+1)(1-alpha)) <= n, i.e. n >= 1/alpha - 1
    (n >= 9 at alpha=0.10). Below that the required order statistic does not exist: the honest
    value is +inf, and clamping to max(s) yields intervals with NO coverage guarantee. We warn
    by default (so legacy runs still reproduce) and raise under `strict=True`.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")
    y_cal, mu_cal, sigma_cal = (np.asarray(a, float) for a in (y_cal, mu_cal, sigma_cal))
    if (y_cal.ndim != 1 or y_cal.shape != mu_cal.shape or y_cal.shape != sigma_cal.shape
            or not all(np.isfinite(a).all() for a in (y_cal, mu_cal, sigma_cal)) or (sigma_cal < 0).any()):
        raise ValueError("Calibration requires aligned finite vectors and nonnegative scales")
    s = np.abs(y_cal - mu_cal) / np.maximum(sigma_cal, 1e-6)
    n = len(s)
    if n == 0:
        raise ValueError("conformal_quantile needs a non-empty calibration set")
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n:
        msg = (f"calibration set too small for alpha={alpha}: n={n} but the "
               f"{k}-th order statistic is required (need n >= {math.ceil(1 / alpha) - 1}); "
               f"q_hat is clamped to max(s) and carries no coverage guarantee")
        if strict:
            raise ValueError(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
        k = n
    return float(np.sort(s)[k - 1])


class Calibrator:
    """fit on out-of-fold validation predictions; apply to new predictions."""
    def __init__(self, alpha=0.10): self.alpha, self.tau, self.q = alpha, 1.0, None

    def fit(self, y, mu, sigma_tot, split=0.5, seed=0, *, groups=None):
        """Use disjoint temperature and quantile groups for empirical OOF calibration."""
        y, mu, sigma_tot = (np.asarray(v, float) for v in (y, mu, sigma_tot))
        n = len(y)
        if not 0 < split < 1:
            raise ValueError(f"split must be in (0, 1), got {split}")
        if (n < 2 or any(v.shape != (n,) or not np.isfinite(v).all()
                for v in (y, mu, sigma_tot)) or (sigma_tot < 0).any()):
            raise ValueError("Invalid calibration split, observations or scales")
        if groups is None:
            idx = np.random.RandomState(seed).permutation(n)
            h = min(max(int(split * n), 1), n - 1)
            a, b = idx[:h], idx[h:]
        else:
            from sklearn.model_selection import GroupShuffleSplit
            splitter = GroupShuffleSplit(n_splits=1, train_size=split, random_state=seed)
            a, b = next(splitter.split(y, groups=groups))
        self.tau = fit_temperature(y[a], mu[a], sigma_tot[a])
        self.q = conformal_quantile(y[b], mu[b], self.tau * sigma_tot[b], self.alpha)
        return self

    def refit_quantile(self, y, mu, sigma_tot):
        """Per-cycle recalibration (Stage 8.2) keeping the temperature."""
        self.q = conformal_quantile(y, mu, self.sigma(sigma_tot), self.alpha)
        return self

    def sigma(self, sigma_tot): return self.tau * np.asarray(sigma_tot)

    def interval(self, mu, sigma_tot):
        if self.q is None or not np.isfinite(self.q) or self.q < 0 or not np.isfinite(self.tau) or self.tau <= 0:
            raise ValueError("Invalid or unfitted calibrator")
        mu, _, s = prediction_vectors(mu, mu, self.sigma(sigma_tot))
        radius = self.q * np.maximum(s, 1e-6)  # Same scale floor as conformal_quantile.
        return mu - radius, mu + radius
