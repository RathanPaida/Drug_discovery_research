"""Sec 8.1: EI / UCB / LCB + Pareto ranking (numpy/scipy only)."""
from __future__ import annotations
import numpy as np
from scipy.stats import norm


def expected_improvement(mu, sigma_epi, y_best, xi=0.05):
    mu, sigma = _scores(mu, sigma_epi, xi)
    if not np.isfinite(y_best):
        raise ValueError("Invalid incumbent")
    improvement = mu - y_best - xi
    z = np.divide(improvement, sigma, out=np.zeros_like(mu), where=sigma > 0)
    ei = improvement * norm.cdf(z) + sigma * norm.pdf(z)
    return np.maximum(np.where(sigma > 0, ei, improvement), 0.0)


def _scores(mu, sigma, coefficient):
    mu, sigma = np.asarray(mu, float), np.asarray(sigma, float)
    if (mu.shape != sigma.shape or mu.ndim > 1 or not np.isfinite(mu).all()
            or not np.isfinite(sigma).all() or (sigma < 0).any()
            or not np.isfinite(coefficient) or coefficient < 0):
        raise ValueError("Invalid means, uncertainties or acquisition coefficient")
    return mu, sigma


def ucb(mu, sigma_epi, kappa=1.5):
    mu, sigma = _scores(mu, sigma_epi, kappa)
    return mu + kappa * sigma


def lcb(mu, sigma_epi, k=1.0):
    mu, sigma = _scores(mu, sigma_epi, k)
    return mu - k * sigma


def pareto_rank(objs: np.ndarray, stop_after: int | None = None) -> np.ndarray:
    """Non-dominated sorting (maximise all columns). Returns front index per row (0 = Pareto front).

    `stop_after` stops once at least that many rows have been ranked, and gives every
    remaining row the next front index. Rows left that way are all strictly worse than
    everything already ranked, so any "best N <= stop_after" selection is unchanged --
    which is the only thing `top_by_pareto` asks for.

    It matters because this is O(n^2) per front with a Python-level loop: measured
    0.3 s at n=2,000, 5.7 s at 8,000 and 44 s at 20,000, i.e. about 24 minutes at the
    ~117k candidates Stage 8 now reaches since the pool stopped being starved -- and
    Stage 8 runs once per RL objective. Ranking every one of ~11 fronts to pick the top
    1,500 is work nobody reads.
    """
    objs = np.asarray(objs, float)
    if objs.ndim != 2 or not objs.shape[1] or not np.isfinite(objs).all():
        raise ValueError("Expected a finite matrix of Pareto objectives")
    if stop_after is not None and (not isinstance(stop_after, (int, np.integer)) or stop_after < 1):
        raise ValueError("Expected a positive Pareto cutoff")
    n = len(objs); rank = np.full(n, -1); remaining = np.arange(n); f = 0; done = 0
    while len(remaining):
        sub = objs[remaining]; front = []
        for i in range(len(remaining)):
            dom = np.all(sub >= sub[i], 1) & np.any(sub > sub[i], 1)
            if not dom.any(): front.append(remaining[i])
        rank[front] = f; remaining = np.setdiff1d(remaining, front)
        done += len(front); f += 1
        if stop_after is not None and done >= stop_after:
            # `f` has already been incremented, so this is the NEXT front index: the
            # unranked rows sort strictly after everything ranked above. Using `f - 1`
            # here would tie them with the last real front and let the tiebreak pull
            # them into the selection.
            rank[rank < 0] = f
            break
    return rank


def top_by_pareto(objs: np.ndarray, k: int, tiebreak: np.ndarray | None = None) -> np.ndarray:
    r = pareto_rank(objs, stop_after=k)
    tb = -np.asarray(tiebreak if tiebreak is not None else np.asarray(objs, float).sum(1), float)
    if tb.shape != r.shape or not np.isfinite(tb).all():
        raise ValueError("Invalid Pareto tiebreak values")
    return np.lexsort((tb, r))[:k]
