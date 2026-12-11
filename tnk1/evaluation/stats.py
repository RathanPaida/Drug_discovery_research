"""Stage 9 statistics (scipy/numpy only)."""
from __future__ import annotations
import numpy as np
from scipy import stats
from scipy.stats import beta


def _paired(a, b):
    x, y = np.asarray(a, float), np.asarray(b, float)
    if x.ndim != 1 or x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Paired comparisons require aligned, finite one-dimensional scores")
    return x - y


def _check_counts(k, n):
    if not all(isinstance(v, (int, np.integer)) for v in (k, n)) or not 0 <= k <= n:
        raise ValueError("Expected integer counts with 0 <= hits <= total")


def clopper_pearson(k: int, n: int, alpha=0.05):
    """Exact binomial CI. Returns (lo, hi)."""
    _check_counts(k, n)
    if not 0 < alpha < 1:
        raise ValueError("Invalid confidence level")
    if n == 0: return (np.nan, np.nan)
    lo = 0.0 if k == 0 else beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - alpha / 2, k + 1, n - k)
    return float(lo), float(hi)


def hit_rate_table(counts: dict[str, tuple[int, int]]) -> dict:
    """counts: slice -> (hits, n)."""
    return {s: {"hits": k, "n": n, "rate": k / n if n else np.nan, "ci95": clopper_pearson(k, n)} for s, (k, n) in counts.items()}


def fisher_slice_comparison(a: tuple[int, int], b: tuple[int, int]):
    """a,b = (hits, n); two-sided Fisher exact test, e.g. Exploitation vs Control."""
    for sample in (a, b):
        _check_counts(*sample)
        if not sample[1]:
            raise ValueError("Fisher comparison requires two nonempty groups")
    return float(stats.fisher_exact([[a[0], a[1] - a[0]], [b[0], b[1] - b[0]]])[1])


def paired_seed_test(x: np.ndarray, y: np.ndarray) -> dict:
    """Paired Wilcoxon across matched seeds/folds (e.g. A7 vs baseline RMSE).

    Five nonzero pairs have a minimum exact two-sided p of 0.0625. Report the
    paired effect and sample size. Repeated CV reuses compounds and training
    data, so the resulting folds cannot be treated as independent replicates.
    """
    d = _paired(x, y)
    if not d.size:
        raise ValueError("Empty paired comparison")
    n = len(d)
    nonzero = d[d != 0]
    p = stats.wilcoxon(nonzero).pvalue if len(nonzero) else 1.0
    floor = 2.0 ** (1 - len(nonzero)) if len(nonzero) else 1.0
    return {"mean_diff": float(d.mean()), "p_wilcoxon": float(p), "n": n, "p_floor": floor}


def corrected_resampled_ttest(a, b, n_train=None, n_test=None, k_folds=None) -> dict:
    """Nadeau-Bengio corrected resampled t-test for models scored on the SAME folds.

    Nadeau & Bengio, "Inference for the Generalization Error", NIPS 1999 / Machine Learning
    52:239-281 (2003). The ordinary paired t-test over cross-validation scores assumes the
    fold scores are independent. They are not: every pair of folds shares most of its
    training data, so the variance of the mean difference is UNDERSTATED and the Type-I
    error rate is badly inflated (Dietterich, Neural Computation 10:1895, 1998, measures
    this). The correction inflates the variance by a factor that accounts for the overlap:

        t = mean(d) / sqrt( (1/J + variance_ratio) * var(d) )

    with `variance_ratio = n_test / n_train` for resampling, or `1/(k-1)` for balanced
    k-fold. Nadeau & Bengio prove no UNBIASED estimator of that variance exists, so this is
    a principled correction rather than an exact one -- which is the honest way to describe
    it in a paper.

    Pass either (`n_train`, `n_test`) or `k_folds`. Degrees of freedom J-1, J = len(a).

    WHY THIS MATTERS FOR THIS PROJECT SPECIFICALLY. Cawley & Talbot, "On Over-fitting in
    Model Selection and Subsequent Selection Bias in Performance Evaluation", JMLR
    11:2079-2107 (2010), find that "the effects of this form of over-fitting are often of
    comparable magnitude to differences in performance between learning algorithms". At
    N=172 with a ~20-model sweep, that is the size of the 0.686-vs-0.501 Spearman gap this
    repository is building conclusions on. Nested CV (which `tnk1.zoo.benchmark` enforces)
    plus this test is what keeps the gap from being an artefact of model selection.
    """
    d = _paired(a, b)
    J = len(d)
    if J < 2:
        return {"mean_diff": float(d.mean()) if J else float("nan"), "t": float("nan"),
                "p": float("nan"), "n": int(J), "rho": float("nan")}
    if k_folds is not None:
        if (not isinstance(k_folds, (int, np.integer)) or k_folds < 2
                or n_train is not None or n_test is not None):
            raise ValueError("Supply k_folds >= 2 alone or train/test sizes")
        rho = 1.0 / k_folds  # Legacy output reports the held-out fraction for k-fold.
        variance_ratio = 1.0 / (k_folds - 1)
    elif all(isinstance(v, (int, float, np.integer, np.floating)) and np.isfinite(v)
             and v > 0 and float(v).is_integer() for v in (n_train, n_test)):
        variance_ratio = rho = float(n_test) / n_train
    else:
        raise ValueError("Supply k_folds or positive train and test counts")
    var = 0.0 if np.ptp(d) == 0 else d.var(ddof=1)
    denom = np.sqrt((1.0 / J + variance_ratio) * var)
    if denom == 0:
        t, p = (0.0, 1.0) if d.mean() == 0 else (float("nan"), float("nan"))
    else:
        t = float(d.mean() / denom)
        p = float(2 * stats.t.sf(abs(t), df=J - 1))
    return {"mean_diff": float(d.mean()), "t": t, "p": p, "n": int(J), "rho": float(rho),
            "variance_ratio": float(variance_ratio), "sd_diff": float(np.sqrt(var))}


def bayesian_correlated_ttest(a, b, rope=0.01, rho=0.1, n_samples=20000, seed=0) -> dict:
    """P(a better), P(practically equivalent), P(b better) instead of a p-value.

    Benavoli, Corani, Demsar & Zaffalon, "Time for a Change: a Tutorial for Comparing
    Multiple Classifiers Through Bayesian Analysis", JMLR 18(77):1-36 (2017). The
    correlated Student-t posterior over the mean difference, with the same variance
    inflation as the Nadeau-Bengio correction, integrated over a region of practical
    equivalence (ROPE).

    Preferable to a p-value for this project's question. "Is the RF better than the
    ensemble" has three useful answers -- yes, no, and "the difference is too small to act
    on" -- and only the third is what you want to hear when the candidate decision is
    whether to re-run 2.8 GPU-hours. A ROPE of 0.01 Spearman is the convention used in
    recent molecular-representation benchmarks.

    `rho` is the unknowable fold correlation; sweep it (0.0, 0.05, 0.1, 0.2) and report the
    range rather than picking one, as the benchmarks that use this test do.
    """
    d = _paired(a, b)
    J = len(d)
    if J < 2:
        return {"p_a_better": float("nan"), "p_rope": float("nan"),
                "p_b_better": float("nan"), "n": int(J)}
    if (not 0 <= rho < 1 or not np.isfinite(rope) or rope < 0
            or not isinstance(n_samples, (int, np.integer)) or n_samples < 1):
        raise ValueError("Invalid correlation, equivalence margin or draw count")
    mean = d.mean()
    scale = np.sqrt((1.0 / J + rho / (1.0 - rho)) * d.var(ddof=1))
    rng = np.random.RandomState(seed)
    draws = mean + scale * rng.standard_t(J - 1, size=n_samples)
    return {"p_a_better": float(np.mean(draws > rope)),
             "p_rope": float(np.mean(np.abs(draws) <= rope)),
             "p_b_better": float(np.mean(draws < -rope)),
             "mean_diff": float(mean), "rope": float(rope), "rho": float(rho), "n": int(J)}


def friedman_nemenyi(scores: dict[str, np.ndarray], alpha=0.05) -> dict:
    """Friedman omnibus test + Nemenyi critical difference over many models.

    Demsar, "Statistical Comparisons of Classifiers over Multiple Data Sets", JMLR 7:1-30
    (2006). `scores` maps a model name to its per-fold scores (HIGHER IS BETTER -- negate
    RMSE before passing it). Nemenyi's critical difference already accounts for the number
    of comparisons, so no separate multiplicity correction is applied on top.

    CAVEAT THAT MUST TRAVEL WITH THE RESULT: Demsar's procedure is designed for models
    compared across many DATASETS. This project has one dataset and many folds of it, which
    is a reasonable adaptation but not the published one -- the folds are not independent
    problems. State that where the diagram is used, and prefer
    `corrected_resampled_ttest` against a single pre-nominated incumbent (the random
    forest) for the headline claim: 19 comparisons under Holm beats 190 pairwise ones.
    """
    names = list(scores)
    vectors = [np.asarray(scores[name], float) for name in names]
    if len(vectors) < 3:
        raise ValueError("Friedman needs at least 3 models; use the paired tests instead")
    if not 0 < alpha < 1 or any(v.ndim != 1 or not v.size or not np.isfinite(v).all() for v in vectors):
        raise ValueError("Invalid alpha or fold score vectors")
    M = np.stack(vectors)
    k, n = M.shape
    # rank within each fold, 1 = best (highest score)
    ranks = np.vstack([stats.rankdata(-M[:, j]) for j in range(n)]).T  # (models, folds)
    mean_ranks = ranks.mean(axis=1)
    if np.all(M == M[0]):
        chi2, p = 0.0, 1.0
    else:
        chi2, p = stats.friedmanchisquare(*M)  # Includes the tie correction.
    q = stats.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    cd = float(q * np.sqrt(k * (k + 1) / (6.0 * n)))
    return {"alpha": float(alpha), "chi2": float(chi2), "p": float(p), "k": int(k), "n_folds": int(n),
            "mean_ranks": {nm: float(r) for nm, r in zip(names, mean_ranks)},
            "critical_difference": cd,
            "note": ("Folds of ONE dataset are not "
                     "independent datasets, so treat this as an adaptation")}


def bootstrap_ci(values, stat=np.mean, n=5000, alpha=0.05, seed=0):
    rng = np.random.RandomState(seed)
    v = np.asarray(values, float)
    if (v.ndim != 1 or not v.size or not np.isfinite(v).all() or not 0 < alpha < 1
            or not isinstance(n, (int, np.integer)) or n < 1):
        raise ValueError("Invalid bootstrap inputs")
    bs = [stat(v[rng.randint(0, len(v), len(v))]) for _ in range(n)]
    return float(np.quantile(bs, alpha / 2)), float(np.quantile(bs, 1 - alpha / 2))


def adjust_comparisons(tests):
    """Make paired test records JSON safe, retaining undefined tests in the Holm family."""
    records = list(tests)
    adjusted = holm([r["p"] if np.isfinite(r["p"]) else 1.0 for r in records])
    for record, adj in zip(records, adjusted):
        if np.isfinite(record["p"]):
            record["p_holm"] = float(adj)
        else:
            record.update(t=None, p=None, p_holm=None,
                          note="Undefined paired test. Counted conservatively in the Holm family.")


def holm(pvals: list[float]) -> list[float]:
    p = np.asarray(pvals, float)
    if p.ndim != 1 or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Holm adjustment requires finite p-values in [0, 1]")
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i]); adj[i] = min(1.0, run)
    return adj.tolist()
