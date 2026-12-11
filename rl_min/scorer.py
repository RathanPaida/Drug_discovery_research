"""Reward interfaces for the DAP loop.

A scorer is any callable `f(list[str]) -> {"score": array, "valid": array, "scaffold": list}`.
Keeping it this narrow is deliberate: the RL loop never imports torch models, a feature
store, or a REST client, so it stays runnable while the heavy pipeline is being repaired,
and `StandaloneScorer` vs `PipelineScorer` become a one-line swap.
"""
from __future__ import annotations

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import QED, Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")        # invalid SMILES are expected and counted, not printed


def _parse(smiles: str):
    if not smiles:
        return None
    try:
        m = Chem.MolFromSmiles(smiles)
        if m is None or not m.GetNumHeavyAtoms() or "." in smiles or any(a.GetAtomicNum() == 0 for a in m.GetAtoms()):
            return None
        return m
    except Exception:
        return None


def murcko(mol) -> str | None:
    try:
        return Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mol))
    except Exception:
        return None


class StandaloneScorer:
    """Reward with no dependency on the feature store or trained surrogates.

    Use it to validate the RL machinery itself -- that the agent can shift its output
    distribution under reward pressure -- before trusting a reward built on a surrogate
    whose test-set Spearman is 0.264. Debugging RL and debugging a weak critic at the same
    time is how a pipeline ends up with neither working.

    Geometric mean of QED, a molecular-weight window, and presence of `motif`, so the
    shape matches the production reward (multiplicative, every term on [0,1]).
    """

    def __init__(self, motif_smarts: str = "c1ncnc(N)c1", mw_lo=250.0, mw_hi=550.0):
        self.motif = Chem.MolFromSmarts(motif_smarts) if motif_smarts else None
        if motif_smarts and self.motif is None:
            raise ValueError("Invalid standalone motif SMARTS")
        self.mw_lo, self.mw_hi = mw_lo, mw_hi

    def __call__(self, smiles: list[str]) -> dict:
        n = len(smiles)
        score = np.zeros(n)
        valid = np.zeros(n, dtype=bool)
        scaf: list = [None] * n
        identity = [""] * n
        qed_a, motif_a = np.zeros(n), np.zeros(n)
        for i, s in enumerate(smiles):
            m = _parse(s)
            if m is None or m.GetNumHeavyAtoms() < 6:
                continue
            valid[i] = True
            scaf[i] = murcko(m)
            identity[i] = Chem.MolToSmiles(m)
            q = float(QED.qed(m))
            mw = float(Descriptors.MolWt(m))
            # soft trapezoid on MW rather than a hard cut: a hard cut gives zero gradient
            # on either side, so the agent gets no signal about which direction to move.
            w = float(np.clip(min((mw - self.mw_lo + 100) / 100, (self.mw_hi + 100 - mw) / 100), 0, 1))
            hit = 1.0 if (self.motif is not None and m.HasSubstructMatch(self.motif)) else 0.0
            qed_a[i], motif_a[i] = q, hit
            terms = [max(q, 1e-4), max(w, 1e-4), max(hit, 1e-4)]
            score[i] = float(np.exp(np.mean(np.log(terms))))
        return {"score": score, "valid": valid, "scaffold": scaf,
                "identity": identity, "qed": qed_a, "motif": motif_a}


class PipelineScorer:
    """Adapter onto the production `tnk1.rl.scorer.Scorer`.

    Needs the feature store and every Stage 3-5 checkpoint. `advance=True` makes each call
    one RL step so the beta schedule (exploration -> pessimism) tracks the agent's progress,
    which is the behaviour Stage 7 was specified to have.
    """

    # Step caching deduplicates within one call. A run cache expires whenever
    # the scoring schedule changes. Static evaluation always bypasses both.
    _CACHE_MODES = ("step", "run")

    def __init__(self, scorer, cache: str | bool = "step"):
        if cache is True:
            cache = "run"
        elif cache is False or cache is None:
            cache = None
        if cache is not None and cache not in self._CACHE_MODES:
            raise ValueError(f"cache must be one of {self._CACHE_MODES}, False or None; got {cache!r}")
        if cache == "run" and not callable(getattr(scorer, "beta", None)):
            import warnings
            warnings.warn(
                "PipelineScorer(cache='run') freezes each molecule's reward at the beta in "
                "force when it was first scored; beta_schedule moves 0.3 -> 1.5 during RL, "
                "so this biases the objective toward early samples. Use it only when beta "
                "is constant (offline scoring at beta_final).",
                RuntimeWarning, stacklevel=2,
            )
        self.scorer = scorer
        self.mode = cache
        self._run_cache: dict[str, float] = {}
        self.beta_history = []
        self.n_scored = 0          # molecules actually pushed through the surrogate
        self.n_calls = 0           # == RL steps, so the beta schedule can be audited

    def static(self) -> "_StaticView":
        """A non-advancing view, for scoring that is not an RL step.

        The prior baseline in `rl_min.run_rl` scores 2000 molecules before training starts.
        Routed through `__call__` that would tick the beta schedule and leave the agent's
        first real step running at step 2 -- the baseline would also be measured under a
        different beta than step 1, which is precisely the comparison it exists to make.
        `Scorer.score(advance=False)` uses `beta_final`, the converged value, so prior and
        agent are judged on the same scale.
        """
        return _StaticView(self)

    def __call__(self, smiles: list[str]) -> dict:
        self.n_calls += 1
        mols, identity, scaffolds = _molecule_info(smiles)
        # For production scorers a changed beta invalidates every cached reward.
        schedule = getattr(self.scorer, "beta", None)
        beta = schedule() if callable(schedule) else None
        self.beta_history.append(beta)
        if self.mode == "run" and beta is not None:
            if beta != getattr(self, "_cache_beta", None):
                self._run_cache.clear()
                self._cache_beta = beta
        known = self._run_cache if self.mode == "run" else {}
        usable = [s for s in identity if s]
        todo = usable if self.mode is None else [s for s in dict.fromkeys(usable) if s not in known]
        if todo:
            scores = _checked_scores(self.scorer.score(todo, advance=True), len(todo))
            self.n_scored += len(todo)
            if self.mode is not None:
                known.update(zip(todo, scores))
        else:
            scores = []
            advance = getattr(self.scorer, "advance_step", None)
            if callable(advance):
                advance()
        if self.mode is None:
            values = iter(scores)
            score = [next(values) if m is not None else 0.0 for m in mols]
        else:
            score = [known[s] if s else 0.0 for s in identity]
        return {"score": np.asarray(score, dtype=float),
                "valid": np.array([m is not None for m in mols], dtype=bool),
                "identity": identity, "scaffold": scaffolds, "n_scored": self.n_scored,
                "n_unique_in_batch": len(set(identity) - {""})}


def _molecule_info(smiles):
    mols = [_parse(s) for s in smiles]
    return (mols, [Chem.MolToSmiles(m) if m is not None else "" for m in mols],
            [murcko(m) if m is not None else None for m in mols])


def _checked_scores(out, n):
    r = np.asarray(out["R"], dtype=float)
    if r.shape != (n,):
        raise ValueError(f"scorer returned shape {r.shape} rewards for {n} molecules")
    if not np.isfinite(r).all() or np.any((r < 0) | (r > 1)):
        raise ValueError("Scorer returned rewards outside the finite [0, 1] range")
    return r


class _StaticView:
    """Offline evaluation with fixed beta and no training cache or step updates."""

    def __init__(self, parent: PipelineScorer):
        self.parent = parent

    def __call__(self, smiles: list[str]) -> dict:
        mols, identity, scaffolds = _molecule_info(smiles)
        uniq = list(dict.fromkeys(s for s in identity if s))
        lookup = {}
        if uniq:
            out = self.parent.scorer.score(uniq, advance=False)
            lookup.update(zip(uniq, _checked_scores(out, len(uniq))))
        return {"score": np.array([lookup.get(s, 0.0) for s in identity], dtype=float),
                "valid": np.array([m is not None for m in mols], dtype=bool),
                "identity": identity, "scaffold": scaffolds}
