"""Deploy a selected TNK1 predictor with an explicit companion off-target panel."""
import pickle
import numpy as np
from .selection import MolecularMember

class FittedMember(MolecularMember):
    """Legacy pickle/constructor compatibility; prediction lives in MolecularMember."""
    def __init__(self, name, model, dense, scaler):
        super().__init__(name=name, model=model, dense=dense, scaler=scaler)

class SelectedPredictor:
    joint_member_covariance = False
    def __init__(self, bundle, neural, target):
        self.bundle, self.neural, self.target = bundle, neural, target

    @property
    def ad_members(self):
        names = self.bundle['names']
        col = self.bundle['dsl'].col_
        # A single winner uses only its own inputs. A combiner uses the full library.
        return [self.bundle['members'][n] for n in (names if col is None else [names[col]])]

    def latent(self, smiles):
        from .features import target_latent
        return target_latent(self.ad_members, smiles)

    def predict_members(self, smiles, uniprots, assay_idx=0):
        mu, lv = self.neural.predict_members(smiles, uniprots, assay_idx)
        if self.target not in uniprots:
            return mu, lv
        j = list(uniprots).index(self.target)
        cols = []
        for name in self.bundle['names']:
            cols.append(mu[..., j].mean(0) if name == 'DeepEnsemble'
                        else self.bundle['members'][name].predict(smiles))
        P = np.column_stack(cols)
        pred = self.bundle['dsl'].predict(P)
        # Cross-architecture spread is an empirical disagreement penalty, not a
        # posterior uncertainty guarantee. Preserve the companion off-target marginals.
        spread = np.std(P, axis=1)
        offsets = np.linspace(-1, 1, len(mu)); offsets /= max(offsets.std(), 1e-6)
        mu = mu.copy(); lv = lv.copy()
        mu[..., j] = pred[None, :] + offsets[:, None] * spread[None, :]
        lv[..., j] = 2 * np.log(self.bundle['residual_sd'])
        return mu, lv

#: Every critic backend `configs/*.yaml` is allowed to name. `configs/hpc.yaml` advertised
#: "ensemble | zoo | zoo_stack" from the day it was written, but only `ensemble` and
#: `selected` were ever implemented here, so setting the documented `zoo` raised
#: ValueError at stage start. Meanwhile `tnk1.zoo.critic.ZooCritic` -- the adapter whose
#: own docstring says replacing the critic is "the only one of the v3 run's three
#: recommended fixes that changes a scientific outcome" -- had no caller anywhere in the
#: tree. The v3/v4 campaigns therefore ran every RL objective against the deep ensemble,
#: which is the weakest TNK1 model in the repository:
#:
#:     DeepEnsemble  RMSE 0.913  Spearman 0.446      <- what the generator optimised
#:     RF            RMSE 0.671  Spearman 0.689
#:     XGB           RMSE 0.708  Spearman 0.678
#:     kNN           RMSE 0.793  Spearman 0.589
#:
#: (5 paired outer folds, runs/critic_comparison.csv). Both adapters are wired below, so
#: the swap is a config key rather than a code change.
BACKENDS = ('ensemble', 'selected', 'zoo', 'zoo_stack')


def load_predictor(C):
    crit = C.cfg.get('critic', {})
    backend = crit.get('backend', 'ensemble')
    if backend not in BACKENDS:
        raise ValueError(
            f"Unsupported production critic {backend!r}; use one of {', '.join(BACKENDS)}")
    if backend == 'ensemble':
        from ..uq.ensemble import Ensemble
        return Ensemble.from_context(C)
    # ZooCritic and StackedCritic are fitted offline by production.fit_bundle.
    from .production import load_bundle
    return load_bundle(C, backend)['predictor']


def load_scoring_stack(C, *, include_metadata=False):
    """Load a predictor together with its own calibration and applicability model."""
    backend = C.cfg.get('critic', {}).get('backend', 'ensemble')
    if backend != 'ensemble':
        if backend not in BACKENDS:
            raise ValueError(f'Unknown critic backend {backend!r}; choose from {BACKENDS}')
        from .production import load_bundle
        b = load_bundle(C, backend)
        stack = (b['predictor'], b['calibrator'], b['ad'])
        return (*stack, b['metadata']) if include_metadata else stack
    predictor = load_predictor(C)
    cal = pickle.loads((C.proc / "calibrator.pkl").read_bytes())
    ad = pickle.loads((C.proc / "ad.pkl").read_bytes())
    if any(getattr(obj, "ensemble_sha", None) != predictor.manifest_sha for obj in (cal, ad)):
        raise ValueError("Ensemble calibration or applicability domain is stale. Rerun Stage 4 calibrate.")
    from .scoring import validate_stack
    validate_stack(C, predictor, cal, ad)
    return (predictor, cal, ad, {}) if include_metadata else (predictor, cal, ad)
