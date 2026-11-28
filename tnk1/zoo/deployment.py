"""Deploy the selected TNK1 predictor; off-target predictions remain explicitly neural."""
import pickle
import numpy as np
from .features import featurize

class FittedMember:
    def __init__(self, name, model, dense, scaler):
        self.name, self.model, self.dense, self.scaler = name, model, dense, scaler
    def predict(self, smiles):
        from .registry import REGISTRY
        X, ok = featurize(REGISTRY[self.name].rep, smiles)
        if not ok.all():
            raise ValueError("Invalid structure in deployed critic")
        if self.scaler is not None:
            X = X.copy(); X[:, self.dense] = self.scaler.transform(X[:, self.dense])
        p = self.model.predict(X)
        return np.asarray(p[0] if isinstance(p, tuple) else p)

class SelectedPredictor:
    def __init__(self, bundle, neural, target):
        self.bundle, self.neural, self.target = bundle, neural, target
    def latent(self, smiles):
        return self.neural.latent(smiles)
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
        # posterior uncertainty guarantee. Preserve all neural off-target members.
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


def _zoo_panel(C):
    """TNK1 plus the off-target panel, in the order `tnk1.rl.scorer` asks for them."""
    return [C.tnk1] + list(C.cfg['offtarget_panel'])


def load_predictor(C):
    from ..uq.ensemble import Ensemble
    neural = Ensemble(C.cfg, C.store, C.desc_store(), C.proc / 'ensemble', C.device)
    crit = C.cfg.get('critic', {})
    backend = crit.get('backend', 'ensemble')
    if backend == 'ensemble':
        return neural
    if backend not in BACKENDS:
        raise ValueError(
            f"Unsupported production critic {backend!r}; use one of {', '.join(BACKENDS)}")
    if backend in ('zoo', 'zoo_stack'):
        # Fitted on the leakage-safe kinome table: `kinome_train_df` removes the TNK1 TEST
        # compounds from every kinase, so an off-target model cannot see a held-out
        # structure. Reward-time only -- nothing is cached, because a critic pickled
        # against one split and loaded under another is the leak this guards against.
        from .critic import StackedCritic, ZooCritic
        panel = _zoo_panel(C)
        train = C.kinome_train_df()
        if backend == 'zoo':
            c = ZooCritic(model=crit.get('zoo_model', 'rf'),
                          min_rows=int(crit.get('min_rows', 30)),
                          aleatoric=crit.get('zoo_aleatoric', 'residual'))
        else:
            c = StackedCritic(models=tuple(crit.get('zoo_models', ('rf', 'tanimoto_gp', 'lgbm'))),
                              stacker=crit.get('zoo_stacker', 'nnls'),
                              min_rows=int(crit.get('min_rows', 30)))
        return c.fit(train, panel, tnk1=C.tnk1)
    b = pickle.loads((C.proc / 'selected_predictor.pkl').read_bytes())
    if b['dataset_sha256'] != C.sha:
        raise ValueError('Selected critic belongs to a different dataset')
    return SelectedPredictor(b, neural, C.tnk1)
