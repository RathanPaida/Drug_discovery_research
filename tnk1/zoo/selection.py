"""Classical model selection with refitting inside every evaluation boundary.

Internal OOF risk selects a model; only nested_evaluate estimates its performance.
No global OOF matrix or held-out labels are consumed by fit_library.
"""
from dataclasses import dataclass
import numpy as np
from sklearn.model_selection import GroupKFold
from .registry import REGISTRY, build
from .features import featurize_or_raise, dense_columns
from .benchmark import FoldSpec, validate_folds, select_params, grid_points, _seed_kw
from ..baselines.features import DescriptorScaler
from ..ensembles.stacking import DiscreteSuperLearner


def group_folds(groups, n_splits=5):
    groups = np.asarray(groups)
    n = min(int(n_splits), len(np.unique(groups)))
    if n < 2:
        raise ValueError('At least two scaffold groups are required for selection')
    return list(GroupKFold(n).split(np.zeros(len(groups)), groups=groups))


@dataclass
class MolecularMember:
    name: str
    model: object
    scaler: object = None
    dense: object = None

    @property
    def rep(self):
        return REGISTRY[self.name].rep

    def transform(self, X):
        if self.scaler is not None:
            X = X.copy(); X[:, self.dense] = self.scaler.transform(X[:, self.dense])
        return X

    def predict(self, smiles):
        p = self.model.predict(self.transform(featurize_or_raise(self.rep, smiles)))
        return np.asarray(p[0] if isinstance(p, tuple) else p, float)


def fit_member(name, smiles, y, groups, seed=42, tune=True, n_splits=3, metric="rmse"):
    spec = REGISTRY[name]
    X = featurize_or_raise(spec.rep, smiles)
    dense = dense_columns(spec.rep)
    if tune and len(grid_points(spec.grid)) > 1:
        folds = group_folds(groups, n_splits)
        params = select_params(spec, X, np.asarray(y), folds, dense, seed, metric)[0]
    else:
        params = grid_points(spec.grid)[0] if tune else {}
    sc = None
    if dense is not None and np.asarray(dense).any():
        sc = DescriptorScaler().fit(X[:, dense])
        X = X.copy(); X[:, dense] = sc.transform(X[:, dense])
    m = build(name, {**params, **_seed_kw(spec, seed)}).fit(X, np.asarray(y))
    return MolecularMember(name, m, sc, dense)


@dataclass
class FittedLibrary:
    names: list
    members: dict
    dsl: object
    residual_sd: float
    selection_report: dict

    def matrix(self, smiles):
        return np.column_stack([self.members[n].predict(smiles) for n in self.names])

    def predict(self, smiles):
        return self.dsl.predict(self.matrix(smiles))


def fit_library(smiles, y, groups, names, seed=42, metric='rmse',
                n_splits=5, tune=True, candidates=None):
    smiles, y, groups = np.asarray(smiles), np.asarray(y, float), np.asarray(groups)
    names = list(names)
    if not names or len(set(names)) != len(names) or not np.isfinite(y).all():
        raise ValueError('Selection requires distinct models and finite labels')
    if not (len(smiles) == len(y) == len(groups)):
        raise ValueError('Selection row alignment mismatch')
    folds = group_folds(groups, n_splits)
    if len(folds) < 3:
        raise ValueError("Nested stacking requires at least three distinct scaffolds")
    P = np.full((len(y), len(names)), np.nan)
    local = [np.full_like(P, np.nan) for _ in folds]

    def fit_on(name, indices):
        return fit_member(name, smiles[indices], y[indices], groups[indices],
                          seed=seed, tune=tune, metric=metric)

    # For validation fold i, no stack-training feature may depend on labels in i.
    # One fit excluding i and j supplies the predictions for j in i's training
    # matrix, and vice versa. Tune the base estimator only on the remaining rows.
    for i, (tr, va) in enumerate(folds):
        for col, name in enumerate(names):
            P[va, col] = fit_on(name, tr).predict(smiles[va])
        for j in range(i):
            other_tr, other_va = folds[j]
            fit_idx = np.intersect1d(tr, other_tr)
            for col, name in enumerate(names):
                model = fit_on(name, fit_idx)
                local[i][other_va, col] = model.predict(smiles[other_va])
                local[j][va, col] = model.predict(smiles[va])

    training = [matrix[tr] for matrix, (tr, _) in zip(local, folds)]
    dsl = DiscreteSuperLearner(metric=metric, seed=seed, n_splits=len(folds),
                               candidates=candidates).fit(
        P, y, names=names, groups=groups, training_matrices=training)
    members = {n: fit_on(n, np.arange(len(y))) for n in names}
    # Cross-fitted combiner residuals avoid using the fitted stack's in-sample error.
    sd = max(float(np.sqrt(np.mean((y - dsl.oof_prediction_) ** 2))), .1)
    report = dsl.report()
    report['interpretation'] = 'Internal selection risk, not an independent performance estimate'
    return FittedLibrary(names, members, dsl, sd, report)


def nested_evaluate(smiles, y, groups, names, folds=None, **kwargs):
    smiles, y, groups = np.asarray(smiles), np.asarray(y), np.asarray(groups)
    folds = group_folds(groups) if folds is None else folds
    folds = [(np.asarray(tr), np.asarray(te)) for tr, te in folds]
    validate_folds([FoldSpec(i, tr, te) for i, (tr, te) in enumerate(folds)],
                   len(y), groups, require_complete=True)
    pred = np.full(len(y), np.nan); fold_id = np.full(len(y), -1)
    reports = []
    for i, (tr, te) in enumerate(folds):
        fitted = fit_library(smiles[tr], y[tr], groups[tr], names, **kwargs)
        pred[te] = fitted.predict(smiles[te]); fold_id[te] = i
        reports.append({'fold': i, 'train_n': len(tr), 'test_n': len(te),
                        'selection': fitted.selection_report})
    if not np.isfinite(pred).all():
        raise ValueError('Outer folds do not cover every evaluation row')
    return pred, fold_id, reports
