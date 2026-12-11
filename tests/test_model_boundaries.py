"""Boundary regressions for the nested TNK1 comparisons. All examples are synthetic."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from tnk1.context import Ctx
from tnk1.zoo import benchmark as B, build
from tnk1.zoo import selection
from tnk1.ensembles import combine, stacking


@pytest.mark.parametrize("name", ["krr_tanimoto", "krr_minmax", "knn_tanimoto"])
def test_no_overlap_uses_training_prior_and_respects_target_units(name):
    X = np.array([[1., 0., 0.], [0., 1., 0.], [2., 1., 0.]])
    y = np.array([5., 7., 6.])
    query = np.array([[0., 0., 1.], [1., 1., 0.]])
    pred = build(name).fit(X, y).predict(query)
    assert pred[0] == pytest.approx(y.mean())
    shifted = build(name).fit(X, y + 2).predict(query)
    np.testing.assert_allclose(shifted, pred + 2)


@pytest.mark.parametrize("name", ["ridge", "krr_tanimoto", "krr_minmax", "svr_minmax", "histgb_desc"])
def test_point_models_do_not_report_invented_sigma(name):
    rng = np.random.default_rng(5)
    X = rng.random((25, 4))
    model = build(name).fit(X, X[:, 0] + 5)
    mu, sigma = B._with_std(model, X[:3])
    assert sigma is None and np.isfinite(mu).all()


def test_bad_inner_fold_cannot_improve_a_candidate_rank(monkeypatch):
    spec = SimpleNamespace(name="partial", tags=(), grid={"fragile": [True, False]})
    X = np.arange(12.)[:, None]
    y = X[:, 0]
    inner = [(np.arange(6), np.arange(6, 12)), (np.arange(6, 12), np.arange(6))]
    class Estimator:
        def __init__(self, fragile):
            self.fragile = fragile

        def fit(self, features, labels):
            if self.fragile and labels.min() > 0:
                raise ValueError("unsupported fold")
            return self

        def predict(self, features):
            return features[:, 0] + (0 if self.fragile else 1)
    monkeypatch.setattr(B, "build", lambda name, params: Estimator(**params))
    with pytest.warns(RuntimeWarning, match="unsupported fold"):
        params, score, _ = B.select_params(spec, X, y, inner, None)
    assert params == {"fragile": False}
    assert score == pytest.approx(1.)


def test_outer_holdout_cannot_enter_inner_scaling():
    fold = B.FoldSpec(0, np.arange(10), np.arange(10, 13),
                      [(np.arange(9), np.array([10]))])
    with pytest.raises(ValueError, match="out-of-split"):
        B.run_model("ridge", np.eye(13), np.arange(13.), [fold])


def test_scaffold_exclusion_reaches_every_kinase():
    ctx = Ctx.__new__(Ctx)
    ctx.test_keys = {"final"}
    ctx.df = pd.DataFrame({"inchikey_block1": ["final", "val", "x", "y", "train"],
                           "scaffold": ["a", "b", "a", "b", "c"],
                           "uniprot_id": ["target", "target", "other", "other", "other"]})
    assert ctx.kinome_train_df(held_out={"val"}).inchikey_block1.tolist() == ["train"]


def test_inner_stacker_features_are_independent_of_validation_labels(monkeypatch):
    groups = np.repeat(np.arange(8), 3)
    y = np.arange(len(groups), dtype=float)
    tr, va = selection.group_folds(groups, 4)[0]
    captures = []
    original = stacking.DiscreteSuperLearner.fit
    def capture(self, P, y, **kwargs):
        captures.append((P[va].copy(), kwargs["training_matrices"][0].copy()))
        return original(self, P, y, **kwargs)
    def fit(name, smiles, labels, groups, **kwargs):
        return SimpleNamespace(predict=lambda query: np.full(len(query), labels.mean()))
    monkeypatch.setattr(stacking.DiscreteSuperLearner, "fit", capture)
    monkeypatch.setattr(selection, "fit_member", fit)
    for delta in (0, 100):
        labels = y.copy()
        labels[va] += delta
        selection.fit_library(groups.astype(str), labels, groups, ["mean_baseline"],
                              n_splits=4, candidates=["mean"])
    assert captures[0][1].shape == (len(tr), 1)
    for before, after in zip(*captures):
        np.testing.assert_array_equal(before, after)


def test_negative_mixture_weights_cannot_create_negative_variance():
    with pytest.raises(ValueError, match="weights"):
        combine.moment_match([[1.], [8.]], [[1.], [1.]], [1.5, -.5])


def test_accessions_do_not_become_sequence_embeddings(tmp_path):
    from tnk1.models.kinase_features import build_kinase_store, load_store, save_store
    table = pd.DataFrame({"uniprot_id": ["P1", "P2"], "domain_sequence": ["P1", "P2"],
                          "klifs_pocket_85": ["A" * 85, "C" * 85]})
    path = tmp_path / "store.npz"
    save_store(build_kinase_store(table, "P1", device="cpu"), path)
    loaded = load_store(path, target="P1")
    assert loaded["feature_source"] == "klifs_only"
    assert loaded["esm"].shape == (2, 0)
    np.testing.assert_array_equal(loaded["S"], [1., 0.])
    with pytest.raises(ValueError, match="different target"):
        load_store(path, target="P2")


def test_assay_pairing_is_one_to_one():
    pytest.importorskip("torch")
    pytest.importorskip("rdkit")
    from scripts.compare_critic import paired_rows
    data = pd.DataFrame({"row": [0, 1], "fold": [1, 1], "assay": ["Ki", "IC50"],
                         "key": ["same", "same"], "y": [6., 7.], "mu": [6.1, 7.2]})
    assert len(paired_rows(data.iloc[::-1], data)) == 2
    with pytest.raises(ValueError):
        paired_rows(data.iloc[:1], data)


def test_mixout_does_not_mutate_the_evaluated_weights():
    torch = pytest.importorskip("torch")
    from tnk1.transfer.finetune import mixout_forward
    model = torch.nn.Linear(32, 4, bias=False)
    original = model.weight.detach().clone()
    anchor = {"weight": torch.zeros_like(original)}
    forward = mixout_forward(model, anchor, .5)
    forward(torch.ones(2, 32)).sum().backward()
    torch.testing.assert_close(model.weight, original)
    assert (model.weight.grad == 0).any() and (model.weight.grad != 0).any()


def test_shared_trunk_is_fitted_once_and_each_member_starts_clean(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("rdkit")
    from tnk1.uq import ensemble
    calls = []
    def trunk(*args, **kwargs):
        calls.append(kwargs["seed"])
        model = torch.nn.Linear(1, 1)
        torch.nn.init.ones_(model.weight)
        return model
    def tune(cfg, model, *args, **kwargs):
        with torch.no_grad():
            model.weight.add_(1)
        return model
    monkeypatch.setattr(ensemble, "kinome_stage", trunk)
    monkeypatch.setattr(ensemble, "KinomeModel", lambda *a, **kw: torch.nn.Linear(1, 1))
    monkeypatch.setattr(ensemble, "finetune_tnk1", tune)
    cfg = {"uq": {"independent_kinome_training": False}}
    models = list(ensemble.iter_members(cfg, None, None, None, None, None, None, "cpu", 3, 13))
    assert calls == [13]
    assert [m.weight.item() for m in models] == [2., 2., 2.]
