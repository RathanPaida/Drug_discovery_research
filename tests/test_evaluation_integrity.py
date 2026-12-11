"""Offline regression checks for the input, reporting and selection boundaries."""
import json

import numpy as np
import pandas as pd
import pytest

from scripts.run_stage9_report import hit_rates, load_cycle_results
from tnk1.active_learning import acquisition, batch, contract, ingest
from tnk1.data.activity import prepare_records
from tnk1.data.splits import build_tnk1_splits
from tnk1.evaluation import stats
from tnk1.selectivity.selectivity import selectivity_stats
from tnk1.uq.applicability import ApplicabilityDomain, BoundingBoxAD
from tnk1.uq.calibration import Calibrator
from tnk1.uq.metrics import full_report, rmse
from tnk1.utils.common import sha256_file


def freeze_contract(folder):
    cal = Calibrator()
    cal.q = 1.645
    rows = pd.DataFrame(dict(smiles=["CCO", "CCN"], batch_slice=["EXPLOIT", "CONTROL"],
                             mu=[7., 5.], sigma_epi=[.2, .4]))
    frozen = contract.build_contract(rows, 1, cal, lambda s: s[-1] * 14 + "-" + "B" * 10 + "-N")
    path = folder / "contract_to_team_b.csv"
    frozen.to_csv(path, index=False)
    (folder / "contract_manifest.json").write_text(json.dumps({"sha256": sha256_file(path), "dataset": "v"}))
    return pd.DataFrame(dict(compound_id=frozen.compound_id.tolist()[::-1], pact=[5.2, 7.3],
                             purity_pct=[99., 99.], censored=[False, False]))


def test_returns_bound_by_id_and_protected_from_overwrite(tmp_path):
    folder = tmp_path / "cycle_01"
    folder.mkdir()
    returned = freeze_contract(folder)
    r = ingest.attach_contract(returned, folder, 1, "v")
    assert r.pred_mu_tnk1.tolist() == [5., 7.]
    assert r.prediction_endpoint.eq("pActivity").all() and "predicted_pic50" not in r
    with pytest.raises(ValueError, match="not issued"):
        ingest.attach_contract(returned.assign(predicted_pic50=8.), folder, 1, "v")
    assert r.batch_slice.tolist() == ["CONTROL", "EXPLOIT"]
    for bad in (r.assign(pred_mu_tnk1=8), r.assign(batch_slice="CONTROL"),
                r.assign(compound_id="TNK1-C01-002"), r.assign(compound_id=["invalid", "other"])):
        with pytest.raises(ValueError):
            ingest.attach_contract(bad, folder, 1)
    with pytest.raises(ValueError, match="changed"):
        ingest.attach_contract(returned, folder, 1, "wrong")
    source = tmp_path / "external.csv"
    returned.to_csv(source, index=False)
    ingest.save_cycle_returns(source, folder)
    table, paths = load_cycle_results(tmp_path)
    assert len(paths) == 1 and table.pred_mu_tnk1.tolist() == [5., 7.]
    source.write_text("conflict")
    with pytest.raises(FileExistsError):
        ingest.save_cycle_returns(source, folder)
    (folder / "contract_to_team_b.csv").write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        load_cycle_results(tmp_path)


def test_unverified_legacy_file_requires_explicit_opt_in(tmp_path):
    folder = tmp_path / "cycle_02"
    folder.mkdir()
    pd.DataFrame([dict(compound_id="legacy", batch_slice="CONTROL", pact=5.,
                       purity_pct=99., censored=0)]).to_csv(folder / "results.csv", index=False)
    with pytest.raises(ValueError, match="no frozen contract"):
        load_cycle_results(tmp_path)
    assert len(load_cycle_results(tmp_path, allow_unverified=True)[0]) == 1


def test_boundary_values_censoring_purity_and_exact_only_metrics():
    r = pd.DataFrame(dict(batch_slice=["EXPLOIT"] * 7, pact=[6., 7., 8., 6.5, 8., np.nan, 9.],
                          pred_mu_tnk1=7., pred_ci90_low=6., pred_ci90_high=8.,
                          censored=[0, 0, 0, 1, 1, 1, 0], purity_pct=[98.] * 6 + [90.]))
    report = ingest.evaluate_prospective(r)
    assert (report["n"], report["n_exact"], report["n_excluded_purity"]) == (6, 3, 1)
    assert report["rmse"] == pytest.approx(np.sqrt(2/3))
    assert report["cov90_actual"] == 1
    assert (report["hit_1uM"], report["n_1uM"]) == (2, 4)
    assert (report["hit_100nM"], report["n_100nM"]) == (1, 5)
    tables = hit_rates(r.iloc[:6])
    assert tables["IC50<1uM"]["EXPLOIT"]["unresolved"] == 2
    assert tables["IC50<100nM"]["EXPLOIT"]["n"] == 5
    unresolved = hit_rates(r.iloc[[4]])["IC50<1uM"]["EXPLOIT"]
    assert unresolved["rate"] is None and unresolved["ci95"] is None
    for bad in (r.assign(purity_pct=101), r.assign(censored="unknown"), r.assign(assay_type="Kd")):
        with pytest.raises(ValueError):
            ingest.validate_returns(bad)


def test_holdout_is_fixed_when_adding_new_scaffolds():
    rows = pd.DataFrame(dict(uniprot_id="T", inchikey_block1=list("ABCDEFGHIJKLMN"),
                             scaffold=list("abcdefghijklmn")))
    params = ("T", .2, 3, 2, 17)
    old = build_tnk1_splits(rows.iloc[:-1], *params)
    new = build_tnk1_splits(rows, *params, frozen_test_keys=old["test_keys"])
    assert new["test_keys"] == old["test_keys"]
    assert "N" in new["dev_keys"]
    rows.loc[13, "scaffold"] = old["test_keys"][0].lower()
    with pytest.raises(ValueError, match="leakage"):
        build_tnk1_splits(rows, *params, frozen_test_keys=old["test_keys"])


def test_bad_values_and_unknown_relations_are_not_exact_measurements():
    d = pd.DataFrame(dict(value_nM=["10", np.inf, 100., 20., 0.], relation=["=", "=", "?", " ≥ ", "="]))
    clean = prepare_records(d)
    assert clean.censored.tolist() == [0, 1]
    assert np.isfinite(clean.pact).all()


def test_statistics_reject_broadcasting_and_bad_probabilities():
    with pytest.raises(ValueError):
        rmse([[1], [2]], [1, 2])
    with pytest.raises(ValueError):
        full_report([1., 2.], [1., 2.], [.2, -.1])
    with pytest.raises(ValueError):
        Calibrator().interval([1], [1])
    with pytest.raises(ValueError):
        stats.paired_seed_test([1., 2.], [1.])
    with pytest.raises(ValueError):
        stats.holm([.1, np.nan])
    with pytest.raises(ValueError):
        stats.clopper_pearson(3, 2)
    d = [1., 3., 4., 2., 0.]
    a = stats.corrected_resampled_ttest(d, np.zeros(5), k_folds=5)
    b = stats.corrected_resampled_ttest(d, np.zeros(5), n_train=80, n_test=20)
    assert a["t"] == pytest.approx(b["t"])


def test_tied_ranks_and_configurable_significance():
    scores = {k: [1., 2., 3.] for k in "abc"}
    loose = stats.friedman_nemenyi(scores, alpha=.1)
    strict = stats.friedman_nemenyi(scores, alpha=.01)
    assert loose["p"] == 1
    assert strict["critical_difference"] > loose["critical_difference"]


def test_small_reference_set_and_incompatible_features():
    ad = ApplicabilityDomain(k=5).fit([[0], [1]], np.eye(2, dtype=np.uint8))
    assert np.isfinite([ad.d_thr_lat, ad.d_thr_fp]).all()
    with pytest.raises(ValueError):
        ad.distances([[1]], [[1]])
    with pytest.raises(ValueError):
        BoundingBoxAD().fit(np.eye(3)).violations([[1]])
    with pytest.raises(ValueError):
        selectivity_stats(np.ones((2, 1)), np.ones((2, 3, 1)))


def test_acquisition_cannot_promote_malformed_or_duplicate_candidates():
    with pytest.raises(ValueError):
        acquisition.top_by_pareto([[1., np.nan], [2., 3.]], 1)
    assert acquisition.expected_improvement([7.], [0.], 7., xi=0)[0] == 0.
    pool = pd.DataFrame(dict(smiles=["A", "A", "B", "C"], passes_filters=["True", "1", "True", "False"],
                             cluster=[1, 1, 2, 3], scaffold=list("aabc"), mu=7., mu_sel=2.,
                             lcb=[4., 3., 2., 9.], ucb=8., ei=.3), index=[1] * 4)
    selected = batch.select_batch(pool, dict(exploit=2, explore=0, novel=0, control=0))
    assert selected.smiles.tolist() == ["A", "B"]
    arms = batch.select_batch(pool, dict(exploit=1, explore=0, novel=0, control=1), seed=0)
    first_random = pool.iloc[[0, 2]].sample(frac=1., random_state=0).smiles.iloc[0]
    assert arms.loc[arms.batch_slice.eq("CONTROL"), "smiles"].tolist() == [first_random]


def test_intervals_cannot_hide_missing_folds_or_crossed_limits():
    from tnk1.uq.conformal import cv_plus_from_parts, picp, MondrianConformal
    with pytest.raises(ValueError):
        cv_plus_from_parts(np.zeros((2, 1)), [[.2]])
    with pytest.raises(ValueError):
        cv_plus_from_parts(np.zeros((2, 1)), [[.2, np.nan], [.1]])
    with pytest.raises(ValueError):
        picp([1.], [2.], [0.])
    with pytest.raises(ValueError):
        MondrianConformal().fit([1., 2.], [1., 2.], [0., 1.], [1.])
