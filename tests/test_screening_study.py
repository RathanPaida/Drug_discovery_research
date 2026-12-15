"""Small offline fixtures for the TNK1 development and screening boundaries."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from tnk1.evaluation import retrieval, stats


def test_reference_structures_and_substitution(tmp_path):
    pytest.importorskip("rdkit")
    from rdkit import Chem
    from tnk1.docking.references import control_similarity, reference_panel, docking_controls
    ref = reference_panel()
    assert ref.name.tolist() == ["dasatinib", "bosutinib", "tp-0903"]
    assert ref.inchikey.iloc[-1] == "YUAALFPUEOYPNX-UHFFFAOYSA-N"
    assert len(docking_controls(ref)) == 3
    assert control_similarity(ref)(Chem.MolFromSmiles(ref.smiles.iloc[-1])) == 1.
    ref.loc[2, "smiles"] = ref.smiles.iloc[0]
    ref.to_csv(tmp_path / "panel.csv", index=False)
    with pytest.raises(ValueError, match="identity mismatch"):
        reference_panel(tmp_path / "panel.csv")


def test_constant_differences_keep_holm_family_and_valid_json():
    failed = stats.corrected_resampled_ttest(np.ones(5), np.zeros(5), k_folds=5)
    valid = {"p": .04}
    stats.adjust_comparisons([failed, valid])
    assert failed["t"] is failed["p"] is failed["p_holm"] is None
    assert valid["p_holm"] == pytest.approx(.08)
    json.dumps([failed, valid], allow_nan=False)


def test_support_excludes_entire_query_fold_and_checks_scaffolds():
    pytest.importorskip("rdkit")
    rows = pd.DataFrame(dict(row=[5, 6, 7], fold=[3, 3, 9], key=["a", "b", "c"],
                             smiles=["CCO", "CCN", "c1ccccc1"], assay=["IC50"] * 3,
                             scaffold=["a", "b", "c"]))
    assert np.all(retrieval.training_similarity(rows) < 1.)
    with pytest.raises(ValueError, match="scaffold crosses"):
        retrieval.training_similarity(rows.assign(scaffold=["x", "b", "x"]))
    with pytest.raises(ValueError, match="duplicate"):
        retrieval.training_similarity(pd.concat([rows, rows]))


def test_fold_budget_cutoff_ties_and_binding_are_separate():
    rows = pd.DataFrame(dict(fold=[0] * 4 + [1] * 2 + [0] * 4, scaffold=list("abcdefghij"),
                             assay=["IC50"] * 6 + ["Kd"] * 4,
                             y=[8, 6, 4, 5, 9, 9, 7, 8, 8, 8],
                             train_similarity=[.65] + [.2] * 9,
                             ordered=[9, 8, 7, 6, 10, 10, 9, 8, 7, 6], tied=[1] * 10))
    result = retrieval.summarize(rows, ["ordered", "tied"])
    full, distant, binding, _ = result
    assert full["n_ranked_folds"] == 1 and full["budget_used"] == 3
    assert full["models"]["ordered"]["hits"] == 1
    assert full["models"]["ordered"]["enrichment"] == pytest.approx(4/3)
    assert full["models"]["tied"]["hits"] == .75
    assert full["models"]["tied"]["enrichment"] == 1
    assert distant["n"] == 5 and distant["models"]["ordered"]["precision"] is None
    assert binding["models"]["ordered"]["hits"] == 3
    json.dumps(result, allow_nan=False)
    with pytest.raises(ValueError, match="nonfinite"):
        retrieval.summarize(rows.assign(ordered=np.nan), ["ordered"])


def test_missing_censored_or_different_offtarget_assays_cannot_prove_selectivity():
    target = pd.DataFrame(dict(key=["a", "b"], smiles=["CCO", "CCN"],
                               assay=["IC50", "IC50"], y=[8., 8.]))
    off = pd.DataFrame(dict(inchikey_block1=["a", "a", "b", "b", "b"],
                            smiles=["CCO", "CCO", "CCN", "CCN", "CCN"],
                            standard_type=["IC50", "IC50", "IC50", "Kd", "IC50"],
                            uniprot_id=["x", "y", "x", "y", "y"], censored=[0, 0, 0, 0, 1],
                            pact=[6., 6.5, 5., 5., 5.]))
    report = retrieval.panel_coverage(target, off, ["x", "y"], 1.5)
    primary, kd = report["results"]
    assert primary["n_any"] == 2 and primary["n_complete"] == 1
    assert primary["n_complete_active_and_selective"] == 1
    assert kd["n_complete"] == 0
    empty = retrieval.panel_coverage(target, off.iloc[:0], ["x"], 1.5)
    assert empty["results"][0]["n_any"] == 0


def test_absolute_gate_and_reserved_calibration():
    from scripts.run_stage8_cycle import screen_thresholds, audit_training_rows
    pool = pd.DataFrame(dict(mu=[6., 8., 5., np.nan], mu_sel=[1.5, 1.4, 2., 2.]))
    spec = {"min_predicted_pactivity": 6., "min_selectivity_margin": 1.}
    passed, info = screen_thresholds(pool, spec, 1.5)
    assert passed.mu.tolist() == [6.] and info["both_passed"] == 1
    ctx = SimpleNamespace(dev_keys={"a", "b"}, cfg={"critic": {"backend": "selected"}},
                          tnk1_rows=lambda keys, censored: pd.DataFrame({"scaffold": sorted(keys)}))
    meta = dict(train_keys=["a"], calibration_keys=["b"], calibration_scaffolds=["b"])
    assert audit_training_rows(ctx, meta).scaffold.tolist() == ["a"]
    with pytest.raises(ValueError, match="reserved"):
        audit_training_rows(ctx, dict(meta, calibration_scaffolds=["a"]))


def test_shortlist_refills_after_known_and_close_structures():
    pytest.importorskip("rdkit")
    from scripts.run_campaign import shortlist_order, local_shortlist
    pool = pd.DataFrame(dict(inchikey_block1=list("abcd"), scaffold=list("xxyz"),
                             smiles=["CCO", "CCN", "CO", "CN"], in_domain=[1, 1, 1, 0],
                             pactivity_lower=[9., 8., 7., 10.], mu_sel=[2.] * 4, R=[.9] * 4))
    ranked = shortlist_order(pool)
    assert ranked.inchikey_block1.tolist() == ["a", "c", "d", "b"]
    store = SimpleNamespace(known_inchikeys14={"a"},
                            compute_max_tanimoto=lambda smiles: np.array([.65 if s == "CO" else .3 for s in smiles]))
    checked = local_shortlist(ranked, store, lambda mol: 0., .65, limit=2)
    assert checked.inchikey_block1.tolist() == ["d", "b"]


def test_missing_censor_flag_cannot_become_exact():
    from scripts.run_stage1_data import censor_flags
    assert censor_flags(pd.Series([True, False])).tolist() == [1, 0]
    with pytest.raises(ValueError, match="censoring"):
        censor_flags(pd.Series([0., np.nan, .5]))
