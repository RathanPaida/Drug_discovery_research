"""Offline checks. No docking program, external registry or trained model is needed."""
import io
import json
from pathlib import Path
from types import SimpleNamespace
import urllib.error
import urllib.request

import numpy as np
import pandas as pd
import pytest

from scripts import dock_40_molecules_tnk1 as docking
from scripts.finalize_candidates import screened_pool, route_evidence
from tnk1.docking.validation import read_pose, validate_protocol
from tnk1.utils.common import sha256_file
from tnk1.utils.validation import flags, numbers


def atom(x, residue=1):
    return f"ATOM      1  C   LIG A{residue:4d}    {x:8.3f}{0.:8.3f}{0.:8.3f}  1.00  0.00     0.000 C\n"


def model(number, score, x):
    return f"MODEL {number}\nREMARK VINA RESULT: {score} 0 0\n{atom(x)}ENDMDL\n"


def test_pose_scoring_and_contact_come_from_same_model(tmp_path):
    receptor, ligand, pose = [tmp_path / n for n in ("r", "l", "p")]
    receptor.write_text(atom(0, 195))
    ligand.write_text(atom(1))
    pose.write_text(model(1, -7, 4) + model(2, -6, 1))
    assert read_pose(pose, ligand, receptor) == (-7, 2, 4)
    for bad in (model(1, "nan", 2), model(1, -7, np.inf), model(2, -7, 2),
                model(1, -7, 1).split("ENDMDL")[0], model(1, -6, 2) + model(1, -7, 1)):
        pose.write_text(bad)
        with pytest.raises(ValueError):
            read_pose(pose, ligand, receptor)
    pose.write_text(model(1, -7, 1))
    ligand.write_text(atom(1) + atom(2))
    with pytest.raises(ValueError, match="counts"):
        read_pose(pose, ligand, receptor)


def test_no_stale_pose_on_missing_output_and_real_failure_rate(tmp_path, monkeypatch):
    receptor = tmp_path / "receptor"
    receptor.write_text(atom(0, 195))
    stale = tmp_path / "old_docked.pdbqt"
    stale.write_text(model(1, -99, 1))

    def prepare(smiles, path):
        path.write_text(atom(0))
        return True

    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        if len(calls) == 2:
            Path(cmd[cmd.index("--out") + 1]).write_text(model(1, -7.25, 3))
        return SimpleNamespace(returncode=0, stdout="1  -88.0", stderr="")

    monkeypatch.setattr(docking, "prepare_ligand_pdbqt", prepare)
    monkeypatch.setattr(docking.subprocess, "run", fake_run)
    monkeypatch.setattr("tnk1.docking.validation.cpu_budget", lambda: 2)
    rows = [docking.run_docking_single(cid, "TEST", "C", receptor, "fake", tmp_path, 2, 137)
            for cid in ("old", "new")]
    assert not rows[0]["docking_success"] and rows[0]["docking_affinity_kcal_mol"] is None
    assert rows[1]["docking_affinity_kcal_mol"] == -7.25
    assert rows[1]["pose_sha256"] == sha256_file(tmp_path / "new_docked.pdbqt")
    for cmd in calls:
        assert cmd[cmd.index("--seed") + 1] == "137"
        assert cmd[cmd.index("--cpu") + 1] == "2"
    summary = docking.summarize(pd.DataFrame(rows))
    assert summary["docking_success_fraction"] == 0.5
    assert summary["mean_affinity_kcal_mol"] == -7.25
    assert summary["hinge_contact_rate"] == "1/1"


def test_receptor_warnings_are_visible(tmp_path):
    from tnk1.docking.validation import validate_receptor
    receptor = tmp_path / "prepared.pdbqt"
    receptor.write_text(atom(0, 195))
    with pytest.warns(RuntimeWarning, match="charges are zero"):
        xyz, notes = validate_receptor(receptor)
    assert xyz.shape == (1, 3) and notes


def test_fail_closed_on_invalid_protocol_flags_and_scores():
    with pytest.raises(ValueError, match="distinct"):
        validate_protocol({"seeds": [42, 42]})
    assert flags(pd.Series(["False", "TRUE", "0", "1"])).tolist() == [False, True, False, True]
    with pytest.raises(ValueError):
        flags(pd.Series(["unknown"]))
    with pytest.raises(ValueError):
        numbers(pd.Series([np.nan]), low=0, high=1)


def test_docking_decisions_match_exact_pool():
    from scripts.run_stage8_cycle import select_docked
    pool = pd.DataFrame({"smiles": ["C", "CC"]})
    decisions = pool.iloc[::-1].assign(docking_ok=["False", "True"])
    assert select_docked(pool, decisions).smiles.tolist() == ["C"]
    for bad in (decisions.iloc[:1], decisions.assign(smiles=["CC", "CC"]),
                decisions.assign(docking_success=False), decisions.assign(docking_ok="maybe")):
        with pytest.raises(ValueError):
            select_docked(pool, bad)


def test_stale_screen_inputs_and_unverified_routes_are_rejected(tmp_path):
    protocol = tmp_path / "protocol"
    protocol.write_text("test")
    table = tmp_path / "algo" / "novel_route_screened_candidates.csv"
    table.parent.mkdir()
    table.write_text("changed")
    meta = dict(status="ready", protocol_sha256=sha256_file(protocol), tables={"algo": "old"},
                retro_max_steps=4, retro_min_state_score=.85)
    (tmp_path / "screen_inputs.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="Changed screening input"):
        screened_pool(tmp_path, protocol)
    row = SimpleNamespace(retro_ok=True, route_method="aizynthfinder", stock_name="zinc",
                          state_score=.9, n_steps=2, routes_json="[]")
    assert not route_evidence(row, meta)
    row.routes_json = '[{"type":"mol"}]'
    assert not route_evidence(row, meta)
    row.routes_json = '[{"type":"mol","children":[{"type":"reaction","children":[{"type":"mol"}]}]}]'
    assert route_evidence(row, meta)
    row.route_method = "brics"
    assert not route_evidence(row, meta)


def test_registry_failures_do_not_establish_absence(monkeypatch):
    pytest.importorskip("rdkit")
    from tnk1.novelty.verifier import NoveltyVerifier as V
    key = "A" * 14 + "-" + "B" * 10 + "-N"

    def missing(url, **kwargs):
        raise urllib.error.HTTPError(str(url), 404, "missing", {}, io.BytesIO(b"not a registry response"))

    monkeypatch.setattr(urllib.request, "urlopen", missing)
    assert V.check_pubchem_batch([key])[key] is None
    assert V.check_unichem_single(key)[0] is None

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"{}"))
    assert V.check_pubchem_batch([key])[key] is None
    assert V.check_unichem_single(key)[0] is None


def test_local_scan_keeps_the_contract_and_unrounded_similarity(tmp_path, monkeypatch):
    pytest.importorskip("rdkit")
    from scripts.scan_similarity_788k import main
    from tnk1.novelty import verifier

    class Local:
        def require_stores(self):
            return None

        def smiles_to_inchikey(self, smiles):
            return "KEY", "KEY"

        def compute_max_tanimoto(self, smiles):
            return np.array([.84991])

    monkeypatch.setattr(verifier, "NoveltyVerifier", Local)
    contract = tmp_path / "contract_to_team_b.csv"
    contract.write_text("compound_id,canonical_smiles\nC01,CC\n")
    digest = sha256_file(contract)
    assert main(["--contract", str(contract)]) == 0
    assert digest == sha256_file(contract)
    assert not (tmp_path / "contract_novel_team_b.csv").exists()
    rows = pd.read_csv(tmp_path / "local_similarity_788k.csv")
    assert rows.max_tanimoto_kinome788k.iloc[0] == pytest.approx(.84991)


def test_figure_rows_are_matched_by_id_and_structure():
    pytest.importorskip("matplotlib")
    from scripts.generate_paper_figures import _matched
    c = pd.DataFrame({"compound_id": ["a", "b"], "canonical_smiles": ["C", "CC"]})
    d = c.iloc[::-1].assign(score=[-6., -7.])
    assert _matched(c, d).score.tolist() == [-7., -6.]
    with pytest.raises(ValueError, match="match"):
        _matched(c, d.assign(canonical_smiles="CC"))
    with pytest.raises(ValueError, match="match"):
        _matched(c, d.iloc[:1])
