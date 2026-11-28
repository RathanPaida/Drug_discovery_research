"""A stage must record the version of the artifacts it CONSUMED, not just its own label.

THE RUN RECORD THIS MAKES HONEST. `runs/pipeline/state.json` from the v4 campaign says,
read literally:

    "rl":          {"version": "v3", "dataset_sha256": "76ab324c..."}
    "cycle":       {"version": "v3", "dataset_sha256": "76ab324c..."}
    "ens":         {"version": "v4", "dataset_sha256": "8fba70eb..."}
    "oof"/"critic"/"calibrate"/"admet"/"selectivity"/"compare": all v4

`rl` and `cycle` were launched `--version v3`, so they read the v3 table -- but the reward
they optimised came from `{proc}/ensemble`, `{proc}/calibrator.pkl`, `{proc}/ad.pkl` and
`{proc}/admet_bundles.pt`, all retrained on v4 four days earlier. None of those paths
carries a version in its name, so nothing collided and nothing warned. Six RL runs and
4,500 candidate molecules are stamped v3 and were scored by a v4 critic.

`stage_is_current` structurally cannot catch this: by mtime the v4 artifacts are OLDER
than the rl run that consumed them, so the stage is correctly "current". The mismatch is
between a stage's own label and its inputs' labels.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))


@pytest.fixture(scope="module")
def mod():
    import importlib
    return importlib.import_module("run_pipeline")


def _ctx():
    return {"proc": "/P", "runs": "/R", "ver": "v4"}


def _k(p: str) -> str:
    """`input_versions` keys are `str(Path(...))`, so the separator is the platform's."""
    return str(Path(p))


def test_a_stage_reading_a_differently_versioned_input_is_detected(mod):
    """The v4 campaign's exact shape: rl(v3) consuming ensemble(v4)."""
    ens = mod.Stage("ens", [], needs=[], makes=["{proc}/ensemble"])
    rl = mod.Stage("rl", [], needs=["{proc}/ensemble", "{proc}/rl_min/prior.pt"],
                   makes=["{runs}/rl_min/agent.pt"])
    prior = mod.Stage("prior", [], needs=[], makes=["{proc}/rl_min/prior.pt"])
    state = {"ens": {"version": "v4"}, "prior": {"version": "v3"}}
    got = mod.input_versions([ens, prior, rl], state, rl, _ctx())
    assert got[_k("/P/ensemble")] == {"stage": "ens", "version": "v4"}
    assert got[_k("/P/rl_min/prior.pt")] == {"stage": "prior", "version": "v3"}
    mixed = {k: v for k, v in got.items() if v["version"] != "v3"}
    assert set(mixed) == {_k("/P/ensemble")}, "the v4 critic must be flagged for a v3 rl run"


def test_a_clean_run_reports_no_mixing(mod):
    ens = mod.Stage("ens", [], needs=[], makes=["{proc}/ensemble"])
    rl = mod.Stage("rl", [], needs=["{proc}/ensemble"], makes=[])
    state = {"ens": {"version": "v4"}}
    got = mod.input_versions([ens, rl], state, rl, _ctx())
    assert all(v["version"] == "v4" for v in got.values())


def test_an_input_with_no_recorded_producer_is_omitted_not_guessed(mod):
    """A hand-placed or shipped artifact has no state entry. Silence beats a fabricated
    version -- the caller must not be told v4 about a file nobody stamped."""
    rl = mod.Stage("rl", [], needs=["{proc}/mystery.npz"], makes=[])
    assert mod.input_versions([rl], {}, rl, _ctx()) == {}


def test_strict_provenance_is_offered_on_the_command_line(mod):
    """Detection is useless if a publication run cannot make it fatal."""
    src = (ROOT / "scripts" / "run_pipeline.py").read_text(encoding="utf-8")
    assert '"--strict-provenance"' in src
    assert "a.strict_provenance" in src
    assert "mixed_provenance" in src, "the state entry must carry the verdict"


def test_the_live_state_file_is_still_parsed_by_the_detector():
    """If a real state.json is present, the shipped one must round-trip through json."""
    import json
    p = ROOT / "runs" / "pipeline" / "state.json"
    if not p.exists():
        pytest.skip("no local state.json")
        return
    st = json.loads(p.read_text(encoding="utf-8"))
    for k, v in st.items():
        if k.startswith("_"):
            continue
        assert isinstance(v, dict) and "version" in v, f"{k} has no version stamp"
