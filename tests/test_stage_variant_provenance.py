"""A per-variant stage must not inherit another variant's provenance record.

THE RUN THIS PINS. On 2026-11-29 ten jobs (2279-2293) were submitted to re-run the five RL
objectives whose first attempt was invalid -- `ppo`, `rloo`, `drgrpo` trained with the PPO
ratio and k3 KL formed on SEQUENCE-summed log-probabilities (see
tests/test_pg_token_scale.py and runs/_broken_sequence_scale_kl/README.txt), `grpo` and
`gflownet` collapsed (runs/_degenerate_collapse/README.txt). Nine of the ten printed

    [rl] skip - already run against v3/76ab324c1825

and exited 0. Nothing ran. `state.json` holds ONE record per stage NAME, so the last
objective to finish -- gflownet, at 01:11 that morning -- had marked `rl` current for
every other objective, while `present` was being computed from that objective's OWN
artifacts (`runs/rl_ppo/agent.pt`, which existed from the invalid run). present AND current
means skip, so the fix was never exercised and the quarantined numbers stayed on the board.

tests/test_cycle_isolation.py covers the neighbouring case: a FRESH cycle number has no
output yet, so `present` is False and the skip cannot fire. That is why cycle_11 and
cycle_12 did run. It gives no protection to a re-run of an objective, or of a cycle number,
whose directory already exists -- which is precisely what re-running after a fix means.

So the provenance key must carry the variant: `rl:ppo`, not `rl`; `cycle:23`, not `cycle`.
"""
from __future__ import annotations

import importlib.util
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load():
    """Import run_pipeline.py by path (see tests/test_cycle_isolation.py for why)."""
    import sys
    spec = importlib.util.spec_from_file_location(
        "tnk1_run_pipeline_variant", ROOT / "scripts" / "run_pipeline.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


rp = _load()

ALGOS = ("dap", "augmem", "ahc", "drgrpo", "rloo", "ppo", "grpo", "gflownet")


def _stage(name: str, *, algo: str = "dap", cycle: int = 2):
    plan = rp.build_plan("v3", "cuda", cycle, True, rl_algo=algo)
    return next(s for s in plan if s.name == name)


def test_every_rl_objective_gets_its_own_provenance_key():
    keys = {a: _stage("rl", algo=a).key for a in ALGOS}
    assert len(set(keys.values())) == len(ALGOS), f"keys collide: {keys}"
    assert keys["dap"] == "rl:dap", "even the incumbent is keyed, or it owns the bare name"
    assert "rl" not in set(keys.values()), "the bare stage name must not be a variant key"


def test_every_cycle_number_gets_its_own_provenance_key():
    keys = {c: _stage("cycle", cycle=c).key for c in (2, 11, 12, 23, 24, 25, 26, 27)}
    assert len(set(keys.values())) == 8, f"keys collide: {keys}"
    assert keys[23] == "cycle:23"


def test_a_legacy_bare_record_does_not_mark_another_objective_current():
    """The exact 2026-11-29 failure: gflownet's record must not skip ppo's re-run."""
    state = {
        "rl": {"version": "v3", "dataset_sha256": "76ab324c18254853", "at": "2026-11-29T01:11:52"},
        "cycle": {"version": "v3", "dataset_sha256": "76ab324c18254853", "at": "2026-11-29T13:02:58"},
    }
    for algo in ("ppo", "rloo", "drgrpo", "grpo", "gflownet"):
        s = _stage("rl", algo=algo)
        cur, why = rp.stage_is_current(state, s.key, "v3", "76ab324c18254853")
        assert not cur, f"{algo} inherited the shared 'rl' record ({why})"
    s = _stage("cycle", cycle=26)
    cur, why = rp.stage_is_current(state, s.key, "v3", "76ab324c18254853")
    assert not cur, f"cycle 26 inherited the shared 'cycle' record ({why})"


def test_a_variants_own_record_still_skips_it():
    """The guard must keep working, or every re-run becomes a full re-train."""
    fp = "76ab324c18254853"
    state = {"rl:augmem": {"version": "v3", "dataset_sha256": fp},
             "cycle:11": {"version": "v3", "dataset_sha256": fp}}
    assert rp.stage_is_current(state, _stage("rl", algo="augmem").key, "v3", fp)[0]
    assert rp.stage_is_current(state, _stage("cycle", cycle=11).key, "v3", fp)[0]
    # ... and a different dataset still invalidates it.
    assert not rp.stage_is_current(state, _stage("rl", algo="augmem").key, "v3", "8fba70eb")[0]


def test_each_variant_writes_its_own_log():
    """One shared cycle.log is why the cycle_11..cycle_15 funnels are unrecoverable."""
    names = {a: _stage("rl", algo=a).log_name for a in ALGOS}
    assert len(set(names.values())) == len(ALGOS), f"log names collide: {names}"
    for n in names.values():
        assert ":" not in n, f"{n} is not a usable filename"
    assert names["ppo"] == "rl_ppo"
    assert _stage("cycle", cycle=23).log_name == "cycle_23"


def test_non_variant_stages_keep_their_bare_name():
    """Only `rl` and `cycle` are per-variant; nothing else may move its record."""
    plan = rp.build_plan("v3", "cuda", 2, True, rl_algo="dap")
    moved = {s.name: s.key for s in plan if s.key != s.name}
    assert set(moved) == {"rl", "cycle"}, f"unexpected re-keying: {moved}"


def test_the_cycle_stage_resolves_its_agents_rl_record():
    """`input_versions` looks producers up in state.json, so it must use the same keys.

    Without this the cycle stage cannot tell which version its agent was trained against,
    which is the one check that would have caught the v3-agent/v4-critic mix.
    """
    plan = rp.build_plan("v3", "cuda", 26, True, rl_algo="grpo")
    rl = next(s for s in plan if s.name == "rl")
    cyc = next(s for s in plan if s.name == "cycle")
    state = {rl.key: {"version": "v3", "dataset_sha256": "76ab324c18254853"}}
    ctx = {"proc": "P", "runs": "R", "ver": "v3", "cyc": 26}
    got = rp.input_versions(plan, state, cyc, ctx)
    agent = str(rp.expand("{runs}/rl_grpo/agent.pt", ctx))
    assert agent in got, f"the grpo agent was not traced to {rl.key}: {got}"
    assert got[agent] == {"stage": "rl:grpo", "version": "v3"}
