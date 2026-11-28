"""A collapsed RL run must be called collapsed, and GFlowNet must not collapse silently.

TWO SENTENCES THE v3/v4 CAMPAIGN WROOTE THAT WERE FALSE ABOUT WHAT HAPPENED:

    grpo      uniqueness 0.175, 9.9 scaffolds of 128   -> "LEARNED"
    gflownet  validity 0.002,   0.2 scaffolds of 128   -> "NO CLEAR IMPROVEMENT"

The verdict was `"LEARNED" if last > base["score_mean"] * 1.5`, a reward comparison --
and mean reward rises in BOTH degenerate directions. A policy emitting one molecule 128
times has it scored 128 times; a policy emitting garbage collects the reward floor. So
grpo read as a success while piling onto ten scaffolds, and gflownet read as a merely
unsuccessful algorithm while emitting 99.8% invalid SMILES.

The consequences were not cosmetic: grpo's agent could then supply only 9,683 of the
200,000 unique SMILES Stage 8 requires, so `cycle_16` fail-closed and is absent, and
gflownet's `cycle_17` is a header with no rows.

GFlowNet's own cause is separate and structural: trajectory balance is satisfied whenever
`log_z + log_pf - beta*log_r == 0`, which constrains log_z AGAINST the policy likelihood
rather than constraining the policy. Drifting to improbable garbage while log_z rises to
match satisfies it exactly. Both shipped configs had `gfn_prior_weight: 0.0`, so nothing
opposed the drift, and `clip_grad_norm_` was applied to `agent.parameters()` only -- the
one parameter with a 1000x learning rate was the only one unclipped. log_z duly ramped
0.10 -> 93.72, which is 0.094/step for 1000 steps.
"""
import numpy as np
import pytest

from rl_min.algos import common as C

# The eight real tails, from runs/rl_*/history.csv (last 50 steps), batch 128.
CAMPAIGN = {
    "ahc":      (0.983, 0.955, 116.5, False),
    "augmem":   (0.925, 1.000, 116.2, False),
    "dap":      (0.945, 0.971, 115.3, False),
    "drgrpo":   (0.943, 1.000, 118.0, False),
    "ppo":      (0.967, 1.000, 114.9, False),
    "rloo":     (0.840, 1.000, 107.0, False),
    "grpo":     (0.996, 0.175,   9.9, True),     # mode collapse, called LEARNED
    "gflownet": (0.002, 1.000,   0.2, True),     # invalid SMILES, called NO CLEAR IMPROVEMENT
}


def _hist(validity, uniq, scaf, n=50):
    return [{"validity": validity, "uniqueness": uniq, "n_scaffolds": scaf}] * n


@pytest.mark.parametrize("name", sorted(CAMPAIGN))
def test_the_guard_reproduces_the_campaign_verdicts_it_should_have_given(name):
    validity, uniq, scaf, want = CAMPAIGN[name]
    got = C.degeneracy_report(_hist(validity, uniq, scaf), 128)
    assert got["degenerate"] is want, f"{name}: {got['reason']}"
    if want:
        assert got["reason"] != "none"


def test_every_healthy_run_clears_every_floor_with_margin():
    """If a threshold were close to a real healthy run, it would be a tuned number rather
    than a guard. The smallest healthy margin is what this pins."""
    f = C.DEGENERACY_FLOORS
    healthy = {k: v for k, v in CAMPAIGN.items() if not v[3]}
    assert min(v[0] for v in healthy.values()) > f["validity"] * 1.5
    assert min(v[1] for v in healthy.values()) > f["uniqueness"] * 1.5
    assert min(v[2] / 128 for v in healthy.values()) > f["scaffold_frac"] * 1.5


def test_a_collapse_names_which_quantity_failed():
    r = C.degeneracy_report(_hist(0.002, 1.0, 0.2), 128)
    assert "validity" in r["reason"]
    r = C.degeneracy_report(_hist(0.99, 0.175, 9.9), 128)
    assert "uniqueness" in r["reason"] and "collapse" in r["reason"]


def test_an_empty_or_short_history_is_not_called_degenerate():
    """A run that has not started has not collapsed; a false abort is its own failure."""
    assert C.degeneracy_report([], 128)["degenerate"] is False
    one = C.degeneracy_report(_hist(0.95, 1.0, 115.0, n=1), 128)
    assert one["degenerate"] is False and one["tail"]["steps"] == 1


def test_missing_keys_do_not_crash_or_fabricate_a_collapse():
    """`dap`'s history predates some of these columns."""
    r = C.degeneracy_report([{"score_mean": 0.4}] * 50, 128)
    assert r["degenerate"] is False


def test_the_window_looks_at_the_TAIL_not_the_whole_run():
    """A run that collapses only at the end must still be caught -- gflownet's first 50
    steps were validity 0.912."""
    hist = _hist(0.912, 1.0, 115.7, n=200) + _hist(0.002, 1.0, 0.2, n=50)
    assert C.degeneracy_report(hist, 128, window=50)["degenerate"] is True
    assert C.degeneracy_report(hist, 128, window=250)["degenerate"] is False


# ------------------------------------------------------ the gflownet trainer's own guards

def test_log_z_is_inside_the_gradient_clip():
    """It was excluded, and it is the parameter with the 1000x learning rate."""
    src = __import__("inspect").getsource(
        __import__("rl_min.algos.gflownet", fromlist=["x"]))
    assert "clip_grad_norm_(list(agent.parameters()) + [log_z]" in src, (
        "log_z must be clipped with the policy, not left out of it")


def test_the_prior_anchor_is_on_by_default_in_every_shipped_config():
    """`gfn_prior_weight: 0.0` is the setting the v3 run collapsed under."""
    from pathlib import Path

    import yaml
    root = Path(__file__).resolve().parent.parent
    seen = 0
    for p in sorted((root / "configs").glob("*.yaml")):
        cfg = yaml.safe_load(p.read_text(encoding="utf-8")) or {}

        def find(d, key="gflownet"):
            if isinstance(d, dict):
                for k, v in d.items():
                    if k == key:
                        return v
                    r = find(v, key)
                    if r is not None:
                        return r
            return None
        g = find(cfg)
        if not g:
            continue
        seen += 1
        assert float(g.get("gfn_prior_weight", 0.0)) > 0.0, (
            f"{p.name}: gfn_prior_weight is 0, which is the pure-TB setting that drove "
            f"validity to 0.002. TB alone does not pin validity.")
    assert seen, "no gflownet config block found -- has the key moved?"


def test_the_new_gflownet_keys_are_declared_so_they_are_not_silently_ignored():
    from rl_min.algos import EXTRA_CONFIG_KEYS
    for k in ("gfn_logz_max", "gfn_guard_after", "gfn_guard_every"):
        assert k in EXTRA_CONFIG_KEYS["gflownet"], k
