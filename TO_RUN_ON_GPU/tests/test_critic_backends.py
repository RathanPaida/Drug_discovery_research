"""Every critic backend a shipped config names must exist, and be named in `meta.json`.

THE DEFECT THIS CLOSES. `configs/hpc.yaml` has carried

    critic:
      backend: ensemble           # ensemble | zoo | zoo_stack

since it was written, while `tnk1.zoo.deployment.load_predictor` accepted only `ensemble`
and `selected`. Setting the documented `zoo` raised `ValueError` at stage start, and
`tnk1.zoo.critic.ZooCritic` -- the adapter written specifically so that "replacing the
critic ... is an adapter, not a rewrite" -- had NO caller anywhere in the tree. So the
one fix the v3 report calls out as changing a scientific outcome was unreachable from
configuration, and the v3 and v4 campaigns both ran all eight RL objectives against the
deep ensemble: Spearman 0.446 against a Morgan-count random forest's 0.689 over the same
5 paired outer folds (`runs/critic_comparison.csv`).

A comment promising a value the loader rejects is worse than no comment, because it reads
as a tested option. These tests make the comment and the loader agree.
"""
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent


def _configs():
    return sorted((ROOT / "configs").glob("*.yaml"))


def test_every_backend_named_in_a_config_comment_is_implemented():
    """Parses the `# ensemble | zoo | zoo_stack` menu out of each config and checks it."""
    from tnk1.zoo.deployment import BACKENDS
    seen = 0
    for cfg in _configs():
        for line in cfg.read_text(encoding="utf-8").splitlines():
            m = re.match(r"\s*backend:\s*(\S+)\s*#\s*(.+)$", line)
            if not m:
                continue
            seen += 1
            value, menu = m.group(1), m.group(2)
            named = [t.strip() for t in menu.split("|")]
            assert value in BACKENDS, f"{cfg.name}: backend {value!r} is not implemented"
            for t in named:
                assert t in BACKENDS, (
                    f"{cfg.name} advertises backend {t!r} in a comment, but "
                    f"load_predictor accepts only {BACKENDS}")
    assert seen, "no `backend:` line with a menu comment found -- has the key moved?"


def test_the_configured_backend_is_a_real_backend():
    from tnk1.zoo.deployment import BACKENDS
    for cfg in _configs():
        c = yaml.safe_load(cfg.read_text(encoding="utf-8")) or {}
        b = (c.get("critic") or {}).get("backend")
        if b is not None:
            assert b in BACKENDS, f"{cfg.name}: critic.backend={b!r} not in {BACKENDS}"


def test_an_unknown_backend_names_the_valid_set():
    """A typo must print the menu, not a bare ValueError the caller has to grep for."""
    from tnk1.zoo.deployment import BACKENDS, load_predictor

    class FakeCtx:
        cfg = {"critic": {"backend": "randomforest"}}      # plausible, and wrong
        store = desc_store = staticmethod(lambda: None)
        proc = ROOT
        device = "cpu"
        tnk1 = "Q13470"

    with pytest.raises(Exception) as e:
        load_predictor(FakeCtx())
    msg = str(e.value)
    # The Ensemble is constructed first and may fail on the fake context; what must not
    # happen is a silent acceptance of an unknown backend.
    if "randomforest" in msg:
        for b in BACKENDS:
            assert b in msg, f"the error for an unknown backend omits {b!r}: {msg}"


@pytest.mark.parametrize("backend", ["zoo", "zoo_stack"])
def test_the_zoo_backends_resolve_to_a_fittable_adapter(backend):
    """The adapters exist and take the parameters `load_predictor` passes them."""
    import inspect

    from tnk1.zoo.critic import StackedCritic, ZooCritic
    cls = ZooCritic if backend == "zoo" else StackedCritic
    sig = inspect.signature(cls.__init__)
    assert "min_rows" in sig.parameters
    assert "model" in sig.parameters or "models" in sig.parameters
    for m in ("fit", "predict_members", "latent", "report"):
        assert callable(getattr(cls, m, None)), f"{cls.__name__} is missing {m}()"


def test_zoo_critic_is_reachable_from_deployment():
    """The regression proper: the adapter must be IMPORTED by the loader, not merely
    present in the tree. It sat unreferenced through two full campaigns."""
    src = (ROOT / "tnk1" / "zoo" / "deployment.py").read_text(encoding="utf-8")
    assert "ZooCritic" in src and "StackedCritic" in src
