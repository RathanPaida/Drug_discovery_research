"""The policy-gradient family must form its ratio and its KL on the PER-TOKEN scale.

WHAT THIS GUARDS. `SmilesRNN.nll` sums log-probabilities over tokens, deliberately: DAP's
augmented likelihood adds `sigma * score` to a whole-sequence log probability, so the two
terms have to share a scale. `policy_grad.py` inherited those sums and used them in two
places that EXPONENTIATE a difference of log-probabilities -- the PPO ratio
`exp(logP_new - logP_old)` and the k3 KL estimator `exp(d) - 1 - d`. Both are defined on
per-token quantities, where d is a few hundredths of a nat. On the sequence scale d is
tens of nats, and the whole v3 campaign ran that way:

    median ratio_mean  24.7 (drgrpo), 9.6 (ppo)      PPO expects ~1.0
    median kl          42.6 (drgrpo), 66.9 (rloo)    expects ~0.01
    max kl             2.6e11 (rloo), i.e. exp(26 nats)
    kl_coef * kl       85-100% of the loss on every step with |loss| > 100

The clip band [0.8, 1.2] was therefore saturated on essentially every step, and all four
algorithms finished at or below the prior baseline (rloo strictly below it). None of that
was visible in the verdict, which simply read "NO CLEAR IMPROVEMENT" -- a sentence about
the algorithms that was really a sentence about a float overflow.

The numeric bounds below are deliberately loose. They are not tuned thresholds; they are
the difference between arithmetic and overflow.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="torch is required for the rl_min tests")

from rl_min.algos import common as C  # noqa: E402
from rl_min.algos.policy_grad import train_policy_gradient  # noqa: E402
from rl_min.dap import DAPConfig  # noqa: E402
from rl_min.model import SmilesRNN  # noqa: E402
from rl_min.vocab import Vocabulary  # noqa: E402

SMILES = ["CCO", "c1ccccc1", "CC(=O)Oc1ccccc1C(=O)O", "Clc1ccccc1", "c1cc[nH]c1",
          "Nc1ncnc2[nH]cnc12", "COc1cc2ncnc(N)c2cc1OC", "CCCCCCCC", "c1ccc2ccccc2c1",
          "CC(C)(C)c1ccccc1O"]


@pytest.fixture(scope="module")
def rig():
    torch.manual_seed(0)
    v = Vocabulary.from_smiles(SMILES)
    prior = SmilesRNN(len(v.itos), emb=16, hidden=32, layers=1, pad_id=v.pad)
    agent = SmilesRNN(len(v.itos), emb=16, hidden=32, layers=1, pad_id=v.pad)
    agent.load_state_dict(prior.state_dict())
    return v, prior, agent


# ───────────────────────────────────────────────── the model exposes the token scale

def test_token_logp_sums_to_the_negative_nll(rig):
    """The new accessor must be the same arithmetic as `nll`, only unreduced -- otherwise
    DAP and the policy-gradient family are optimising two different likelihoods."""
    v, _, agent = rig
    seqs = torch.stack([torch.tensor(v.encode(s) + [v.pad] * (40 - len(v.encode(s))))
                        for s in SMILES[:4]])
    tok_lp, mask = agent.token_logp(seqs)
    assert tok_lp.shape == mask.shape
    assert torch.allclose(tok_lp.sum(1), -agent.nll(seqs), atol=1e-5)


def test_padding_contributes_no_log_probability(rig):
    v, _, agent = rig
    seqs = torch.stack([torch.tensor(v.encode(s) + [v.pad] * (40 - len(v.encode(s))))
                        for s in SMILES[:4]])
    tok_lp, mask = agent.token_logp(seqs)
    assert float((tok_lp.detach() * (1 - mask)).abs().sum()) == 0.0
    assert (mask.sum(1) > 0).all()


# ───────────────────────────────────────────────────────── the estimator is on-scale

def test_approx_kl_without_token_counts_overflows_on_sequence_sums():
    """Documents the bug: the same inputs, with and without `n_tokens`."""
    rng = np.random.default_rng(0)
    n_tok = np.full(64, 25.0)
    old = -rng.uniform(20, 30, 64)                 # sequence-summed logP, as `nll` gives
    new = old + rng.normal(0, 8, 64)              # a few tenths of a nat PER TOKEN
    assert C.approx_kl(new, old) > 100             # nonsense, and this is the v3 behaviour
    assert C.approx_kl(new, old, n_tokens=n_tok) < 1.0


def test_approx_kl_is_still_zero_at_equality_and_non_negative():
    rng = np.random.default_rng(1)
    x = rng.normal(-25, 3, 32)
    assert abs(C.approx_kl(x, x, n_tokens=np.full(32, 25.0))) < 1e-12
    for _ in range(20):
        a, b = rng.normal(-25, 3, 32), rng.normal(-25, 3, 32)
        assert C.approx_kl(a, b, n_tokens=np.full(32, 25.0)) >= -1e-12


def test_approx_kl_is_finite_even_for_a_diverged_policy():
    """A diverged run must still report a comparable number, not `inf`."""
    k = C.approx_kl(np.zeros(8), np.full(8, -500.0))
    assert np.isfinite(k) and k > 0


# ──────────────────────────────────────────────── and the trainers stay in arithmetic

@pytest.mark.parametrize("algo", ["ppo", "grpo", "drgrpo", "rloo"])
def test_the_loss_and_the_ratio_stay_on_scale(rig, algo):
    """The regression test proper. Four steps is enough: in the v3 run the median step
    was already 10-1000x out, so this does not depend on catching a rare blow-up."""
    v, prior, agent = rig
    import copy
    agent = copy.deepcopy(agent)
    rng = np.random.default_rng(2)

    def scorer(smis):
        n = len(smis)
        return {"score": rng.uniform(0, 1, n).tolist(),
                "valid": [bool(s) for s in smis],
                "scaffold": [None] * n}

    cfg = DAPConfig(steps=4, batch_size=16, max_len=40, seed=0, df_min_score=0.4)
    cfg.kl_coef, cfg.pg_clip, cfg.pg_epochs = 0.02, 0.2, 2
    hist, _ = train_policy_gradient(prior, agent, v, scorer, cfg, device="cpu",
                                    log_every=10**9, algo=algo)
    assert len(hist) == 4
    for h in hist:
        assert np.isfinite(h["loss"]), f"{algo}: non-finite loss"
        assert abs(h["loss"]) < 100, f"{algo}: |loss| = {h['loss']:.3g}, the v3 defect"
        assert 0.0 <= h["kl"] < 1.0, f"{algo}: kl = {h['kl']:.3g} is not a per-token KL"
        assert np.isfinite(h["approx_kl"]) and h["approx_kl"] < 10.0
        # rloo is unclipped and reports a constant 1.0 by construction
        assert 0.2 < h["ratio_mean"] < 5.0, f"{algo}: ratio_mean = {h['ratio_mean']:.3g}"
