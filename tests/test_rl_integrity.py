"""CPU regression checks for the full RL path. No feature store or real model is needed."""
import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rdkit")

from rl_min import artifacts
from rl_min.algos import ALGOS, get_trainer
from rl_min.algos.policy_grad import _reduce_tokens, _token_kl
from rl_min.dap import DAPConfig, ReplayMemory, ScaffoldFilter, prepare_policy, score_rollout
from rl_min.model import SmilesRNN, encode_batch
from rl_min.run_rl import prior_baseline, rejection_reason
from rl_min.scorer import PipelineScorer
from rl_min.vocab import Vocabulary
from tnk1.utils.common import sha256_file


def policy():
    torch.manual_seed(123)
    vocab = Vocabulary(["C", "O"])
    model = SmilesRNN(len(vocab), emb=4, hidden=8, layers=2, dropout=0.7)
    return vocab, model


def test_sample_likelihood_and_vocabulary_are_consistent(tmp_path):
    vocab, prior = policy()
    agent = copy.deepcopy(prior)
    prepare_policy(prior, agent, vocab, DAPConfig(), "cpu")
    assert agent.training and not prior.training and not any(p.requires_grad for p in prior.parameters())
    seqs, sampled = agent.sample_with(vocab, 8, max_len=8, temperature=0.65)
    chosen, mask, lp = agent.token_distribution(seqs, 0.65)
    assert agent.training and not (seqs[:, 1:] == vocab.bos).any()
    assert torch.isfinite(chosen).all() and torch.isfinite(lp).all()
    assert (chosen[mask == 0] == 0).all()
    torch.testing.assert_close(lp.exp().sum(-1), torch.ones_like(mask))
    torch.testing.assert_close(sampled, agent.nll(seqs, 0.65), atol=1e-5, rtol=1e-5)
    path = tmp_path / "model.pt"
    agent.save(path, vocab)
    with pytest.raises(ValueError, match="token order"):
        SmilesRNN.load(path).check_vocab(Vocabulary(["O", "C"]))


def test_truncation_is_invalid_and_replay_is_refreshed_once():
    vocab, _ = policy()
    replay = ReplayMemory(4)
    replay.add(["CO", "OC"], [0.9, 0.8], ["CO", "CO"])
    assert len(replay.smiles) == 1
    calls = []

    def score(batch):
        calls.append(list(batch))
        return dict(score=[0.7, 1.0, 0.2], scaffold=["ring", "bad", "other"])

    seqs = encode_batch(vocab, ["CC", "OO"])
    seqs[1, -1] = vocab.stoi["O"]
    filt = ScaffoldFilter(bucket=1)
    _, values, valid, _, keys = score_rollout(seqs, vocab, score, filt, replay)
    assert calls == [["CC", "", "OC"]]
    assert valid.tolist() == [True, False] and values.tolist() == [0.7, 0.0]
    assert keys == ["CC", ""] and replay.scores == [0.2]
    assert "bad" not in filt.counts
    filt.counts["other"] = 1
    score_rollout(seqs, vocab, score, filt, replay)
    assert not replay.smiles and not replay.identities


@pytest.mark.parametrize("reward", [np.nan, np.inf, -0.1, 1.1])
def test_invalid_rewards_rejected(reward):
    vocab, _ = policy()
    with pytest.raises(ValueError, match="finite rewards"):
        score_rollout(encode_batch(vocab, ["C"]), vocab,
                      lambda _: {"score": [reward]}, ScaffoldFilter())


def test_reward_cache_follows_schedule_and_static_evaluation_is_isolated():
    class Schedule:
        step = 0

        def beta(self):
            return 0.8 if self.step < 2 else 0.2

        def advance_step(self):
            self.step += 1

        def score(self, batch, advance=True):
            value = self.beta() if advance else 0.1
            if advance:
                self.advance_step()
            return {"R": np.full(len(batch), value)}

    raw = Schedule()
    scorer = PipelineScorer(raw, cache="run")
    assert scorer(["CO", "OC"])["n_unique_in_batch"] == 1
    assert scorer.static()(["CO"])["score"].tolist() == [0.1]
    assert scorer(["CO"])["score"].tolist() == [0.8] and scorer.n_scored == 1
    assert scorer(["CO"])["score"].tolist() == [0.2] and scorer.n_scored == 2
    assert raw.step == scorer.n_calls == 3
    assert scorer.beta_history == [0.8, 0.8, 0.2]


def test_calibration_uses_the_same_uncertainty_penalty_as_evaluation():
    from tnk1.rl.scorer import Scorer
    rl = dict(beta_final=1.5, gamma=0.5)
    x = np.arange(100, dtype=float)
    raw = dict(mu=x, sigma_epi=np.ones(100), mu_sel=x, sigma_sel=np.full(100, 4.),
               scorable=x < 90)
    stub = SimpleNamespace(cfg={"rl": rl}, score=lambda smis, advance: raw)
    centres = Scorer.calibrate(stub, ["C"] * 100, target_frac=0.3)
    assert centres["pot_c"] == pytest.approx(np.percentile(x[:90] - 1.5, 70))
    assert centres["sel_c"] == pytest.approx(np.percentile(x[:90] - 2., 70))
    assert centres["n"] == 90


def test_conditional_kl_and_token_reduction():
    p = torch.tensor([0.8, 0.2])
    q = torch.tensor([0.5, 0.5])
    assert _token_kl(p.log(), p.log()).item() == pytest.approx(0)
    assert _token_kl(p.log(), q.log()).item() == pytest.approx(0.8*np.log(1.6) + 0.2*np.log(0.4))
    mask = torch.tensor([[1., 1.], [1., 0.]])
    values = torch.tensor([[1., 1.], [4., 99.]])
    for algo, expected in {"ppo": 2, "grpo": 2.5, "drgrpo": 1.5, "rloo": 3}.items():
        assert _reduce_tokens(values, mask, algo, 2).item() == pytest.approx(expected)


@pytest.mark.parametrize("algo", ALGOS)
def test_each_trainer_preserves_prior_and_scores_once_per_step(algo):
    vocab, prior = policy()
    original = [p.detach().clone() for p in prior.parameters()]
    calls = []

    def score(batch):
        calls.append(len(batch))
        return {"score": np.full(len(batch), 0.5), "scaffold": [None] * len(batch)}

    cfg = DAPConfig(steps=2, batch_size=4, max_len=6, replay_size=3, temperature=0.8)
    cfg.am_randomise = False
    cfg.pg_epochs = 2
    history, _ = get_trainer(algo)(prior, copy.deepcopy(prior), vocab, score, cfg, "cpu")
    assert len(history) == len(calls) == 2
    assert all(np.isfinite(h["loss"]) for h in history)
    assert all(torch.equal(before, after) for before, after in zip(original, prior.parameters()))


def test_final_agent_must_pass_an_independent_diversity_check():
    vocab, _ = policy()
    agent = SimpleNamespace(sample_with=lambda v, k, *_: (encode_batch(v, ["CO"] * k), None))
    scorer = lambda smis: dict(score=np.ones(len(smis)), valid=np.ones(len(smis), bool),
                               scaffold=["x"] * len(smis))
    final = prior_baseline(agent, vocab, scorer, n=17, batch=3, guard_batch=8)
    ok = {"degenerate": False}
    assert "Final evaluation" in rejection_reason([{"score_max": 1}], ok, final, False)
    final["degeneracy"] = ok
    assert "No positive" in rejection_reason([{"score_max": 0}], ok, final, False)
    assert rejection_reason([{"score_max": 1}], ok, final, False) is None


def test_prior_qc_binds_vocabulary_weights_and_sampling_settings(tmp_path):
    prior, vocab = tmp_path / "prior.pt", tmp_path / "vocab.txt"
    prior.write_bytes(b"weights")
    vocab.write_bytes(b"vocabulary")
    qc = dict(passed=True, validity=0.81, max_len=128, temperature=1.0,
              prior_sha256=sha256_file(prior), vocab_sha256=sha256_file(vocab))
    (tmp_path / "prior_qc.json").write_text(json.dumps(qc))
    assert artifacts.verify_prior(prior, vocab, 0.8, max_len=128) == qc
    with pytest.raises(ValueError, match="sampling settings"):
        artifacts.verify_prior(prior, vocab, 0.8, temperature=0.5)
    with pytest.raises(ValueError, match="validity gate"):
        artifacts.verify_prior(prior, vocab, 0.85)
    vocab.write_bytes(b"reordered")
    with pytest.raises(ValueError, match="does not match"):
        artifacts.verify_prior(prior, vocab, 0.8)


def test_cycle_checks_complete_run_and_critic(tmp_path):
    agent, vocab = tmp_path / "agent.pt", tmp_path / "vocab.txt"
    agent.write_bytes(b"agent")
    vocab.write_bytes(b"vocab")
    ctx = SimpleNamespace(proc=tmp_path, version="v3", sha="locked",
                          cfg={"critic": {"backend": "selected"}})
    for name in ("admet_bundles.pt", "splits_v3.json", "selected_bundle.pkl"):
        (tmp_path / name).write_bytes(b"initial")
    guard = {"degenerate": False}
    meta = dict(status="complete", scorer="pipeline", aborted=False, degeneracy=guard,
                completed_steps=2, dap_config=dict(steps=2, temperature=1., max_len=128),
                checkpoint=agent.name, algo="dap", agent_evaluation=dict(degeneracy=guard, score_max=0.8),
                agent_sha256=sha256_file(agent), vocab_sha256=sha256_file(vocab),
                scoring_identity=artifacts.scoring_identity(ctx), calibration=dict(pot_c=1., sel_c=2.))
    path = tmp_path / "meta.json"
    for status in ("training", "rejected"):
        path.write_text(json.dumps(dict(meta, status=status)))
        with pytest.raises(ValueError, match="completed"):
            artifacts.checked_agent(agent, vocab, ctx)
    path.write_text(json.dumps(meta))
    assert artifacts.checked_agent(agent, vocab, ctx) == meta
    (tmp_path / "selected_bundle.pkl").write_bytes(b"replacement")
    with pytest.raises(ValueError, match="critic"):
        artifacts.checked_agent(agent, vocab, ctx)


def test_sweep_uses_fixed_evaluation_and_matching_cycle(tmp_path):
    from scripts.compare_sweeps import rl_table
    run = tmp_path / "ppo" / "rl_ppo"
    run.mkdir(parents=True)
    (run / "history.csv").write_text("step,score_mean,score_max\n1,0.9,1\n")
    meta = dict(status="complete", algo="ppo", agent_sha256="abc", prior_baseline=0.2,
                agent_evaluation={"score_mean": 0.3})
    (run / "meta.json").write_text(json.dumps(meta))
    for n, digest in enumerate(["abc", "different"]):
        folder = run.parent / f"cycle_{n:02d}"
        folder.mkdir()
        (folder / "funnel.json").write_text(json.dumps(
            dict(agent=str(run / "agent.pt"), agent_sha256=digest, final=7 + n)))
    row = rl_table(tmp_path).iloc[0]
    assert row.reward_vs_prior == pytest.approx(1.5) and row.cycle_candidates == 7
    (run / "meta.json").write_text(json.dumps(dict(meta, status="rejected")))
    rejected = rl_table(tmp_path).iloc[0]
    assert rejected.reward_vs_prior is None and "cycle_candidates" not in rejected
    (run / "meta.json").write_text(json.dumps(dict(meta, status="training")))
    assert "score_mean_last" not in rl_table(tmp_path).columns


def test_cycle_requests_the_selected_algorithm_and_metadata():
    from scripts.run_pipeline import build_plan
    plan = {s.name: s for s in build_plan("v3", "cpu", 3, True, rl_algo="rloo",
                                          critic_backend="selected")}
    assert "{proc}/rl_min/prior_qc.json" in plan["rl"].needs
    assert "{proc}/kinome_long_{ver}.parquet.sha256" in plan["rl"].needs
    for name in ("agent.pt", "meta.json"):
        path = "{runs}/rl_rloo/" + name
        assert path in plan["rl"].makes and path in plan["cycle"].needs
    assert "{proc}/selected_bundle.pkl" in plan["cycle"].needs
