"""DAP (Difference between Augmented and Posterior) policy gradient -- REINVENT's RL loss.

    augmented_logP = prior_logP + sigma * score
    loss           = mean( (augmented_logP - agent_logP)^2 )

Reading the objective: the prior pins the agent to chemistry it already believes is
syntactically and structurally plausible, and `sigma * score` displaces that target toward
high-reward molecules. The squared term regresses the agent onto the displaced target. The
prior therefore acts as an implicit KL anchor -- which is why `sigma` is the real
exploration knob, and why a reward that only ever reaches 0.4 makes a nominal sigma=120
behave like ~48.

`sigma` and `score` multiply, so the reward's ATTAINABLE RANGE is part of the
hyperparameter. Calibrate the reward to span [0,1] (see tnk1.rl.reward.calibrate_centre)
before tuning sigma, or the two are confounded and no sigma sweep will be interpretable.
"""
from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import torch

from .model import SmilesRNN, encode_batch
from .vocab import Vocabulary


@dataclass
class DAPConfig:
    steps: int = 300
    batch_size: int = 64
    sigma: float = 120.0
    lr: float = 1e-4
    max_len: int = 128
    temperature: float = 1.0
    grad_clip: float = 5.0
    # diversity filter: once `bucket` molecules scoring >= `min_score` share a Murcko
    # scaffold, further members of that scaffold score 0. Without it the agent reliably
    # collapses onto one scaffold -- the single most common failure mode of this loss.
    df_bucket: int = 25
    df_min_score: float = 0.4
    # experience replay: re-show the best molecules found so far. Rewards here are sparse
    # (most samples score near 0), so without replay the gradient is dominated by failures.
    replay_size: int = 100
    replay_batch: int = 16
    seed: int = 42


    def __post_init__(self):
        for key in ("steps", "batch_size", "max_len", "df_bucket", "lr", "temperature", "grad_clip", "sigma"):
            value = getattr(self, key)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{key} must be finite and positive")
        if self.max_len < 2:
            raise ValueError("max_len must allow at least one token and EOS")
        if min(self.replay_batch, self.replay_size) < 0 or not 0 <= self.df_min_score <= 1:
            raise ValueError("Invalid replay size or diversity threshold")


def prepare_policy(prior, agent, vocab, cfg, device):
    if prior is agent:
        raise ValueError("The agent must be separate from the frozen prior")
    torch.manual_seed(cfg.seed)
    prior.check_vocab(vocab)
    agent.check_vocab(vocab)
    prior.to(device).eval().requires_grad_(False)
    agent.to(device).train().requires_grad_(True)
    # cuDNN RNN backward needs training mode. Disable dropout so the policy
    # being differentiated is the same one that sampled the actions.
    agent.rnn.dropout = 0.0


@dataclass
class ReplayMemory:
    size: int = 100
    smiles: list = field(default_factory=list)
    scores: list = field(default_factory=list)
    identities: list = field(default_factory=list)

    def add(self, smis, scores, identities=None):
        # Preserve an encodable sampled string but allocate one slot per molecule.
        keys = smis if identities is None else identities
        if len(smis) != len(scores) or len(keys) != len(smis):
            raise ValueError("Replay inputs have different lengths")
        entries = dict(zip(self.identities, zip(self.smiles, self.scores)))
        for s, r, key in zip(smis, scores, keys):
            if not np.isfinite(r):
                raise ValueError("Nonfinite replay score")
            if s and key and r > 0:
                entries[key] = (s, float(r))
        ordered = sorted(entries, key=lambda k: entries[k][1], reverse=True)[:self.size]
        self.identities = ordered
        self.smiles = [entries[k][0] for k in ordered]
        self.scores = [entries[k][1] for k in ordered]

    def sample(self, n, rng):
        if not self.smiles:
            return [], np.array([])
        n = min(n, len(self.smiles))
        idx = rng.choice(len(self.smiles), size=n, replace=False)
        return [self.smiles[i] for i in idx], np.array([self.scores[i] for i in idx])


class ScaffoldFilter:
    def __init__(self, bucket=25, min_score=0.4):
        self.bucket, self.min_score, self.counts = bucket, min_score, defaultdict(int)

    def full(self, scaffold):
        return scaffold is not None and self.counts.get(scaffold, 0) >= self.bucket

    def __call__(self, scaffolds, scores):
        out = np.asarray(scores, dtype=float).copy()
        for i, (sc, r) in enumerate(zip(scaffolds, scores)):
            if sc is None:
                continue
            if self.full(sc):
                out[i] = 0.0
            elif r >= self.min_score:
                self.counts[sc] += 1
        return out


def score_rollout(seqs, vocab, scorer, dfilter, replay=None, *, purge=True):
    """Score sampled and replayed actions together under one reward schedule step."""
    smis = vocab.decode_generated(seqs)
    n = len(smis)
    old = list(replay.smiles) if replay is not None else []
    batch = smis + old
    res = scorer(batch)
    values = np.asarray(res["score"], dtype=float)
    valid = np.asarray(res.get("valid", [bool(s) for s in batch]), dtype=bool)
    scaffolds = list(res.get("scaffold", [None] * len(batch)))
    identities = list(res.get("identity", batch))
    if (values.shape != (len(batch),) or valid.shape != values.shape
            or len(scaffolds) != len(batch) or len(identities) != len(batch)):
        raise ValueError("Scorer must return one aligned row per sample")
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("Expected finite rewards in [0, 1]")
    valid = valid & np.array([bool(s) for s in batch], dtype=bool)
    values = np.where(valid, values, 0.0)
    keys = [key if ok else "" for key, ok in zip(identities, valid)]
    scaffolds = [sc if ok else None for sc, ok in zip(scaffolds, valid)]
    score = dfilter(scaffolds[:n], values[:n])
    if old:
        refreshed = values[n:]
        if purge:
            for i, sc in enumerate(scaffolds[n:]):
                if dfilter.full(sc):
                    refreshed[i] = 0.0
        replay.smiles, replay.scores, replay.identities = [], [], []
        replay.add(old, refreshed, keys[n:])
    return smis, score, valid[:n], scaffolds[:n], keys[:n]


def batch_with_replay(seqs, score, replay, vocab, count, rng):
    """Pad generated trajectories and replay examples to one width."""
    smiles, rewards = replay.sample(count, rng)
    if not smiles:
        return seqs, score
    previous = encode_batch(vocab, smiles, seqs.device)
    width = max(seqs.size(1), previous.size(1))

    def pad(t):
        return torch.nn.functional.pad(t, (0, width - t.size(1)), value=vocab.pad)

    return torch.cat([pad(seqs), pad(previous)], 0), np.concatenate([score, rewards])


def train_dap(prior: SmilesRNN, agent: SmilesRNN, vocab: Vocabulary, scorer,
              cfg: DAPConfig, device="cpu", log_every=1, logger=None):
    """`scorer(smiles_list) -> dict` with keys 'score' (array) and optionally
    'valid', 'scaffold', plus any extra per-component arrays to log.

    Returns a list of per-step metric dicts."""
    rng = np.random.RandomState(cfg.seed)
    prepare_policy(prior, agent, vocab, cfg, device)

    opt = torch.optim.Adam(agent.parameters(), lr=cfg.lr)
    dfilter = ScaffoldFilter(cfg.df_bucket, cfg.df_min_score)
    replay = ReplayMemory(cfg.replay_size)
    history, seen = [], set()
    t0 = time.time()

    for step in range(1, cfg.steps + 1):
        seqs, _ = agent.sample_with(vocab, cfg.batch_size, cfg.max_len, device, cfg.temperature)
        smis, score, valid, scaffolds, keys = score_rollout(
            seqs, vocab, scorer, dfilter, replay)

        batch_seqs, batch_score = batch_with_replay(seqs, score, replay, vocab, cfg.replay_batch, rng)
        agent.train()
        agent_nll = agent.nll(batch_seqs, cfg.temperature)
        with torch.no_grad():
            prior_nll = prior.nll(batch_seqs, cfg.temperature)
        s = torch.as_tensor(batch_score, dtype=torch.float32, device=device)

        augmented = -prior_nll + cfg.sigma * s        # prior_logP + sigma * score
        loss = ((augmented - (-agent_nll)) ** 2).mean()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.parameters(), cfg.grad_clip, error_if_nonfinite=True)
        opt.step()

        replay.add(smis, score, keys)
        unique = {key for key in keys if key}
        fresh = unique - seen
        seen |= fresh

        m = {
            "step": step,
            "loss": float(loss.item()),
            "score_mean": float(score.mean()),
            "score_max": float(score.max()) if score.size else 0.0,
            "validity": float(valid.mean()),
            "uniqueness": len(unique) / len(smis),
            "novel_frac": len(fresh) / max(len(smis), 1),
            "n_scaffolds": len({s_ for s_ in scaffolds if s_}),
            "prior_nll": float(prior_nll.mean().item()),
            "agent_nll": float(agent_nll.mean().item()),
            "replay_best": float(max(replay.scores)) if replay.scores else 0.0,
            "elapsed_s": time.time() - t0,
        }
        history.append(m)
        if logger and step % log_every == 0:
            logger(m)
    return history, replay
