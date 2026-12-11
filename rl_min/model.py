"""Autoregressive SMILES generator (the policy).

This is the piece Stage 7 never had. The shipped pipeline samples a fixed pool of 12,000
molecules once, scores them, and keeps the best -- no parameter of any generator is ever
updated, so the "RL" stage performs selection, not learning. Here the generator's weights
are what the reward acts on, so the model moves toward regions of chemical space it was
never shown, rather than re-ranking a list it was handed.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .vocab import Vocabulary, pad_batch


class SmilesRNN(nn.Module):
    def __init__(self, vocab_size: int, emb: int = 128, hidden: int = 512, layers: int = 3,
                 dropout: float = 0.2, pad_id: int = 0):
        super().__init__()
        self.vocab_size, self.pad_id = vocab_size, pad_id
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=pad_id)
        self.rnn = nn.LSTM(emb, hidden, layers, batch_first=True,
                           dropout=dropout if layers > 1 else 0.0)
        self.out = nn.Linear(hidden, vocab_size)
        self.cfg = dict(vocab_size=vocab_size, emb=emb, hidden=hidden, layers=layers,
                        dropout=dropout, pad_id=pad_id)

    def forward(self, x, state=None):
        h, state = self.rnn(self.emb(x), state)
        return self.out(h), state

    # ------------------------------------------------------------------ likelihood
    @staticmethod
    def _log_probs(logits, temperature):
        # The first two vocabulary entries are padding and the start symbol.
        # Neither is an action. Use the same distribution for sampling and updates.
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        scaled = logits / temperature
        scaled[..., :2] = -torch.inf
        return F.log_softmax(scaled, dim=-1)

    def nll(self, seqs: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
        """Whole-sequence negative log likelihood, including the EOS action."""
        return -self.token_logp(seqs, temperature)[0].sum(1)

    def token_logp(self, seqs: torch.Tensor, temperature: float = 1.0):
        chosen, mask, _ = self.token_distribution(seqs, temperature)
        return chosen, mask

    def token_distribution(self, seqs: torch.Tensor, temperature: float = 1.0):
        """Return chosen log probabilities, mask and distribution over legal actions."""
        tgt = seqs[:, 1:]
        logits, _ = self(seqs[:, :-1])
        lp = self._log_probs(logits, temperature)
        tok_lp = lp.gather(2, tgt.unsqueeze(2)).squeeze(2)
        mask = tgt.ne(self.pad_id)
        # Mask by selection. Multiplying log(0) at padding by zero produces NaN.
        return tok_lp.masked_fill(~mask, 0.0), mask.float(), lp[..., 2:]

    def check_vocab(self, vocab):
        if (self.vocab_size != len(vocab) or self.pad_id != vocab.pad
                or (vocab.pad, vocab.bos, vocab.eos) != (0, 1, 2)):
            raise ValueError("Checkpoint and vocabulary disagree")
        if getattr(self, "_tokens", None) is not None and self._tokens != vocab.itos:
            raise ValueError("Vocabulary token order differs from the checkpoint")

    # ------------------------------------------------------------------ sampling
    @torch.no_grad()
    def sample_with(self, vocab: Vocabulary, n: int, max_len: int = 128, device="cpu",
                    temperature: float = 1.0):
        """Returns (seqs, nll). Sampling is on-policy: these are the actions the agent is
        graded on, so they must come from the agent's own current distribution."""
        self.check_vocab(vocab)
        if n < 1 or max_len < 1:
            raise ValueError("sample size and sequence length must be positive")
        was_training = self.training
        try:
            self.eval()
            return self._sample(vocab, n, max_len, device, temperature)
        finally:
            self.train(was_training)

    def _sample(self, vocab, n, max_len, device, temperature):
        x = torch.full((n, 1), vocab.bos, dtype=torch.long, device=device)
        state = None
        done = torch.zeros(n, dtype=torch.bool, device=device)
        nll = torch.zeros(n, device=device)
        seqs = [x]
        for _ in range(max_len):
            logits, state = self(x, state)
            lp = self._log_probs(logits[:, -1, :], temperature)
            nxt = torch.multinomial(lp.exp(), 1)                   # (n,1)
            step_nll = -lp.gather(1, nxt).squeeze(1)
            # A finished sequence contributes nothing further: without this mask the padding
            # after EOS would accumulate log-probability and corrupt every downstream
            # likelihood ratio.
            nll = nll + step_nll * (~done).float()
            nxt = torch.where(done.unsqueeze(1), torch.full_like(nxt, vocab.pad), nxt)
            seqs.append(nxt)
            done = done | (nxt.squeeze(1) == vocab.eos)
            x = nxt
            if bool(done.all()):
                break
        return torch.cat(seqs, dim=1), nll

    # ------------------------------------------------------------------ persistence
    def save(self, path, vocab=None) -> None:
        if vocab is not None:
            self.check_vocab(vocab)
        path = Path(path)
        temp = path.with_suffix(path.suffix + ".partial")
        torch.save({"cfg": self.cfg, "state": self.state_dict(),
                    "tokens": vocab.itos if vocab is not None else getattr(self, "_tokens", None)}, temp)
        temp.replace(path)

    @classmethod
    def load(cls, path, device="cpu") -> "SmilesRNN":
        blob = torch.load(path, map_location="cpu", weights_only=True)
        m = cls(**blob["cfg"])
        m.load_state_dict(blob["state"])
        m._tokens = blob.get("tokens")
        return m.to(device)


def encode_batch(vocab: Vocabulary, smiles: list[str], device="cpu") -> torch.Tensor:
    return pad_batch([vocab.encode(s) for s in smiles], vocab.pad).to(device)
