"""Fit active-only SMILES language models per split. Library-restricted sampling only."""

import json, hashlib
import numpy as np, pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from prepare import OUT, P, DATA, split
from benchmark import greedy
from exact import ranks


class Language(nn.Module):
    def __init__(self, arch):
        super().__init__()
        self.input = nn.Embedding(131, 48, padding_idx=0)
        self.pos = nn.Embedding(512, 48)
        self.recurrent = arch == "gru"
        if self.recurrent:
            self.body = nn.GRU(48, 48, batch_first=True)
        else:
            self.body = nn.TransformerEncoderLayer(
                48, 4, 96, dropout=0.0, batch_first=True
            )
        self.head = nn.Linear(48, 131)

    def forward(self, tokens):
        x = self.input(tokens)
        if self.recurrent:
            x = self.body(x)[0]
        else:
            n = x.size(1)
            x = x + self.pos(torch.arange(n, device=x.device))
            future = torch.ones((n, n), device=x.device, dtype=torch.bool).triu(1)
            x = self.body(x, src_mask=future, is_causal=True)
        return self.head(x)


def encode(strings):
    # Fixed alphabet independent of held-out compounds. EOS=2 BOS=1.
    a = np.zeros((len(strings), max(map(len, strings)) + 2), dtype=np.int64)
    for i, s in enumerate(strings):
        a[i, : len(s) + 2] = [1] + [3 + ch for ch in s.encode("ascii")] + [2]
    return a


def fit(train, test, seed, arch, device):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Language(arch).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    a = encode(train)
    if a.shape[1] > 512:
        raise ValueError("position limit")
    for _ in range(48):
        x = a[rng.integers(len(a), size=32)]
        x = torch.as_tensor(x[:, : np.count_nonzero(x, axis=1).max()], device=device)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(net(x[:, :-1]).transpose(1, 2), x[:, 1:], ignore_index=0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    net.eval()
    with torch.no_grad():
        x = torch.as_tensor(encode(test), device=device)
        # Keep the ordinary attention path for validation with an explicit causal mask.
        logits = net(x[:, :-1])
        nll = F.cross_entropy(
            logits.transpose(1, 2), x[:, 1:], ignore_index=0, reduction="none"
        )
        return (-nll.sum(1) / (x[:, 1:] != 0).sum(1)).cpu().numpy()


def main():
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(device, flush=True)
    # Avoid the inference-only transformer fast path and enforce explicit causal masking.
    torch.backends.mha.set_fastpath_enabled(False)
    manifest = json.loads((OUT / "manifest.json").read_text())
    folder = OUT / "language"
    folder.mkdir(exist_ok=True)
    raw = pd.read_parquet(
        DATA,
        columns=[
            "standard_type",
            "censored",
            "pact",
            "scaffold",
            "uniprot_id",
            "inchikey_block1",
            "smiles",
        ],
    )
    d = raw[
        (raw.standard_type == "IC50")
        & (raw.censored == 0)
        & raw.uniprot_id.isin(manifest["targets"])
    ].dropna()
    d = (
        d[d.scaffold.str.len() > 0]
        .groupby(["uniprot_id", "inchikey_block1"], as_index=False)
        .agg(
            scaffold=("scaffold", "first"),
            pact=("pact", "median"),
            smiles=("smiles", "first"),
            variants=("scaffold", "nunique"),
        )
    )
    d = d[d.variants == 1]
    results = []
    for uid in manifest["targets"]:
        data = d[d.uniprot_id == uid].reset_index(drop=True)
        folds = pd.read_parquet(OUT / "folds" / (uid + ".parquet"))
        dest = folder / (uid + ".csv")
        if not dest.exists():
            rows = []
            for seed, test in folds.groupby("seed"):
                tr, te = split(data, seed)
                assert (
                    hashlib.sha256(
                        "|".join(data.inchikey_block1.iloc[tr]).encode()
                    ).hexdigest()
                    == test.train_hash.iloc[0]
                )
                assert (
                    test.inchikey_block1.tolist()
                    == data.inchikey_block1.iloc[te].tolist()
                )
                train = data.iloc[tr]
                active = train[train.pact >= P["threshold"]].smiles.tolist()
                noise = np.random.default_rng(seed + 157).gumbel(size=len(test))
                for arch in ("uniform", "gru", "transformer"):
                    quality = (
                        np.zeros(len(test))
                        if arch == "uniform"
                        else fit(active, test.smiles.tolist(), int(seed), arch, device)
                    )
                    assert np.isfinite(quality).all()
                    # Shared Gumbels implement without-replacement sampling at temperature .20.
                    sel = np.argsort(-(quality / 0.20 + noise))[:60]
                    pool = test.iloc[sel].sort_values(
                        "rf", ascending=False, kind="stable"
                    )
                    for threshold in (7, 8, 9):
                        e = pool.pact.to_numpy() >= threshold
                        g = pool.scaffold.tolist()
                        r = ranks(g, np.arange(60) < 20, e, 20, 2)
                        idx = greedy(g, 20, 2)
                        rows.append(
                            dict(
                                target=uid,
                                seed=seed,
                                arch=arch,
                                threshold=threshold,
                                distinct_scaffolds=len(set(g)),
                                active=int(e.sum()),
                                size_ok=r[0] >= 20,
                                upper=r[2],
                                impossible=r[0] < 20 or r[2] < 15,
                                hits=int(e[idx].sum()) if idx is not None else np.nan,
                            )
                        )
            tmp = dest.with_suffix(".tmp")
            pd.DataFrame(rows).to_csv(tmp, index=False)
            tmp.replace(dest)
        results.append(pd.read_csv(dest))
        print(uid, len(results), flush=True)
    out = pd.concat(results)
    out.to_csv(OUT / "language.csv", index=False)
    out.groupby(["threshold", "arch"])[
        ["distinct_scaffolds", "active", "size_ok", "upper", "impossible", "hits"]
    ].mean().to_csv(OUT / "language_summary.csv")


if __name__ == "__main__":
    main()
