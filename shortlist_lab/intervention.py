"""Paired, small-budget DAP intervention on a fixed production reward."""

from collections import Counter
import os, sys, json, copy
import numpy as np
from prepare import ROOT, OUT, P


class CapacityReward:
    """Exact marginal capped eligible count for previously unseen eligible identities."""

    def __init__(self, score, weight, threshold=0.2, cap=2):
        self.score = score
        self.weight = weight
        self.threshold = threshold
        self.cap = cap
        self.seen = set()
        self.counts = Counter()

    def __call__(self, batch):
        r = self.score(batch)
        value = np.array(r["score"], dtype=float)
        bonus = np.zeros(len(batch))
        for i, (key, sc, valid) in enumerate(
            zip(r["identity"], r["scaffold"], r["valid"], strict=True)
        ):
            if not valid or not key or value[i] < self.threshold or key in self.seen:
                continue
            self.seen.add(key)
            group = sc or key
            if self.counts[group] < self.cap:
                self.counts[group] += 1
                bonus[i] = 1
        return {**r, "score": (1 - self.weight) * value + self.weight * bonus}


def main():
    os.chdir(ROOT)
    base = ROOT / "runs/full_updated"
    sys.path[:0] = [str(ROOT), str(base)]
    import local_features as lf
    import torch, pandas as pd
    from rdkit import RDLogger
    from rl_min.run_rl import build_pipeline_scorer
    from rl_min.dap import train_dap, DAPConfig
    from rl_min.model import SmilesRNN
    from rl_min.vocab import Vocabulary
    from rl_min.artifacts import verify_configured_prior

    RDLogger.DisableLog("rdApp.*")
    torch.set_num_threads(3)
    print(torch.cuda.get_device_name(0), flush=True)
    wrapper, raw, ctx, _ = build_pipeline_scorer(
        str(base / "retry_lr1e5/config.yaml"), "v3", "cuda"
    )
    verify_configured_prior(ctx.cfg)
    prior_dir = ctx.proc / "rl_min"
    prior = SmilesRNN.load(prior_dir / "prior.pt", "cuda").eval()
    vocab = Vocabulary.load(prior_dir / "vocab.txt")
    meta = json.loads((ctx.runs / "rl_min/meta.json").read_text())
    centers = meta["calibration"]
    raw.cfg["rl"].update({k: centers[k] for k in ("pot_c", "sel_c")})
    score = wrapper.static()
    folder = OUT / "rl"
    folder.mkdir(exist_ok=True)
    lf.enable()
    try:
        for seed in P["seeds"]:
            for arm, weight in [("prior", 0.0), ("standard", 0.0), ("capacity", 0.25)]:
                label = f"{seed}_{arm}"
                result = folder / (label + ".json")
                if result.exists():
                    continue
                torch.manual_seed(seed)
                np.random.seed(seed)
                agent = copy.deepcopy(prior)
                cfg = DAPConfig(
                    steps=32,
                    batch_size=64,
                    lr=1.0e-5,
                    sigma=120,
                    df_min_score=0.55,
                    replay_size=0,
                    replay_batch=0,
                    seed=seed,
                )
                reward = CapacityReward(score, weight)
                if arm != "prior":
                    hist, _ = train_dap(prior, agent, vocab, reward, cfg, "cuda")
                    assert (
                        len(hist) == cfg.steps
                        and np.isfinite([x["loss"] for x in hist]).all()
                    )
                    pd.DataFrame(hist).to_csv(folder / (label + ".csv"), index=False)
                    torch.save(agent.state_dict(), folder / (label + ".pt"))
                agent.eval()
                torch.manual_seed(39000 + seed)
                with torch.no_grad():
                    seqs, _ = agent.sample_with(vocab, 512, 128, "cuda", 1.0)
                    sample = vocab.decode_generated(seqs)
                monitor = CapacityReward(score, 0)
                r = monitor(sample)
                assert raw.step == 0
                data = dict(
                    seed=seed,
                    arm=arm,
                    draws=len(sample),
                    updates=0 if arm == "prior" else cfg.steps,
                    distinct=len(set(r["identity"]) - {""}),
                    eligible=len(monitor.seen),
                    capacity=sum(monitor.counts.values()),
                    mean_reward=float(np.mean(r["score"])),
                    training_capacity=sum(reward.counts.values()),
                    critic=str(raw.critic_id),
                )
                pd.DataFrame(
                    {k: r[k] for k in ["identity", "scaffold", "valid", "score"]}
                ).to_parquet(folder / (label + ".parquet"))
                tmp = result.with_suffix(".tmp")
                tmp.write_text(json.dumps(data))
                tmp.replace(result)
                print(data, flush=True)
    finally:
        lf.pool.shutdown()


if __name__ == "__main__":
    main()
