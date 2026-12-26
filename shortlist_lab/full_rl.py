"""Full paired DAP queue. Fixed deployed reward, no replay in either arm."""

import os, sys, json, time, copy, hashlib, random, traceback
from pathlib import Path
from collections import Counter
from prepare import ROOT, OUT, P
from intervention import CapacityReward
import numpy as np

folder = OUT / "rl_full"
steps = 1000
batch = 128
draws = 2048
pairs = [(s, a) for s in P["seeds"] for a in ("standard", "capacity")]


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf8")
    os.replace(tmp, path)


def status(state, **kw):
    record = dict(
        state=state,
        pid=os.getpid(),
        local_time=time.strftime("%Y-%m-%d %H:%M:%S"),
        **kw,
    )
    write(folder / "progress.json", record)
    print(json.dumps(record), flush=True)


def fingerprint(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run():
    os.chdir(ROOT)
    base = ROOT / "runs/full_updated"
    sys.path[:0] = [str(ROOT), str(base)]
    import local_features as lf
    import torch, pandas as pd
    from rdkit import RDLogger
    from rl_min.run_rl import build_pipeline_scorer
    from rl_min.dap import prepare_policy, ScaffoldFilter, score_rollout, DAPConfig
    from rl_min.model import SmilesRNN
    from rl_min.vocab import Vocabulary
    from rl_min.artifacts import verify_configured_prior

    RDLogger.DisableLog("rdApp.*")
    torch.set_num_threads(3)
    config = base / "retry_lr1e5/config.yaml"
    wrapper, raw, ctx, _ = build_pipeline_scorer(str(config), "v3", "cuda")
    verify_configured_prior(ctx.cfg)
    src = ctx.proc / "rl_min"
    prior = SmilesRNN.load(src / "prior.pt", "cuda").eval()
    vocab = Vocabulary.load(src / "vocab.txt")
    centers = json.loads((ctx.runs / "rl_min/meta.json").read_text())["calibration"]
    raw.cfg["rl"].update({k: centers[k] for k in ("pot_c", "sel_c")})
    score = wrapper.static()
    metadata = dict(
        steps=steps,
        batch=batch,
        draws=draws,
        seeds=P["seeds"],
        device=torch.cuda.get_device_name(0),
        centers=centers,
        critic=str(raw.critic_id),
        threshold=0.2,
        cap=2,
        bonus=0.25,
        replay=False,
        hashes={
            p.name: fingerprint(p)
            for p in [
                src / "prior.pt",
                src / "vocab.txt",
                ctx.proc / "selected_bundle.pkl",
                ctx.proc / "admet_bundles.pt",
                config,
                ROOT / "shortlist_lab/intervention.py",
                Path(__file__).resolve(),
                ROOT / "rl_min/dap.py",
            ]
        },
    )
    mp = folder / "manifest.json"
    if mp.exists() and json.loads(mp.read_text()) != metadata:
        raise ValueError("Inputs changed since checkpoint")
    write(mp, metadata)
    lf.enable()
    results = []
    try:
        for seed, arm in pairs:
            name = f"{seed}_{arm}"
            finished = folder / (name + ".json")
            if finished.exists():
                result = json.loads(finished.read_text())
                assert (
                    result["updates"] == steps
                    and result["draws"] == draws
                    and result["arm"] == arm
                    and result["seed"] == seed
                )
                results.append(result)
                continue
            cfg = DAPConfig(
                steps=steps,
                batch_size=batch,
                lr=1.0e-5,
                sigma=120,
                df_min_score=0.55,
                replay_size=0,
                replay_batch=0,
                seed=seed,
            )
            np.random.seed(seed)
            random.seed(seed)
            agent = copy.deepcopy(prior)
            prepare_policy(prior, agent, vocab, cfg, "cuda")
            for module in agent.modules():
                if isinstance(module, torch.nn.RNNBase):
                    module.flatten_parameters()
            filt = ScaffoldFilter(cfg.df_bucket, cfg.df_min_score)
            reward = CapacityReward(score, 0.25 if arm == "capacity" else 0.0)
            opt = torch.optim.Adam(agent.parameters(), lr=cfg.lr)
            checkpoint = folder / (name + ".pt")
            history = []
            if checkpoint.exists():
                saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
                assert saved["name"] == name
                agent.load_state_dict(saved["model"])
                opt.load_state_dict(saved["optimizer"])
                torch.set_rng_state(saved["cpu"])
                torch.cuda.set_rng_state(saved["gpu"])
                reward.seen = set(saved["seen"])
                reward.counts = Counter(saved["counts"])
                filt.counts.update(saved["filter"])
                history = saved["history"]
                del saved
            start = time.monotonic()
            first = len(history)

            def progress(step):
                elapsed = time.monotonic() - start
                done = len(results) * steps + step
                status(
                    "training",
                    arm=arm,
                    seed=seed,
                    step=step,
                    completed_updates=done,
                    total_updates=len(pairs) * steps,
                    seconds_per_update=elapsed / max(1, step - first),
                    completed_arms=len(results),
                )

            progress(first)
            for step in range(first + 1, steps + 1):
                seqs, _ = agent.sample_with(
                    vocab, batch, cfg.max_len, "cuda", cfg.temperature
                )
                _, r, valid, sc, keys = score_rollout(seqs, vocab, reward, filt)
                agent.train()
                nll = agent.nll(seqs, cfg.temperature)
                with torch.no_grad():
                    base_nll = prior.nll(seqs, cfg.temperature)
                loss = (
                    (
                        nll
                        - base_nll
                        + cfg.sigma
                        * torch.as_tensor(r, dtype=torch.float32, device="cuda")
                    )
                    ** 2
                ).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    agent.parameters(), cfg.grad_clip, error_if_nonfinite=True
                )
                opt.step()
                history.append(
                    dict(
                        step=step,
                        loss=float(loss.item()),
                        validity=float(valid.mean()),
                        uniqueness=len(set(keys) - {""}) / batch,
                        scaffolds=len(set(sc) - {None, ""}),
                        reward=float(r.mean()),
                        capacity=int(sum(reward.counts.values())),
                    )
                )
                if step % 25 == 0:
                    tmp = checkpoint.with_suffix(".partial")
                    torch.save(
                        dict(
                            name=name,
                            model=agent.state_dict(),
                            optimizer=opt.state_dict(),
                            cpu=torch.get_rng_state(),
                            gpu=torch.cuda.get_rng_state(),
                            seen=list(reward.seen),
                            counts=dict(reward.counts),
                            filter=dict(filt.counts),
                            history=history,
                        ),
                        tmp,
                    )
                    os.replace(tmp, checkpoint)
                    pd.DataFrame(history).to_csv(folder / (name + ".csv"), index=False)
                if step % 10 == 0 or step == 1:
                    progress(step)
            assert raw.step == 0 and len(history) == steps
            agent.eval()
            torch.manual_seed(39000 + seed)
            monitor = CapacityReward(score, 0)
            frames = []
            with torch.no_grad():
                for _ in range(draws // 512):
                    seq, _ = agent.sample_with(vocab, 512, 128, "cuda", 1.0)
                    sample = monitor(vocab.decode_generated(seq))
                    frames.append(
                        pd.DataFrame(
                            {
                                k: sample[k]
                                for k in ["identity", "scaffold", "valid", "score"]
                            }
                        )
                    )
            df = pd.concat(frames, ignore_index=True)
            assert len(df) == draws and raw.step == 0
            df.to_parquet(folder / (name + ".parquet"))
            tail = pd.DataFrame(history).tail(50)
            result = dict(
                seed=seed,
                arm=arm,
                updates=len(history),
                draws=len(df),
                eligible=len(monitor.seen),
                capacity=sum(monitor.counts.values()),
                mean_reward=float(df.score.mean()),
                distinct=len(set(df.identity) - {""}),
                tail_unique=float(tail.uniqueness.mean()),
                tail_scaffold_fraction=float(tail.scaffolds.mean() / batch),
                training_capacity=int(history[-1]["capacity"]),
            )
            result["diversity_pass"] = (
                result["tail_unique"] >= 0.5
                and result["tail_scaffold_fraction"] >= 0.25
            )
            write(finished, result)
            results.append(result)
            pd.DataFrame(results).to_csv(folder / "results.csv", index=False)
        summary = pd.DataFrame(results)
        assert len(summary) == len(pairs)
        summary.to_csv(folder / "results.csv", index=False)
        paired = summary.pivot(index="seed", columns="arm", values="capacity")
        paired["delta"] = paired.capacity - paired.standard
        paired.to_csv(folder / "paired.csv")
        status(
            "complete",
            completed_arms=len(pairs),
            completed_updates=steps * len(pairs),
            total_updates=steps * len(pairs),
        )
    finally:
        lf.pool.shutdown()


if __name__ == "__main__":
    import msvcrt

    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "queue.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        status("loading")
        try:
            run()
        except Exception as e:
            status("failed", error=str(e))
            traceback.print_exc()
            raise
