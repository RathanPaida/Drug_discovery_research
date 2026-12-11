"""Train an RL policy and compare it with its prior on fresh, fixed-reward samples.

Use --scorer standalone for a toy objective or --scorer pipeline for the production
critic and filters. Pipeline runs require a matching quality-checked prior. Runtime
calibration, when enabled, uses its own draw and is stored with the trained agent.
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
import torch

from .dap import DAPConfig
from .model import SmilesRNN
from .scorer import PipelineScorer, StandaloneScorer
from .vocab import Vocabulary


def prior_baseline(prior, vocab, scorer, n=2000, device="cpu", seed=42, batch=512, temperature=1.0, max_len=128, guard_batch=128):
    """Score `n` fresh prior samples. Sampling is chunked so n=10000 does not allocate a
    single (10000, max_len) tensor on a 6-8 GB card."""
    if n <= 0 or batch <= 0 or guard_batch <= 0:
        raise ValueError("Evaluation sample and batch sizes must be positive")
    torch.manual_seed(seed)
    smis: list[str] = []
    while len(smis) < n:
        k = min(batch, n - len(smis))
        seqs, _ = prior.sample_with(vocab, k, max_len, device, temperature)
        smis.extend(vocab.decode_generated(seqs))
    res = scorer(smis)
    sc = np.asarray(res["score"], float)
    valid = np.asarray(res["valid"], bool)
    if sc.shape != (n,) or valid.shape != (n,) or not np.isfinite(sc).all():
        raise ValueError("Invalid evaluation outputs")
    identities = res.get("identity", smis)
    scaffolds = res.get("scaffold", [None] * n)
    if len(identities) != n or len(scaffolds) != n or np.any((sc < 0) | (sc > 1)):
        raise ValueError("Invalid evaluation rewards or molecule identities")
    # Diversity thresholds were defined per training batch. A single count over the
    # entire evaluation would reject a healthy policy as the sample size grows.
    from .algos.common import degeneracy_report
    size = min(n, guard_batch)
    rows = []
    # Include a short final batch with weight proportional to its sample count.
    for i in range(0, n, size):
        ix = range(i, min(n, i + size))
        rows.append({
            "validity": int(valid[i:i + size].sum()),
            "uniqueness": len({identities[j] for j in ix if valid[j] and identities[j]}),
            "n_scaffolds": len({scaffolds[j] for j in ix if valid[j] and scaffolds[j]}),
        })
    matched = {key: sum(r[key] for r in rows) / n for key in rows[0]}
    matched["n_scaffolds"] *= size
    guard = degeneracy_report([matched], size)
    guard["batch_size"] = size
    guard["batches"] = len(rows)
    return {"n": len(smis), "score_mean": float(sc.mean()), "score_max": float(sc.max()),
            "score_p99": float(np.percentile(sc, 99)), "validity": float(valid.mean()),
            "uniqueness": len({s for s, ok in zip(identities, valid) if s and ok}) / n,
            "n_scaffolds": len({s for s in scaffolds if s}), "degeneracy": guard,
            "smiles": smis}


def rejection_reason(history, training_guard, evaluation, aborted):
    if aborted:
        return history[-1].get("abort_reason") or "Training stopped before all steps completed"
    if training_guard["degenerate"]:
        return "Training collapse: " + training_guard["reason"]
    guard = evaluation["degeneracy"]
    if guard["degenerate"]:
        return "Final evaluation collapse: " + guard["reason"]
    if max(h["score_max"] for h in history) <= 0:
        return "No positive rewards during training"
    if evaluation["score_max"] <= 0:
        return "No positive rewards in the final evaluation"
    return None


def build_pipeline_scorer(config, version, device, calibrate_n=None, cache="step"):
    """Load the production scorer and attach run-specific metadata."""
    from tnk1.context import Ctx
    from tnk1.rl.scorer import Scorer

    C = Ctx(config, version, device)
    proc = C.proc
    backend = C.cfg.get('critic', {}).get('backend', 'ensemble')
    required = [proc / 'admet_bundles.pt']
    required += ([proc / 'calibrator.pkl', proc / 'ad.pkl', proc / 'kinase_store.npz']
                 if backend == 'ensemble' else [proc / f'{backend}_bundle.pkl'])
    missing = [str(p) for p in required if not p.exists()]
    if backend == 'ensemble' and not any((proc / "ensemble").glob("member_*.pt")):
        missing.append(str(proc / "ensemble" / "member_*.pt"))
    if missing:
        raise FileNotFoundError(
            "pipeline scorer needs the Stage 3-5 artifacts; missing:\n  "
            + "\n  ".join(missing)
            + f"\nRun `python scripts/run_stage0_check.py --version {version} --require rl` for the full report."
        )

    scorer = Scorer.from_context(C)
    critic_id = backend
    if backend == "zoo":
        critic_id = f"zoo:{C.cfg['critic'].get('zoo_model', 'rf')}"
    elif backend == "zoo_stack":
        critic_id = "zoo_stack:" + "+".join(C.cfg["critic"].get("zoo_models", []))
    scorer.critic_id = critic_id
    scorer.critic_calibrated = scorer.cal is not None
    n_cal = calibrate_n if calibrate_n is not None else int(C.cfg["rl"].get("calibrate_n", 10000))
    return PipelineScorer(scorer, cache=cache), scorer, C, n_cal


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    # Not `required=True`: that is enforced below instead, so `--list-algos` can run
    # without inventing a prior path. The check that replaces it is strictly louder --
    # it names the command that builds the missing artifact.
    ap.add_argument("--prior", default=None)
    ap.add_argument("--vocab", default=None)
    ap.add_argument("--out", default=None, help="output folder (default depends on scorer and algorithm)")
    # default=None, then fall back to the config. With literal defaults here, rl.steps /
    # rl.batch_size / rl.sigma / rl.lr in configs/*.yaml were INERT for this entry point:
    # a smoke config asking for steps=8, batch_size=16 still ran 300 x 64 (19.4 min
    # instead of seconds), and configs/hpc.yaml's steps=1000 would have run 300. Same
    # defect class as the eight keys fixed in docs/archive/CHANGES_V3.md section 7 -- a knob that reads
    # as set and does nothing.
    ap.add_argument("--steps", type=int, default=None, help="default: rl.steps")
    ap.add_argument("--batch-size", type=int, default=None, help="default: rl.batch_size")
    ap.add_argument("--sigma", type=float, default=None, help="default: rl.sigma")
    ap.add_argument("--lr", type=float, default=None, help="default: rl.lr")
    # The policy-optimisation objective. `dap` is the incumbent and the default, so an
    # existing command line reproduces bit-for-bit; every alternative honours the same
    # trainer signature, so nothing downstream (history.csv, best_molecules.csv,
    # meta.json, the Stage-8 hand-off) changes shape.
    from .algos import ALGOS as _ALGOS, describe as _describe
    ap.add_argument("--algo", choices=_ALGOS, default=None,
                    help="policy-optimisation objective. " +
                         " | ".join(f"{k}: {v}" for k, v in _describe().items()))
    ap.add_argument("--list-algos", action="store_true",
                    help="print the available RL algorithms and exit")
    ap.add_argument("--scorer", choices=("standalone", "pipeline"), default="standalone")
    ap.add_argument("--motif", default="c1ncnc(N)c1",
                    help="standalone scorer only: the SMARTS it rewards")
    ap.add_argument("--cache", choices=("step", "run", "off"), default="step",
                    help="pipeline scorer only; 'run' reuses scores only while beta remains unchanged")
    ap.add_argument("--calibrate-n", type=int, default=None,
                    help="pipeline scorer only; default rl.calibrate_n from the config")
    ap.add_argument("--baseline-n", type=int, default=None,
                    help="prior samples to score for the baseline; "
                         "default rl_min.baseline_n from the config (2000)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--config", default=None)
    ap.add_argument("--version", default="v3")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)

    if a.list_algos:
        from .algos import EXTRA_CONFIG_KEYS
        for k, v in _describe().items():
            print(f"{k:10} {v}")
            keys = EXTRA_CONFIG_KEYS.get(k, ())
            print(f"{'':10} config block rl.{k}: "
                  f"{', '.join(keys) if keys else '(no extra keys)'}")
        return 0

    missing_args = [f"--{n}" for n in ("prior", "vocab") if not getattr(a, n)]
    if missing_args:
        ap.error(f"the following arguments are required: {', '.join(missing_args)}")

    for p in (Path(a.prior), Path(a.vocab)):
        if not p.exists():
            raise FileNotFoundError(
                f"{p} not found. Train a prior first:\n"
                "  python -m rl_min.train_prior --config <same YAML as RL>"
            )
    from tnk1.utils.common import load_config, sha256_file, write_json_atomic
    from .artifacts import verify_configured_prior, scoring_identity
    _cfg_all = load_config(a.config)
    meta = {"scorer": a.scorer, "seed": a.seed, "device": a.device, "version": a.version,
            "config": _cfg_all["_config_path"], "prior": str(Path(a.prior).resolve()),
            "vocab": str(Path(a.vocab).resolve())}
    _rm = (_cfg_all.get("rl_min") or {})
    _rl = (_cfg_all.get("rl") or {})
    if a.algo is None:
        a.algo = _rl.get("strategy", "dap")
    if a.algo not in _ALGOS:
        ap.error(f"Unknown rl.strategy: {a.algo!r}")
    pick = lambda cli, key, default, cast: cast(cli if cli is not None else _rl.get(key, default))
    dap_kw = dict(steps=pick(a.steps, "steps", 300, int),
                  batch_size=pick(a.batch_size, "batch_size", 64, int),
                  sigma=pick(a.sigma, "sigma", 120.0, float),
                  lr=pick(a.lr, "lr", 1e-4, float),
                  seed=a.seed)
    for cli_name, cfg_key, cast in (
        ("replay_size", "replay_size", int),
        ("replay_batch", "replay_batch", int),
        ("grad_clip", "grad_clip", float),
        ("temperature", "temperature", float),
        ("max_len", "max_len", int),
    ):
        if cfg_key in _rm and _rm[cfg_key] is not None:
            dap_kw[cli_name] = cast(_rm[cfg_key])
    div = _rl.get("diversity") or {}
    if "bucket_size" in div:
        dap_kw["df_bucket"] = int(div["bucket_size"])
    if "min_score" in div:
        dap_kw["df_min_score"] = float(div["min_score"])
    cfg = DAPConfig(**dap_kw)
    meta["dap_config"] = {k: getattr(cfg, k) for k in
                          ("steps", "batch_size", "sigma", "lr", "max_len", "temperature",
                           "grad_clip", "df_bucket", "df_min_score", "replay_size",
                           "replay_batch", "seed")}

    from .algos import EXTRA_CONFIG_KEYS, get_trainer
    algo_cfg = dict((_rl.get(a.algo) or {}))
    allowed = set(EXTRA_CONFIG_KEYS.get(a.algo, ()))
    unknown = sorted(set(algo_cfg) - allowed)
    if unknown:
        raise SystemExit(
            f"config block rl.{a.algo} has key(s) {unknown} that the {a.algo!r} trainer "
            f"never reads. It accepts {sorted(allowed) or 'no extra keys'}. Remove them, "
            f"or they will read as set and do nothing.")
    for k, v in algo_cfg.items():
        setattr(cfg, k, v)
    meta["algo"] = a.algo
    meta["algo_config"] = {k: getattr(cfg, k) for k in sorted(allowed)
                           if hasattr(cfg, k)}

    baseline_n = a.baseline_n if a.baseline_n is not None else int(_rm.get("baseline_n", 2000))
    if baseline_n < 1 or not 0 <= a.seed < 2**32:
        ap.error("Require positive baseline size and seed in [0, 2**32)")
    if a.scorer == "pipeline":
        verify_configured_prior(_cfg_all, a.prior, a.vocab)
    vocab = Vocabulary.load(a.vocab)
    prior = SmilesRNN.load(a.prior, a.device).eval()
    prior.check_vocab(vocab)
    agent = copy.deepcopy(prior)
    meta.update(prior_sha256=sha256_file(a.prior), vocab_sha256=sha256_file(a.vocab))
    name = "rl_min" if a.algo == "dap" else f"rl_{a.algo}"
    if a.scorer == "standalone":
        name = f"standalone_{a.algo}"
    out = Path(a.out) if a.out else Path(_cfg_all["paths"]["runs"]) / name
    out.mkdir(parents=True, exist_ok=True)
    write_json_atomic(out / "meta.json", {**meta, "status": "initializing"})
    evaluation = dict(n=baseline_n, device=a.device, seed=a.seed + 1,
                      temperature=cfg.temperature, max_len=cfg.max_len, guard_batch=cfg.batch_size)

    if a.scorer == "standalone":
        scorer = StandaloneScorer(a.motif)
        baseline_scorer = scorer
        meta.update(motif=a.motif, critic="none", critic_calibrated=False)
    else:
        cache = None if a.cache == "off" else a.cache
        scorer, raw, C, n_cal = build_pipeline_scorer(
            a.config, a.version, a.device, a.calibrate_n, cache)
        meta.update(components=list(raw.components), weights=dict(raw._weights()),
                    critic=raw.critic_id, critic_calibrated=raw.critic_calibrated,
                    scoring_identity=scoring_identity(C))
        baseline_scorer = scorer.static()
        rl = raw.cfg["rl"]
        # A short CLI run must still reach the final uncertainty penalty.
        total = int(rl["steps"])
        if (total < 1 or int(rl["beta_explore_steps"]) < 0
                or any(not np.isfinite(rl[key]) or rl[key] < 0
                       for key in ("beta_explore", "beta_final", "gamma"))):
            ap.error("Invalid beta schedule")
        explore = round(cfg.steps * int(rl["beta_explore_steps"]) / total)
        rl.update(steps=cfg.steps, beta_explore_steps=min(cfg.steps - 1, explore))
        meta["beta_explore_steps"] = rl["beta_explore_steps"]
        if rl.get("calibrate_at_runtime", False) or a.calibrate_n is not None:
            if n_cal < 50:
                ap.error("Runtime calibration requires at least 50 scorable samples")
            torch.manual_seed(a.seed + 2)
            cal_smis = []
            while len(cal_smis) < n_cal:
                k = min(512, n_cal - len(cal_smis))
                seqs, _ = prior.sample_with(vocab, k, cfg.max_len, a.device, cfg.temperature)
                cal_smis.extend(vocab.decode_generated(seqs))
            centres = raw.calibrate(cal_smis)
        else:
            centres = {"pot_c": float(rl["pot_c"]), "sel_c": float(rl["sel_c"]), "n": 0}
        print(f"[calibrate] pot_c={centres['pot_c']:.3f} sel_c={centres['sel_c']:.3f} n={centres['n']}")
        meta["calibration"] = centres

    base = prior_baseline(prior, vocab, baseline_scorer, **evaluation)
    base.pop("smiles")
    print(f"[baseline] prior n={base['n']} mean={base['score_mean']:.4f} validity={base['validity']:.3f}")
    trainer = get_trainer(a.algo)
    print(f"[{a.algo}] {meta['dap_config']}")
    if meta["algo_config"]:
        print(f"[{a.algo}] algo-specific: {meta['algo_config']}")
    elif allowed:
        print(f"[{a.algo}] algo-specific: defaults (config block rl.{a.algo} is absent); "
              f"accepts {sorted(allowed)}")

    hist_path = out / "history.csv"

    def log(m):
        print(f"  step {m['step']:>4} | R {m['score_mean']:.4f} (max {m['score_max']:.3f}) "
              f"| valid {m['validity']:.2f} | uniq {m['uniqueness']:.2f} "
              f"| scaf {m['n_scaffolds']:>3} | loss {m['loss']:9.1f} "
              f"| best {m['replay_best']:.3f}")

    write_json_atomic(out / "baseline.json", base)
    write_json_atomic(out / "meta.json", {**meta, "status": "training"})
    try:
        hist, replay = trainer(prior, agent, vocab, scorer, cfg, a.device,
                               log_every=max(1, cfg.steps // 30), logger=log)
    except Exception as exc:
        write_json_atomic(out / "meta.json", {**meta, "status": "failed", "error": str(exc)})
        raise

    import pandas as pd
    from .algos.common import degeneracy_report

    if not hist or any(not np.isfinite(h[k]) for h in hist for k in
                       ("loss", "score_mean", "score_max", "validity", "uniqueness", "n_scaffolds")):
        raise FloatingPointError("Empty or nonfinite RL history")
    if a.scorer == "pipeline" and (raw.step != len(hist) or scorer.n_calls != len(hist)):
        raise RuntimeError("Reward schedule diverged from the number of policy updates")
    if a.scorer == "pipeline":
        for row, beta in zip(hist, scorer.beta_history, strict=True):
            row["reward_beta"] = beta
        meta.update(oracle_rows=scorer.n_scored, reward_steps=raw.step)
    pd.DataFrame(hist).to_csv(hist_path, index=False)
    degen = degeneracy_report(hist, cfg.batch_size)
    aborted = len(hist) != cfg.steps or bool(hist[-1].get("aborted"))
    meta.update(prior_baseline=base["score_mean"], evaluation_seed=evaluation["seed"],
                first_10_mean=float(np.mean([h["score_mean"] for h in hist[:10]])),
                last_10_mean=float(np.mean([h["score_mean"] for h in hist[-10:]])),
                degeneracy=degen, aborted=aborted, completed_steps=len(hist))

    # Evaluate the final policy on new samples at the same fixed beta, seed
    # and temperature as the prior, without replay or training diversity penalties.
    final = prior_baseline(agent, vocab, baseline_scorer, **evaluation)
    final.pop("smiles")
    delta = final["score_mean"] - base["score_mean"]
    meta.update(agent_evaluation=final, reward_delta=delta)
    reason = rejection_reason(hist, degen, final, aborted)
    rejected = reason is not None
    meta["rejection_reason"] = reason
    if rejected:
        verdict = "ABORTED" if aborted else "REJECTED"
    elif delta > 0:
        verdict = "HIGHER EVALUATION REWARD"
    elif delta < 0:
        verdict = "LOWER EVALUATION REWARD"
    else:
        verdict = "UNCHANGED EVALUATION REWARD"
    if replay.smiles:
        rescored = baseline_scorer(replay.smiles)
        static_scores = np.asarray(rescored["score"], float)
        if static_scores.shape != (len(replay.smiles),) or not np.isfinite(static_scores).all():
            raise ValueError("Invalid final replay scores")
        replay.scores = static_scores.tolist()
    best = pd.DataFrame({"smiles": replay.smiles, "score": replay.scores})
    best = best.loc[best.score > 0].sort_values("score", ascending=False)
    best.to_csv(out / "best_molecules.csv", index=False)
    checkpoint = out / ("rejected_agent.pt" if rejected else "agent.pt")
    agent.save(checkpoint, vocab)
    meta.update(verdict=verdict, status="rejected" if rejected else "complete",
                checkpoint=checkpoint.name, agent_sha256=sha256_file(checkpoint),
                replay_best=float(best.score.max()) if len(best) else 0.0)
    # Write the completion record last so interrupted runs cannot be deployed.
    write_json_atomic(out / "meta.json", meta)
    print(f"[result] {verdict}. Fixed reward prior={base['score_mean']:.4f}, "
          f"agent={final['score_mean']:.4f}, change={delta:+.4f}")
    if rejected:
        print(f"[result] Agent rejected: {reason}")
    print(f"[result] artifacts -> {out}")
    return 1 if rejected else 0


if __name__ == "__main__":
    raise SystemExit(main())
