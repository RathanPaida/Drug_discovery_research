"""Checkpoint identity and completion checks shared by RL and the candidate cycle."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from tnk1.utils.common import sha256_file


def verify_prior(prior, vocab, min_validity, *, max_len=None, temperature=None):
    prior, vocab = Path(prior), Path(vocab)
    path = prior.with_name("prior_qc.json")
    if not path.is_file():
        raise ValueError(f"Missing {path}. Train and quality-check the prior before pipeline RL.")
    qc = json.loads(path.read_text())
    if (qc.get("prior_sha256") != sha256_file(prior)
            or qc.get("vocab_sha256") != sha256_file(vocab)):
        raise ValueError("Prior QC does not match these weights and vocabulary. Rebuild the prior.")
    if (qc.get("passed") is not True or not 0 <= min_validity <= 1
            or not min_validity <= float(qc["validity"]) <= 1):
        raise ValueError("Prior failed the configured validity gate")
    if ((max_len is not None and qc.get("max_len") != max_len)
            or (temperature is not None and qc.get("temperature") != temperature)):
        raise ValueError("Prior QC sampling settings differ from RL. Recheck the prior.")
    return qc


def verify_configured_prior(cfg, prior=None, vocab=None):
    folder = Path(cfg["paths"]["processed"]) / "rl_min"
    rm = cfg.get("rl_min") or {}
    return verify_prior(prior or folder / "prior.pt", vocab or folder / "vocab.txt",
                        float((rm.get("prior") or {}).get("min_validity", 0.80)),
                        max_len=int(rm.get("max_len", 128)),
                        temperature=float(rm.get("temperature", 1.0)))


def scoring_identity(ctx):
    """Identify the frozen data, critic and scoring recipe independently of output paths."""
    cfg = ctx.cfg
    backend = cfg.get("critic", {}).get("backend", "ensemble")
    files = ["admet_bundles.pt", f"splits_{ctx.version}.json"]
    if backend == "ensemble":
        files.extend(["ensemble/manifest.json", "calibrator.pkl", "ad.pkl", "kinase_store.npz"])
    else:
        files.append(f"{backend}_bundle.pkl")
    recipe = {name: cfg.get(name) for name in
              ("targets", "offtarget_panel", "rl", "filters", "tpp", "critic", "admet")}
    return {"version": ctx.version, "dataset": ctx.sha, "backend": backend,
            "artifacts": {f: sha256_file(ctx.proc / f) for f in files},
            "recipe": hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()}


def checked_agent(agent, vocab, ctx):
    """Only a completed production run can supply a policy and reward calibration."""
    agent = Path(agent)
    path = agent.with_name("meta.json")
    if not path.is_file():
        raise ValueError(f"Missing agent metadata: {path}. Rerun the RL stage.")
    meta = json.loads(path.read_text())
    sampling = meta.get("dap_config") or {}
    evaluation = meta.get("agent_evaluation") or {}
    if (meta.get("status") != "complete" or meta.get("scorer") != "pipeline"
            or meta.get("checkpoint") != agent.name or meta.get("aborted") is not False
            or meta.get("rejection_reason") or not sampling.get("steps")
            or meta.get("completed_steps") != sampling["steps"]
            or (meta.get("degeneracy") or {}).get("degenerate") is not False
            or (evaluation.get("degeneracy") or {}).get("degenerate") is not False
            or not 0 < evaluation.get("score_max", 0) <= 1):
        raise ValueError("Agent is not a completed, nondegenerate pipeline run")
    if meta.get("agent_sha256") != sha256_file(agent) or meta.get("vocab_sha256") != sha256_file(vocab):
        raise ValueError("RL checkpoint or vocabulary differs from the completed run")
    if meta.get("scoring_identity") != scoring_identity(ctx):
        raise ValueError("Agent data, critic or reward settings have changed. Rerun RL.")
    centres = meta.get("calibration") or {}
    if not all(isinstance(centres.get(key), (int, float)) and np.isfinite(centres[key])
               for key in ("pot_c", "sel_c")):
        raise ValueError("Missing or nonfinite agent reward calibration")
    return meta
