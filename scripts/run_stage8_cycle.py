"""Stage 8: one DMTA cycle.
  prepare : pool -> hard filter -> dual-model audit -> Pareto top-1500 -> AiZynthFinder -> docking request for Team B
  select  : Team B docking verdicts -> EI/UCB/LCB -> Butina -> stratified 40-compound batch -> contract CSV
  ingest  : Team B results -> evaluate-before-train -> write the next dataset and splits for separate retraining
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tnk1.context import Ctx
from tnk1.utils.common import sha256_file, write_json_atomic
from tnk1.utils.validation import flags, require_columns
from tnk1.active_learning import acquisition as ACQ, batch as B, contract as K, ingest as I
from tnk1.baselines.features import morgan_count


def pool_from_reinvent(paths):
    dfs = [pd.read_csv(p) for p in paths]; d = pd.concat(dfs)
    col = next(c for c in d.columns if c.lower() == "smiles"); return pd.Series(d[col].dropna().unique())


def collect_unique(sample_fn, n, max_rounds=200):
    """Draw from `sample_fn()` until `n` unique non-empty SMILES are held, or the rounds run out.

    Factored out of `pool_from_agent` so the de-duplication and stopping rule are testable
    without torch, a trained agent or a GPU. `sample_fn` returns a list of raw decoded
    strings; duplicates and empties are expected (an autoregressive sampler emits plenty of
    both) and the draw order is preserved so a seeded sampler gives a reproducible pool.
    """
    seen, order = set(), []
    for _ in range(max_rounds):
        if len(order) >= n: break
        batch = sample_fn()
        if not batch: break                      # an exhausted sampler would otherwise spin
        for s in batch:
            s = (s or "").strip()
            if s and s not in seen:
                seen.add(s); order.append(s)
    return order[:n]


def pool_from_agent(agent_path, vocab_path, n, device="cuda", seed=0, batch=4096,
                    max_len=128, temperature=1.0):
    """Sample `n` unique SMILES on-policy from the verified RL agent.

    This is the step the chain was missing. `configs/default.yaml` describes `al.pool_size`
    as "candidates drawn from the trained agent", but nothing sampled from `agent.pt`: the
    chain passed `--rl-csv runs/rl_min/best_molecules.csv`, which is the top-100 replay
    buffer, and then sliced `al.pool_size` out of it. The funnel was therefore starved by
    three orders of magnitude before any filter ran -- `.iloc[:200000]` on 100 rows is 100
    rows, and nothing said so.
    """
    import torch
    from rl_min.model import SmilesRNN
    from rl_min.vocab import Vocabulary
    torch.manual_seed(seed)
    vocab = Vocabulary.load(vocab_path)
    agent = SmilesRNN.load(agent_path, device=device)
    agent.check_vocab(vocab)

    def draw():
        seqs, _ = agent.sample_with(vocab, batch, max_len=max_len, device=device,
                                    temperature=temperature)
        return vocab.decode_generated(seqs)

    smis = collect_unique(draw, n, max_rounds=max(1, 4 * -(-n // batch)))
    print(f"[stage8] sampled {len(smis)} unique SMILES from {agent_path} "
          f"(target {n}, batch {batch}, seed {seed})")
    return pd.Series(smis)


def _std_one(smi):
    """Module-level so it can be pickled for a process pool.

    The import is inside the function on purpose: `standardize_smiles` is imported
    inside `main()`, so it is NOT in this module's namespace, and a module-level
    reference raises NameError in every worker. Catching that would have returned None
    for all 200,000 molecules and the stage would have reported "No candidate passed
    strict profile filters" -- a real-looking scientific result produced by an import
    error. Only the molecule-level failure is caught, and the import is left to raise.
    """
    from tnk1.data.standardize import standardize_smiles
    try:
        return standardize_smiles(smi)
    except (ValueError, RuntimeError, AttributeError, TypeError):
        # one unparseable structure, not a broken environment
        return None


def _standardize_pool(pool, jobs=None, chunk=256):
    """Standardize the candidate pool across cores, with progress.

    This was `[standardize_smiles(s) for s in pool]` -- one core, no output. It was
    invisible while the pool was ~89 molecules, which is all the starved funnel ever
    produced. Now that `--agent` supplies the real `al.pool_size` (200,000), it is the
    single most expensive step in the stage and the stage runs eight times, once per RL
    objective.

    Measured on this node: 12.8 ms/molecule for curated ChEMBL structures, but RL output
    runs several times slower -- generated SMILES carry more tautomeric centres and
    `tautomer.Canonicalize` is combinatorial in those. At ~70 ms/molecule a 200,000
    pool is ~4 hours on one core, so the eight cycles would spend well over a day inside
    this one list comprehension while 15 of the job's 16 cores sat idle.

    Progress is printed every `chunk*40` molecules because the old silence made a slow
    run indistinguishable from a hang -- there was no way to tell, from outside, whether
    four hours meant "nearly done" or "deadlocked".
    """
    import os
    import time
    n = len(pool)
    if jobs is None:
        jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    jobs = max(1, min(jobs, n))
    t0 = time.time()
    print(f"[stage8] standardizing {n:,} pooled molecules on {jobs} core(s)", flush=True)

    def _report(done):
        el = time.time() - t0
        rate = done / el if el > 0 else 0
        eta = (n - done) / rate if rate > 0 else float("nan")
        print(f"[stage8]   standardized {done:,}/{n:,} "
              f"({el/60:.1f} min elapsed, {rate:.0f}/s, ~{eta/60:.1f} min left)",
              flush=True)

    if jobs == 1:
        out = []
        for i, s in enumerate(pool, 1):
            out.append(_std_one(s))
            if i % (chunk * 40) == 0:
                _report(i)
        _report(n)
        return out

    import multiprocessing as mp
    try:
        with mp.Pool(jobs) as p:
            out = []
            for i, r in enumerate(p.imap(_std_one, pool, chunksize=chunk), 1):
                out.append(r)
                if i % (chunk * 40) == 0:
                    _report(i)
    except Exception as e:
        # A pool failure must not lose the stage; fall back rather than crash after the
        # expensive sampling step that produced this pool.
        print(f"[stage8] WARNING process pool failed ({type(e).__name__}: {e}); "
              f"falling back to one core", flush=True)
        return _standardize_pool(pool, jobs=1, chunk=chunk)
    _report(n)
    return out


def require_pool_size(got, want, allow_small):
    """Fail-closed on a pool that is nowhere near the configured size.

    `al.pool_size` silently meaning 100 is the defect this guards. A shortfall is either a
    wiring mistake (no `--agent`, so the pool is the replay buffer) or a sampler that could
    not produce enough unique molecules; both change what the funnel means, so neither may
    pass unremarked. `--allow-small-pool` is the explicit, logged opt-out for smoke runs.
    """
    if got >= want: return
    msg = (f"pool holds {got} molecules but al.pool_size is {want}. "
           f"Pass --agent/--vocab to sample a real pool from the trained agent, lower "
           f"al.pool_size to a number the run can actually supply, or pass "
           f"--allow-small-pool to proceed on {got} and accept that every downstream "
           f"survival rate is computed over that pool, not over {want}.")
    if not allow_small: raise SystemExit(f"[stage8] {msg}")
    print(f"[stage8] WARNING --allow-small-pool: {msg}")


def screen_thresholds(pool, protocol, exploit_min_sel):
    """Only the computational screen can discard the exploration/control strata."""
    target = float(protocol["min_predicted_pactivity"])
    margin = max(float(exploit_min_sel), float(protocol["min_selectivity_margin"]))
    if not np.isfinite([target, margin, exploit_min_sel]).all():
        raise ValueError("Invalid campaign thresholds")
    potency = np.isfinite(pool.mu) & (pool.mu >= target)
    selective = np.isfinite(pool.mu_sel) & (pool.mu_sel >= margin)
    return pool[potency & selective].reset_index(drop=True), {
        "activity_floor": target, "selectivity_floor": margin,
        "activity_passed": int(potency.sum()), "selectivity_passed": int(selective.sum()),
        "both_passed": int((potency & selective).sum())}


def audit_training_rows(ctx, metadata):
    keys = set(ctx.dev_keys)
    if ctx.cfg.get("critic", {}).get("backend", "ensemble") != "ensemble":
        keys = set(metadata["train_keys"])
        calibration = set(metadata["calibration_keys"])
        if (not keys or not calibration or not (keys | calibration) <= ctx.dev_keys
                or keys & calibration):
            raise ValueError("Invalid critic training/calibration split")
    tr = ctx.tnk1_rows(keys, censored=False)
    if set(tr.scaffold) & set(metadata.get("calibration_scaffolds", [])):
        raise ValueError("Audit would use reserved calibration scaffolds")
    return tr


def select_docked(pool, decisions):
    """The docking request contains one decision per candidate SMILES."""
    require_columns(decisions, ["smiles", "docking_ok"])
    if pool.empty or decisions.empty:
        raise ValueError("No candidates or docking decisions")
    for table in (pool, decisions):
        if table.smiles.isna().any() or table.smiles.astype(str).str.strip().eq("").any() or not table.smiles.is_unique:
            raise ValueError("Missing or duplicate docking structure")
    if set(decisions.smiles) != set(pool.smiles):
        raise ValueError("Docking decisions do not cover this exact candidate pool")
    if "docking_success" in decisions:
        if (flags(decisions.docking_ok) & ~flags(decisions.docking_success)).any():
            raise ValueError("A failed docking trial was marked accepted")
    passed = decisions.loc[flags(decisions.docking_ok), "smiles"]
    selected = pool.loc[pool.smiles.isin(passed)].copy()
    if selected.empty:
        raise ValueError("No passing docking decisions")
    return selected


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("prepare", "select", "ingest")); ap.add_argument("--cycle", type=int, required=True)
    ap.add_argument("--rl-csv", nargs="*"); ap.add_argument("--docking", default=None); ap.add_argument("--results", default=None)
    # The pool. `--agent` is the scientifically correct source: al.pool_size molecules
    # sampled on-policy from the trained generator. `--rl-csv` alone is the top-100 replay
    # buffer and is now rejected unless --allow-small-pool says so out loud.
    ap.add_argument("--agent", default=None, help="trained agent.pt to sample the pool from "
                    "(default follows rl.strategy in the selected config)")
    ap.add_argument("--vocab", default=None, help="vocabulary for --agent "
                    "(default: <processed>/rl_min/vocab.txt)")
    ap.add_argument("--sample-batch", type=int, default=4096, help="agent samples per draw")
    ap.add_argument("--sample-seed", type=int, default=None, help="default: --cycle")
    ap.add_argument("--allow-small-pool", action="store_true",
                    help="proceed when the pool is smaller than al.pool_size (smoke runs)")
    ap.add_argument("--std-jobs", type=int, default=None,
                    help="cores for standardizing the pool (default: SLURM_CPUS_PER_TASK, "
                         "else os.cpu_count). 1 restores the old serial behaviour, which "
                         "on a 200k pool of generated molecules is about four hours.")
    ap.add_argument("--aizynth-config", default=None,
                    help="default: <repo>/configs/aizynth.yml")
    # Retrosynthetic feasibility FILTERS candidates; it feeds no model. Skipping changes
    # which molecules reach docking and invalidates nothing upstream. It is also the
    # slowest step in the pipeline (5-30 s x al.pareto_keep candidates = 2-12 h), and
    # AiZynthFinder needs ~1 GB of model files that are not in this repository.
    ap.add_argument("--skip-retro", action="store_true",
                    help="bypass the AiZynthFinder synthesisability screen")
    ap.add_argument("--screen-protocol", type=Path, help="Computational campaign only, without lab batch selection")
    ap.add_argument("--config", default=None)       # None -> tnk1.utils.paths.default_config()
    ap.add_argument("--version", default="v3")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.cycle < 1:
        ap.error("--cycle must be positive")
    protocol = None
    if a.screen_protocol:
        if a.cmd != "prepare" or a.skip_retro:
            ap.error("--screen-protocol requires prepare with route screening")
        import yaml
        from tnk1.docking.validation import validate_protocol
        protocol = yaml.safe_load(a.screen_protocol.read_text())
        validate_protocol(protocol)
    if a.cmd == "select" and not a.docking:
        ap.error("select requires --docking with the completed docking request")
    if a.cmd == "ingest" and not a.results:
        ap.error("ingest requires --results")
    C = Ctx(a.config, a.version, a.device); cfg, al = C.cfg, C.cfg["al"]
    from tnk1.utils.paths import repo_root
    if a.aizynth_config is None:
        a.aizynth_config = str(repo_root() / "configs" / "aizynth.yml")
    cyc = C.runs / f"cycle_{a.cycle:02d}"; cyc.mkdir(parents=True, exist_ok=True)

    from tnk1.rl.scorer import Scorer
    from tnk1.zoo.deployment import load_scoring_stack

    if a.cmd == "prepare":
        if any((cyc / name).exists() for name in ("contract_to_team_b.csv", "contract_manifest.json", "results.csv")):
            raise FileExistsError("This cycle already has a contract or returns. Prepare a new cycle.")
        from tnk1.baselines.models import TanimotoGP
        from tnk1.active_learning.retro import retro_screen
        from rl_min.artifacts import scoring_identity
        scoring_inputs = scoring_identity(C)
        want = int(al["pool_size"])
        seed = a.cycle if a.sample_seed is None else a.sample_seed
        strategy = cfg["rl"].get("strategy", "dap")
        default_dir = "rl_min" if strategy == "dap" else f"rl_{strategy}"
        agent_p = Path(a.agent) if a.agent else C.runs / default_dir / "agent.pt"
        vocab_p = Path(a.vocab) if a.vocab else C.proc / "rl_min" / "vocab.txt"
        if want < 1 or a.sample_batch < 1:
            raise ValueError("Pool and sampling batch sizes must be positive")
        # Validate the same stack used below before sampling or reading a replay pool.
        scorer = Scorer.from_context(C)
        tr = audit_training_rows(C, scorer.training_metadata)
        agent_meta = None
        if a.agent or (agent_p.exists() and vocab_p.exists()):
            if not agent_p.exists(): raise SystemExit(f"[stage8] --agent {agent_p} does not exist")
            if not vocab_p.exists(): raise SystemExit(f"[stage8] --vocab {vocab_p} does not exist")
            from rl_min.artifacts import checked_agent
            agent_meta = checked_agent(agent_p, vocab_p, C)
            sampling = agent_meta["dap_config"]
            cfg["rl"].update({k: agent_meta["calibration"][k] for k in ("pot_c", "sel_c")})
            pool = pool_from_agent(agent_p, vocab_p, want, device=a.device, seed=seed,
                                   batch=a.sample_batch, max_len=sampling["max_len"],
                                   temperature=sampling["temperature"])
        else:
            if cfg["rl"].get("calibrate_at_runtime", False):
                raise SystemExit("Calibrated scoring requires a verified --agent and its metadata")
            if not a.rl_csv:
                raise SystemExit(f"[stage8] no pool source: {agent_p} is absent and no "
                                 f"--rl-csv was given")
            print(f"[stage8] NOTE no agent at {agent_p}; falling back to --rl-csv, which is "
                  f"the RL replay buffer (the top-scoring molecules kept during training), "
                  f"not a sample from the generator's current distribution.")
            pool = pool_from_reinvent(a.rl_csv).sample(frac=1.0, random_state=seed)
        require_pool_size(len(pool), want, a.allow_small_pool)
        pool_realised = len(pool)
        pool = pool.iloc[:want]
        # DURABLE FUNNEL RECORD, next to the candidates it describes.
        #
        # The counts below are printed, and run_pipeline.py used to point every cycle at
        # one runs/pipeline/cycle.log, so the next algorithm's run truncated the previous
        # one's funnel. cycle_11..cycle_15 are the result: 1500 rows each (the
        # al.pareto_keep cap, so the true survivor count is not even known) with no
        # recoverable record of which agent produced them, how big the pool really was --
        # ahc needed --allow-small-pool, so its survival rates are over an unknown number
        # -- or what fraction the cross-architecture audit rejected.
        #
        # scripts/compare_sweeps.py wanted exactly this and had no source for it: it
        # globbed cycle_* dirs and `break`ed on the first one holding a CSV, which sorts to
        # cycle_02 (header only), so it printed `cycle_candidates = 0` for all eight
        # objectives regardless of what they produced.
        F = {"cycle": a.cycle, "version": a.version, "dataset": C.sha, "agent": str(agent_p) if agent_meta else None,
             "scoring_identity": scoring_inputs, "selection_config": al,
             "agent_sha256": agent_meta["agent_sha256"] if agent_meta else None,
             "algo": agent_meta["algo"] if agent_meta else None,
             "critic": cfg.get("critic", {}).get("backend", "ensemble"),
             "critic_scoring": scorer.training_metadata.get("scoring"),
             "rl_csv": a.rl_csv, "sample_seed": seed, "pool_want": want,
             "pool_realised": pool_realised,
             "allow_small_pool": bool(a.allow_small_pool),
             "audit_tol": float(al["audit_tol"]), "pareto_keep": int(al["pareto_keep"]),
             "screen_protocol_sha256": sha256_file(a.screen_protocol) if protocol else None,
             "skip_retro": bool(a.skip_retro)}

        def _funnel(**kw):
            F.update(kw)
            if "final" in kw:
                F["pool_sha256"] = sha256_file(cyc / "candidates_pre_docking.csv")
            write_json_atomic(cyc / "funnel.json", F)

        _funnel()
        # FUNNEL COUNTS. Every step below throws molecules away, and until now none of
        # them said how many. A stage that ran for four hours and produced nothing was
        # indistinguishable, from the log, from a stage that was still working -- the
        # only output between "sampled" and the end was silence. Each survivor count is
        # printed as each stage completes.
        std = _standardize_pool(list(pool), jobs=a.std_jobs); rows = [r for r in std if r]
        print(f"[stage8] funnel: {len(pool):,} sampled -> {len(rows):,} standardized "
              f"({len(pool) - len(rows):,} unparseable or outside the med-chem filter)",
              flush=True)
        P = (pd.DataFrame(rows).drop_duplicates("inchikey_block1") if rows else
             pd.DataFrame(columns=["smiles", "inchikey_block1"]))
        print(f"[stage8] funnel: {len(P):,} unique by InChIKey block", flush=True)
        _funnel(standardized=len(rows), unique_by_inchikey=len(P))
        P = P[~P.inchikey_block1.isin(set(C.df.inchikey_block1))].reset_index(drop=True)      # vs ChEMBL + in-house
        print(f"[stage8] funnel: {len(P):,} novel vs ChEMBL + in-house", flush=True)
        _funnel(novel_vs_measured=len(P))
        if P.empty:
            P.to_csv(cyc / "candidates_pre_docking.csv", index=False)
            P[["smiles"]].assign(docking_ok="").to_csv(cyc / "docking_request.csv", index=False)
            _funnel(final=0, stopped_at="novel_vs_measured")
            print("No standardized molecules survived the measured-compound exclusion")
            return
        sc = scorer.score(list(P.smiles), advance=False); P = P.assign(**{k: v for k, v in sc.items() if k != "beta"})
        P['selectivity_qualified'] = P.scorable & np.isfinite(P.mu_sel) & (P.mu_sel >= al['exploit_min_sel'])
        _funnel(selectivity_threshold=float(al['exploit_min_sel']),
                selectivity_qualified=int(P.selectivity_qualified.sum()))
        from tnk1.rl.reward import tpp_select
        tpp_mask, tpp_report = tpp_select(P, cfg.get("tpp"))
        if tpp_report["skipped"]: raise ValueError(f"Missing TPP endpoints: {tpp_report['skipped']}")
        P = P[(P.R > 0) & tpp_mask].reset_index(drop=True)                                                 # I_hard(x) = 1
        print(f"[stage8] funnel: {len(P):,} passed the hard gate (R > 0 and TPP)",
              flush=True)
        _funnel(hard_gate=len(P))
        stop = "hard_gate"
        if protocol and not P.empty:
            P, diagnostics = screen_thresholds(P, protocol, al["exploit_min_sel"])
            _funnel(absolute_screen=diagnostics)
            stop = "absolute_screen"
        if P.empty:
            P.to_csv(cyc / "candidates_pre_docking.csv", index=False)
            P[["smiles"]].assign(docking_ok="").to_csv(cyc / "docking_request.csv", index=False)
            _funnel(final=0, stopped_at=stop)
            print("No candidate passed strict profile filters")
            return
        # Shared training data and possibly a shared model family. Agreement is diagnostic.
        gp = TanimotoGP(device=a.device).fit(morgan_count(tr.smiles), tr.pact.values)
        print(f"[stage8] GP agreement check: scoring {len(P):,} candidates with "
              f"the Tanimoto GP", flush=True)
        # Batched inside TanimotoGP.predict: an ExactGP builds the full joint posterior
        # over whatever it is given, so one pass over ~117k candidates asked for a
        # 117,000^2 covariance block and died with "Tried to allocate 51.29 GiB".
        P["mu_gp"] = gp.predict(morgan_count(P.smiles))
        # Record disagreement before filtering. Its direction alone cannot identify the error.
        if not np.isfinite(P.mu_gp.to_numpy()).all():
            raise ValueError("Nonfinite GP predictions in the candidate audit")
        _signed = (P.mu - P.mu_gp)
        _gap = _signed.abs()
        _audit = {
            # Over the molecules ENTERING the audit, not the survivors. A backfilled
            # funnel.json can only report the survivors, and the two populations differ by
            # exactly the thing the gate removed, so each record says which it is.
            "computed_over": "all audited molecules (pre-gate)",
            "interpretation": "Shared-data GP agreement, possibly a member of the critic library",
            "training_rows": int(len(tr)),
            "audited": int(len(P)),
            "frac_critic_above_gp": round(float((_signed > 0).mean()), 4),
            "signed_gap_median": round(float(_signed.median()), 4),
            "gap_median": round(float(_gap.median()), 4),
            "gap_p90": round(float(_gap.quantile(0.9)), 4),
            "reward_gap_pearson": (round(float(P.R.corr(_gap)), 4)
                                   if len(P) > 2 and P.R.std() > 0 and _gap.std() > 0 else None),
        }
        P = P[_gap <= al["audit_tol"]].reset_index(drop=True)
        print(f"[stage8] funnel: {len(P):,} agreed with the GP within "
              f"{al['audit_tol']} log units", flush=True)
        print(f"[stage8] prediction gap: critic above GP on "
              f"{_audit['frac_critic_above_gp']:.1%} of audited molecules, median "
              f"{_audit['signed_gap_median']:+.3f} log units, reward-vs-gap Pearson "
              f"{_audit['reward_gap_pearson']}", flush=True)
        _funnel(audit=_audit, audit_passed=len(P),
                audit_pass_rate=(round(len(P) / _audit["audited"], 4)
                                 if _audit["audited"] else None))
        if P.empty:
            P.to_csv(cyc / "candidates_pre_docking.csv", index=False)
            P[["smiles"]].assign(docking_ok="").to_csv(cyc / "docking_request.csv", index=False)
            _funnel(final=0, stopped_at="audit")
            print("No candidate passed the GP agreement threshold")
            return
        objs = np.c_[P.mu - P.sigma_epi, P.mu_sel - P.sigma_sel, P.adme, P.ad, P.sa, P.safety]
        P = P.iloc[ACQ.top_by_pareto(objs, al["pareto_keep"], P.R.values)].reset_index(drop=True)
        _funnel(pareto_kept=len(P), hit_pareto_cap=bool(len(P) >= int(al["pareto_keep"])))
        if not np.isfinite(scorer.ad.d_thr_fp):
            raise ValueError("Invalid fingerprint applicability threshold")
        P["in_domain"] = (P.d_lat <= scorer.ad.d_thr_lat) & (P.d_fp <= scorer.ad.d_thr_fp)
        P["pactivity_lower"], P["pactivity_upper"] = scorer.cal.interval(
            P.mu.to_numpy(), np.hypot(P.sigma_epi.to_numpy(), P.sigma_ale.to_numpy()))
        _funnel(pareto_in_domain=int(P.in_domain.sum()), interval_alpha=float(scorer.cal.alpha))
        if a.skip_retro:
            print(f"[stage8] {len(P)} candidates have no route verification (--skip-retro).")
            P = P.assign(retro_ok=False, route_method="unchecked", state_score=float("nan"), n_steps=-1)
        else:
            rs = retro_screen(list(P.smiles), a.aizynth_config, al["retro_max_steps"], al["retro_min_state_score"])
            P = P.merge(rs[["smiles", "retro_ok", "state_score", "n_steps", "routes_json", "route_method", "stock_name"]], on="smiles", how="left", validate="one_to_one")
            P = P[flags(P.retro_ok)]
        P.to_csv(cyc / "candidates_pre_docking.csv", index=False)
        P[["smiles"]].assign(docking_ok="").to_csv(cyc / "docking_request.csv", index=False)
        _funnel(final=len(P), stopped_at=None)
        label = "unscreened" if a.skip_retro else "route-screened"
        print(f"{len(P)} {label} candidates -> {cyc/'docking_request.csv'}")

    elif a.cmd == "select":
        from rl_min.artifacts import scoring_identity
        pool_path = cyc / "candidates_pre_docking.csv"
        funnel = json.loads((cyc / "funnel.json").read_text())
        if (funnel.get("pool_sha256") != sha256_file(pool_path) or funnel.get("dataset") != C.sha
                or funnel.get("version") != a.version or funnel.get("cycle") != a.cycle
                or funnel.get("scoring_identity") != scoring_identity(C)
                or funnel.get("selection_config") != al):
            raise ValueError("Stale pool, changed scoring inputs or incomplete cycle. Repeat prepare.")
        if funnel.get("screen_protocol_sha256"):
            raise ValueError("Screening-only pools lack exploration and control strata. Prepare a separate cycle.")
        if funnel.get("allow_small_pool") or getattr(C, "subsampled", False):
            raise ValueError("Diagnostic pools cannot issue a contract")
        if funnel.get("skip_retro"):
            raise ValueError("Diagnostic pools have no route verification and cannot issue a contract")
        P = select_docked(pd.read_csv(pool_path), pd.read_csv(a.docking))
        if not flags(P.retro_ok).all() or not P.route_method.eq("aizynthfinder").all():
            raise ValueError("Missing route screen for selected compounds")
        _, cal, _ = load_scoring_stack(C)
        ytr = C.tnk1_rows(C.dev_keys, censored=False); ybest = float(ytr.pact.max())
        P["ei"] = ACQ.expected_improvement(P.mu.values, P.sigma_epi.values, ybest, al["ei_xi"])
        P["ucb"] = ACQ.ucb(P.mu.values, P.sigma_epi.values, al["ucb_kappa"]); P["lcb"] = ACQ.lcb(P.mu.values, P.sigma_epi.values, al["exploit_lcb_k"])
        P["cluster"] = B.butina_clusters(list(P.smiles), al["butina_dist"]); P["passes_filters"] = True
        from tnk1.rl.reward import tpp_select
        mask, report = tpp_select(P, cfg.get("tpp"))
        if report["skipped"]:
            raise ValueError(f"Missing mandatory final-selection endpoints: {report['skipped']}")
        P["passes_filters"] = mask
        # al.exploit_min_sel and al.explore_min_mu were declared in configs/default.yaml but
        # NEVER PASSED here, so `select_batch`'s own defaults applied and the two config
        # knobs did nothing. They happened to hold the same values, which is why it was
        # invisible: editing the config changed no behaviour. Same defect class as the
        # `censor_tau` argument documented in tnk1/data/activity.py.
        sel = B.select_batch(P, al["batch"], al["max_per_cluster"], set(ytr.scaffold),
                             seed=a.cycle,
                             exploit_min_sel=al["exploit_min_sel"],
                             explore_min_mu=al["explore_min_mu"])
        if sel.empty:
            raise ValueError("No eligible compounds for the contract")
        if len(sel) < sum(al["batch"].values()):
            print(f"Warning: only {len(sel)} eligible compounds. Requested quotas were not filled.")
        from rdkit import Chem
        ct = K.build_contract(sel, a.cycle, cal, lambda s: Chem.MolToInchiKey(Chem.MolFromSmiles(s)))
        if not ct.inchikey.str[:14].eq(sel.inchikey_block1.reset_index(drop=True)).all():
            raise ValueError("Candidate identity changed before contract generation")
        contract_path = cyc / "contract_to_team_b.csv"
        if contract_path.exists() or (cyc / "contract_manifest.json").exists():
            raise FileExistsError("A frozen contract exists. Select a new cycle for a new contract.")
        ct.to_csv(contract_path, index=False, mode="x")
        write_json_atomic(cyc / "contract_manifest.json",
                          dict(sha256=sha256_file(contract_path), dataset=C.sha, version=a.version,
                               pool=funnel["pool_sha256"], docking=sha256_file(a.docking),
                               selection_config=al, control_sampling="random_before_ranking",
                               censor_tau=cfg["data"]["censor_tau"]))
        print(ct.batch_slice.value_counts().to_dict(), "->", contract_path)
    elif a.cmd == "ingest":
        from tnk1.data.splits import build_tnk1_splits
        from tnk1.utils.common import save_locked
        if getattr(C, "subsampled", False):
            raise ValueError("Cannot append measurements to a subsampled dataset")
        if not (cyc / "contract_manifest.json").is_file():
            raise ValueError("A frozen contract manifest is required before appending to the dataset")
        tau = cfg["data"]["censor_tau"]
        res = I.attach_contract(pd.read_csv(a.results), cyc, a.cycle, C.sha, censor_tau=tau)
        if res.empty:
            raise ValueError("No returned measurements")
        rep = I.evaluate_prospective(res, censor_tau=tau)
        new = I.to_training_rows(res, cfg["finetune"]["inhouse_weight"], C.tnk1, tau)
        I.save_cycle_returns(a.results, cyc)
        print(rep)
        pd.Series({k: v for k, v in rep.items() if k != "by_slice"}).to_csv(cyc / "prospective_metrics.csv")
        pd.DataFrame.from_dict(rep["by_slice"], orient="index").to_csv(cyc / "prospective_by_slice.csv")
        held_scaffolds = set(C.tnk1_rows(C.test_keys).scaffold)
        excluded = new.scaffold.isin(held_scaffolds) | new.inchikey_block1.isin(C.df.inchikey_block1)
        if excluded.any():
            print(f"Excluded {int(excluded.sum())} known or holdout-scaffold returns from training")
        new = new.loc[~excluded]
        if new.empty:
            print("No eligible rows to append")
            return
        if new.inchikey_block1.duplicated().any():
            raise ValueError("Repeated connectivity keys in the new batch")
        merged = pd.concat([C.df, new], ignore_index=True)
        version = f"{a.version}_c{a.cycle:02d}"
        split_path = C.proc / f"splits_{version}.json"
        if split_path.exists():
            raise FileExistsError(f"Frozen split already exists: {split_path}")
        sc = cfg["splits"]
        split = build_tnk1_splits(merged, C.tnk1, sc["tnk1_test_frac"], sc["n_outer"],
                                  sc["n_inner"], sc["seed"], frozen_test_keys=C.test_keys)
        split["dataset_sha256"] = save_locked(merged, C.proc / f"kinome_long_{version}.parquet")
        write_json_atomic(split_path, split)
        print(f"Extended dataset and frozen splits saved for --version {version}")

if __name__ == "__main__":
    main()
