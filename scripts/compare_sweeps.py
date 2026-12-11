"""Read everything the Cycle-03 sweeps wrote and print one table per question.

    python scripts/compare_sweeps.py
    python scripts/compare_sweeps.py --runs runs --json

Four questions, four tables:

  1. **Which base model predicts TNK1 best?**     runs/stage2b_zoo_summary*.csv
  2. **Which representation?**                    runs/stage2b_rep_*_summary.csv
  3. **Does combining them help?**                runs/stage4b_stack.json
  4. **Which RL objective generates best?**       runs/rl_*/history.csv + meta.json

Reads only; writes nothing unless `--json` is given. Missing inputs are reported as
missing rather than skipped silently -- an absent sweep and a failed sweep look identical
in a results directory, and only one of them means "re-run it".

Use score_mean_eval and prior_baseline to compare fixed-reward samples. Training
scores include the changing uncertainty penalty and scaffold filter. Read diversity
and audit results alongside the rewards. Missing cycle counts mean that no matching
completed funnel was available.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _print_missing(label, paths):
    print(f"  (no {label} found; looked for {', '.join(str(p) for p in paths)})")


def models_table(runs: Path) -> pd.DataFrame | None:
    files = sorted(runs.glob("stage2b_zoo*_summary.csv")) + \
        ([runs / "stage2b_zoo_summary.csv"] if (runs / "stage2b_zoo_summary.csv").exists() else [])
    files = sorted(set(files))
    if not files:
        return None
    frames = []
    for f in files:
        d = pd.read_csv(f, index_col=0)
        d["source"] = f.name
        frames.append(d)
    D = pd.concat(frames)
    cols = [c for c in ("spearman_mean", "spearman_std", "rmse_mean", "rmse_std",
                        "err_unc_rho_mean", "cnll_mean", "mis_area_mean", "n_folds")
            if c in D.columns]
    return D[cols + ["source"]].sort_values(
        "spearman_mean" if "spearman_mean" in cols else cols[0], ascending=False)


def reps_table(runs: Path) -> pd.DataFrame | None:
    rows = []
    for f in sorted(runs.glob("stage2b_rep_*.json")):
        try:
            j = json.loads(f.read_text())
        except Exception:
            continue
        rep = f.stem.replace("stage2b_rep_", "")
        rows.append({"representation": rep,
                     "best_model": j.get("best_by_spearman"),
                     "best_spearman": j.get("best_spearman"),
                     "n_models": len(j.get("models_run") or []),
                     "n_skipped": len(j.get("models_skipped") or {})})
    return pd.DataFrame(rows).sort_values("best_spearman", ascending=False) if rows else None


def stack_summary(runs: Path) -> dict | None:
    p = runs / "stage4b_stack.json"
    if not p.exists():
        return None
    j = json.loads(p.read_text())
    d = j.get("discrete_super_learner", {})
    out = {"chosen": d.get("chosen"), "metric": j.get("metric"),
           "cv_risk": d.get("cv_risk"),
           "best_single_risk": d.get("best_single_risk"),
           "best_stack_risk": d.get("best_stack_risk"),
           "stack_helps": d.get("stack_beats_best_single"),
           "n_models": j.get("n_models"), "n_rows": j.get("n_rows")}
    if 'nested_report' in j:
        out.update(nested_rmse=j['nested_report'].get('rmse'),
                   nested_spearman=j['nested_report'].get('spearman'),
                   risk_interpretation='cv_risk selects internally; nested metrics evaluate the full procedure')
    u = j.get("uncertainty") or {}
    if u:
        r = u.get("report_moment_matched") or {}
        out.update({"combined_err_unc_rho": r.get("err_unc_rho"),
                    "combined_cov90": r.get("cov90"),
                    "combined_cnll": r.get("cnll"),
                    "sigma_epi": (u.get("moment_matched") or {}).get("sigma_epi"),
                    "mixture_nll_uniform": u.get("mixture_nll_uniform"),
                    "mixture_nll_stacked": u.get("mixture_nll_log_score_weights")})
    out["weights"] = d.get("weights")
    return out


def rl_table(runs: Path, tail: int = 20) -> pd.DataFrame | None:
    rows = []
    if tail < 1:
        raise ValueError("RL tail length must be positive")
    status_path = runs / "campaign_status.json"
    campaign = json.loads(status_path.read_text()) if status_path.is_file() else {}
    dirs = {h.parent for pattern in ("rl_*/history.csv", "*/rl_*/history.csv")
            for h in runs.glob(pattern)}
    for d in sorted(dirs):
        h = d / "history.csv"
        if not h.exists():
            continue
        try:
            H = pd.read_csv(h)
        except pd.errors.EmptyDataError:
            continue
        if H.empty:
            continue
        meta = {}
        if (d / "meta.json").exists():
            try:
                meta = json.loads((d / "meta.json").read_text())
            except Exception:
                pass
        base = {}
        if (d / "baseline.json").exists():
            try:
                base = json.loads((d / "baseline.json").read_text())
            except Exception:
                pass
        t = H.tail(tail)
        status = meta.get("status", "legacy")
        if status in {"initializing", "training", "failed"}:
            # A previous run's history may still be present until training finishes.
            rows.append({"run": d.relative_to(runs).as_posix(), "algo": meta.get("algo"),
                         "status": status, "error": meta.get("error")})
            continue
        algo = meta.get("algo", "dap" if d.name == "rl_min" else d.name.removeprefix("rl_"))
        if campaign and status == "complete" and campaign.get("rl_" + algo, {}).get("exit") != 0:
            status = "incomplete"
        complete = (status == "complete" and not meta.get("aborted")
                    and not meta.get("rejection_reason")
                    and not ((meta.get("agent_evaluation") or {}).get("degeneracy") or {}).get("degenerate")
                    and not (meta.get("degeneracy") or {}).get("degenerate"))
        evaluation = (meta.get("agent_evaluation") or {}) if complete else {}
        baseline = meta.get("prior_baseline", base.get("score_mean"))
        score = evaluation.get("score_mean")
        comparable = score is not None and baseline is not None
        r = {"run": d.relative_to(runs).as_posix(), "status": status,
             "algo": algo, "critic": meta.get("critic"),
             "rejection_reason": meta.get("rejection_reason"),
             "validity_eval": evaluation.get("validity"),
             "uniqueness_eval": evaluation.get("uniqueness"),
             "steps": int(H.step.max()) if "step" in H else len(H),
             "score_mean_last": float(t.score_mean.mean()) if "score_mean" in t else np.nan,
             "score_max": float(H.score_max.max()) if "score_max" in H else np.nan,
             "prior_baseline": baseline,
             "score_mean_eval": score,
             "reward_delta": score - baseline if comparable else None,
             "reward_vs_prior": score / baseline if comparable and baseline > 0 else None,
             "validity_last": float(t.validity.mean()) if "validity" in t else np.nan,
             "uniqueness_last": float(t.uniqueness.mean()) if "uniqueness" in t else np.nan,
             "n_scaffolds_last": float(t.n_scaffolds.mean()) if "n_scaffolds" in t else np.nan,
             "verdict": meta.get("verdict"),
             "minutes": float(H.elapsed_s.max() / 60) if "elapsed_s" in H else np.nan}
        cycle_ok = not campaign or campaign.get("candidates_" + algo, {}).get("exit") == 0
        if complete and cycle_ok and meta.get("agent_sha256"):
            r.update(_cycle_for_agent(d.parent, d, meta["agent_sha256"]))
        rows.append(r)
    return pd.DataFrame(rows) if rows else None


def _cycle_for_agent(runs: Path, run_dir: Path, digest: str) -> dict:
    """Read only a completed funnel from this exact agent in the same run."""
    out: dict = {}
    for cyc in sorted(runs.glob("cycle_*"), reverse=True):
        f = cyc / "funnel.json"
        if not f.is_file():
            continue
        try:
            F = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        agent = str(F.get("agent", ""))
        if (not agent or Path(agent.replace("\\", "/")).parent.name != run_dir.name
                or F.get("agent_sha256") != digest or F.get("final") is None):
            continue
        out["cycle"] = cyc.name
        out["cycle_candidates"] = F["final"]
        out["novel_vs_measured"] = F.get("novel_vs_measured")
        out["skip_retro"] = F.get("skip_retro")
        out["stopped_at"] = F.get("stopped_at")
        out["absolute_selectivity_passed"] = F.get("selectivity_qualified")
        out["after_profile"] = F.get("hard_gate")
        out["after_activity_and_selectivity"] = (F.get("absolute_screen") or {}).get("both_passed")
        out["pareto_in_domain"] = F.get("pareto_in_domain")
        if F.get("audit_pass_rate") is not None:
            out["audit_pass"] = F["audit_pass_rate"]
        a = F.get("audit") or {}
        above = a.get("frac_critic_above_gp", a.get("frac_ensemble_above_gp"))
        if above is not None:
            out["critic_above_gp"] = above
            if F.get("critic", "ensemble") == "ensemble":
                out["ens_above_gp"] = above
        if a.get("signed_gap_median") is not None:
            out["gap_med"] = a["signed_gap_median"]
        if a.get("reward_gap_pearson") is not None:
            out["R_vs_gap"] = a["reward_gap_pearson"]
        if F.get("pool_realised") is not None and F.get("pool_want"):
            out["pool_frac"] = round(F["pool_realised"] / F["pool_want"], 3)
        break
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=None, help="default: paths.runs from the config")
    ap.add_argument("--config", default=None)
    ap.add_argument("--tail", type=int, default=20,
                    help="RL: average the last N steps for the 'last' columns")
    ap.add_argument("--json", action="store_true",
                    help="also write <runs>/sweep_comparison.json")
    a = ap.parse_args(argv)

    if a.runs:
        runs = Path(a.runs)
    else:
        from tnk1.utils.common import load_config
        runs = Path(load_config(a.config)["paths"]["runs"])
    print(f"reading {runs}\n")
    out: dict = {"runs_dir": str(runs)}

    print("=" * 78)
    print("1. BASE MODELS -- which predicts TNK1 best?  (higher Spearman is better)")
    print("=" * 78)
    M = models_table(runs)
    if M is None:
        _print_missing("model-zoo summary", [runs / "stage2b_zoo_summary.csv"])
        print("   produce it:  python scripts/run_stage2b_zoo.py --version v3 --repeats 10")
    else:
        print(M.round(3).to_string())
        out["models"] = json.loads(M.reset_index().to_json(orient="records"))
        print("\n   NB `err_unc_rho` is the correlation between |error| and the model's own "
              "sigma.\n       The deep ensemble's was -0.021; anything above +0.20 is a sigma "
              "worth\n       putting in the reward and the conformal interval.")

    print("\n" + "=" * 78)
    print("2. REPRESENTATIONS -- which feature set?")
    print("=" * 78)
    R = reps_table(runs)
    if R is None:
        _print_missing("representation sweep", [runs / "stage2b_rep_*.json"])
        print("   produce it:  bash hpc/run_sweeps.sh reps")
    else:
        print(R.round(3).to_string(index=False))
        out["representations"] = json.loads(R.to_json(orient="records"))

    print("\n" + "=" * 78)
    print("3. STACKING -- does combining the zoo beat the best single model?")
    print("=" * 78)
    S = stack_summary(runs)
    if S is None:
        _print_missing("stack report", [runs / "stage4b_stack.json"])
        print("   produce it:  python scripts/run_stage4b_stack.py --version v3")
    else:
        w = S.pop("weights", None)
        for k, v in S.items():
            print(f"   {k:26} {v}")
        if w:
            top = {k: round(v, 4) for k, v in sorted(w.items(), key=lambda kv: -kv[1])
                   if v > 1e-3}
            print(f"   {'weights':26} {top}")
        if S.get("stack_helps") is False:
            print("\n   The discrete super learner chose a SINGLE model over every "
                  "combiner.\n   That is a real answer: ship the single model.")
        out["stack"] = {**S, "weights": w}

    print("\n" + "=" * 78)
    print("4. RL OBJECTIVES -- which generator?  (read ALL the columns, not score_mean)")
    print("=" * 78)
    L = rl_table(runs, a.tail)
    if L is None:
        _print_missing("RL histories", [runs / "rl_*/history.csv"])
        print("   produce them:  bash hpc/run_sweeps.sh rl")
    else:
        print(L.round(3).to_string(index=False))
        out["rl"] = json.loads(L.to_json(orient="records"))
        print("   Compare score_mean_eval with prior_baseline. Training rewards vary with the schedule.")
        print("   Check diversity, audit results and candidate counts before selecting an agent.")
        print("   Missing cycle figures mean no matching completed funnel was found.")

    if a.json:
        p = runs / "sweep_comparison.json"
        p.write_text(json.dumps(out, indent=2, default=float))
        print(f"\nwrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
