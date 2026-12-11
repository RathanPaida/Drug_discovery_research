"""Nested scaffold CV on exact TNK1 development rows.

Repeat zero reuses frozen folds. Later repeats measure split sensitivity on the
same compounds. Paired statistics are approximate. The OOF file is diagnostic.
Stage 4b independently refits its entire stack inside every outer training fold.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import tnk1.zoo as Z  # noqa: E402
from tnk1.context import Ctx
from tnk1.evaluation.stats import adjust_comparisons, corrected_resampled_ttest
from tnk1.zoo import benchmark as B, features as FZ
from tnk1.zoo.registry import BASELINE_MODELS
from tnk1.utils.common import seed_everything, sha256_file


def build_folds(splits, keys, repeat, seed, scaffolds=None):
    if repeat == 0:
        return B.folds_from_splits(splits, keys)
    from tnk1.data.splits import nested_scaffold_cv
    cv = nested_scaffold_cv(np.asarray(scaffolds), len(splits["cv"]),
                            len(splits["cv"][0]["inner"]), seed=seed + 1000 * repeat)
    out = []
    for f in cv:
        out.append(B.FoldSpec(
            f["outer"], np.asarray(f["train"]), np.asarray(f["test"]),
            [(np.asarray(i["train"]), np.asarray(i["val"])) for i in f["inner"]]))
    return out


def main(argv=None, *, baselines=False) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--version", default="v3")
    ap.add_argument("--models", default=None,
                    help="comma-separated registry names; default: every model tagged --tag")
    ap.add_argument("--tag", default=None, help="shortlist tag (core|slow|probe|control)")
    ap.add_argument("--rep", default=None,
                    help="override every model's representation (for a representation sweep)")
    ap.add_argument("--repeats", type=int, default=1,
                    help="Repeat 0 uses the frozen folds. Additional repeats vary scaffold assignment.")
    ap.add_argument("--incumbent", default="rf_fp" if baselines else "rf",
                    help="the single model every challenger is tested against")
    ap.add_argument("--inner-metric", default="rmse", choices=["rmse", "mae", "spearman"])
    ap.add_argument("--no-tune", action="store_true", help="skip the inner-fold search")
    ap.add_argument("--scaler", default="robust", choices=["robust", "cdf"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None, help="Output path stem, without extension")
    ap.add_argument("--list", action="store_true", help="print the registry and exit")
    a = ap.parse_args(argv)

    if a.list:
        print(f"{'model':24} {'family':10} {'rep':20} {'std':5} {'cost':>5}  tags / status")
        for n, s in sorted(Z.REGISTRY.items()):
            st = Z.available([n])[n]
            print(f"{n:24} {s.family:10} {s.rep:20} {str(s.gives_std):5} {s.cost:5.1f}  "
                  f"{','.join(s.tags)}  [{st}]")
        print(f"\nrepresentations ({len(FZ.REGISTRY)}):")
        for n, st in FZ.available().items():
            print(f"  {n:22} {FZ.REGISTRY[n].kind:8} {st}")
        return 0

    if a.repeats < 1:
        ap.error("--repeats must be positive")
    if a.models and a.tag:
        ap.error("Choose either --models or --tag")
    ctx = Ctx(a.config, a.version, "cpu")
    stem = Path(a.out) if a.out else ctx.runs / ("stage2_baselines" if baselines else "stage2b_zoo")
    stem.parent.mkdir(parents=True, exist_ok=True)
    summary_path = f"{stem}.csv" if baselines else f"{stem}_summary.csv"
    sha, splits = ctx.sha, ctx.splits
    t = ctx.tnk1_rows(ctx.dev_keys, censored=False).reset_index(drop=True)
    y = t.pact.values.astype(float)
    keys = t.inchikey_block1.values
    smiles = list(t.smiles)
    print(f"[zoo] TNK1 exact rows {len(t)} | unique compounds {len(set(keys))} | "
          f"dataset {sha[:12]}")

    # ---- which models ----------------------------------------------------------------
    if a.models is not None:
        names = [m.strip() for m in a.models.split(",") if m.strip()]
    elif baselines and not a.tag:
        names = list(BASELINE_MODELS)
    else:
        names = list(Z.REGISTRY) if a.tag == "all" else Z.shortlist(a.tag or "core", only_available=False)
    if not names or len(names) != len(set(names)) or set(names) - Z.REGISTRY.keys():
        ap.error("Select distinct registered models. See --list.")
    avail = Z.available(names)
    runnable = [n for n in names if avail[n] == "ok"]
    skipped = {n: avail[n] for n in names if avail[n] != "ok"}
    if skipped and (a.tag == "all" or a.models):
        raise SystemExit(f"Requested models require missing dependencies: {skipped}")
    if skipped:
        print(f"[zoo] SKIPPING {len(skipped)} model(s) for missing dependencies:")
        for n, why in skipped.items():
            print(f"         {n:22} {why}")
    if not runnable:
        raise SystemExit("[zoo] no runnable model selected; `--list` shows availability")
    print(f"[zoo] {len(runnable)} model(s): {', '.join(runnable)}")

    # ---- featurise once, cache ------------------------------------------------------
    cache: dict[str, tuple] = {}

    def X_of(name):
        rep = a.rep or Z.REGISTRY[name].rep
        if rep not in cache:
            t0 = time.time()
            X, ok = FZ.featurize(rep, smiles)
            if not ok.all():
                raise SystemExit(
                    f"[zoo] representation {rep!r} failed on {int((~ok).sum())} of "
                    f"{len(ok)} TNK1 SMILES. These rows are in the FROZEN table, so this "
                    f"is a standardisation bug upstream, not a bad input -- fix Stage 1 "
                    f"rather than dropping them here.")
            cache[rep] = (X, FZ.dense_columns(rep))
            print(f"[zoo]   featurised {rep:22} -> {X.shape} in {time.time() - t0:.1f}s")
        return cache[rep]

    # ---- the sweep -------------------------------------------------------------------
    all_rows, oof_by_model = [], {}
    expected = 0
    for rep_i in range(a.repeats):
        folds = build_folds(splits, keys, rep_i, a.seed, t.scaffold.values)
        B.validate_folds(folds, len(t), t.scaffold.values, require_complete=True)
        expected += len(folds)
        tag = f"repeat {rep_i + 1}/{a.repeats}"
        print(f"\n[zoo] === {tag}: {len(folds)} outer folds "
              f"({[len(f.test) for f in folds]} test rows) ===")
        seed_everything(a.seed + rep_i)
        rows, oofs = B.run_sweep(
            runnable, X_of, y, folds, seed=a.seed + rep_i,
            tune=not a.no_tune, inner_metric=a.inner_metric, scaler=a.scaler,
            log=lambda s: print(f"[zoo]   {s}"))
        for r in rows:
            r["repeat"] = rep_i
        all_rows.extend(rows)
        if rep_i == 0:
            oof_by_model = oofs

    F = pd.DataFrame(all_rows)
    F.to_csv(f"{stem}_folds.csv", index=False)
    ok = F[F.get("status") == "ok"].copy()
    counts = ok.groupby("model").size()
    incomplete = [n for n in runnable if counts.get(n, 0) != expected]
    ok = ok[~ok.model.isin(incomplete)]
    if ok.empty:
        raise SystemExit("[zoo] no model completed every fold. Inspect "
                         f"{stem}_folds.csv")

    # ---- summary ---------------------------------------------------------------------
    metrics = [c for c in ("rmse", "mae", "spearman", "pearson", "nll", "cnll", "ece",
                           "mis_area", "cov90", "sharpness", "err_unc_rho", "sigma_scale")
               if c in ok.columns]
    g = ok.groupby("model")
    S = g[metrics].agg(["mean", "std"])
    S.columns = [f"{m}_{s}" for m, s in S.columns]
    S["n_folds"] = g.size()
    S["seconds_total"] = g["seconds"].sum() if "seconds" in ok.columns else np.nan
    S["evaluation"] = "development_nested_scaffold_cv"
    S = S.sort_values("rmse_mean")

    print("\n[zoo] === per-fold mean over "
          f"{ok.repeat.nunique()} repeat(s) x {ok.fold.nunique()} folds ===")
    show = [c for c in ("rmse_mean", "spearman_mean", "err_unc_rho_mean", "cnll_mean",
                        "mis_area_mean", "n_folds") if c in S.columns]
    print(S[show].round(3).to_string())

    # ---- paired tests against ONE incumbent -----------------------------------------
    verdict = {"dataset_sha256": sha, "version": a.version, "n_rows": int(len(t)),
               "n_compounds": int(len(set(keys))), "repeats": int(a.repeats),
               "incumbent": a.incumbent, "inner_metric": a.inner_metric,
               "tuned": not a.no_tune, "scaler": a.scaler,
               "models_requested": names, "models_run": list(S.index), "incomplete": incomplete,
               "split_sha256": hashlib.sha256((ctx.proc / f"splits_{a.version}.json").read_bytes()).hexdigest(),
               "seed": a.seed, "evaluation": "development_nested_scaffold_cv",
               "target": "pooled exact TNK1 pActivity", "representation_override": a.rep,
               "primary_metric": "rmse", "final_test_used": False,
               "inference_note": "Approximate paired tests. Repeats reuse development compounds.",
               "models_skipped": skipped, "comparisons": {}}

    if a.incumbent in set(ok.model):
        inc = ok[ok.model == a.incumbent].set_index(["repeat", "fold"]).sort_index()
        for name in sorted(set(ok.model) - {a.incumbent}):
            ch = ok[ok.model == name].set_index(["repeat", "fold"]).sort_index()
            comparisons = {}
            for metric in ("rmse", "spearman"):
                d = (inc[metric] - ch[metric]).values * (1 if metric == "rmse" else -1)
                if len(d) >= 3 and np.isfinite(d).all():
                    comparisons[metric] = corrected_resampled_ttest(
                        d, np.zeros_like(d), n_train=inc.train_n.sum(), n_test=inc.n.sum())
                    comparisons[metric]["fold_wins"] = int((d > 0).sum())
            verdict["comparisons"][name] = comparisons
        for metric in ("rmse", "spearman"):
            valid = {n: c[metric] for n, c in verdict["comparisons"].items() if metric in c}
            adjust_comparisons(valid.values())
            winners = [n for n, c in valid.items() if c["p_holm"] is not None
                       and c["p_holm"] < .05 and c["mean_diff"] > 0]
            verdict[f"beats_incumbent_holm_{metric}"] = winners
            if metric == "spearman":
                verdict["beats_incumbent_holm"] = winners

    if oof_by_model:
        recs = []
        for name in S.index:
            o = oof_by_model[name]
            for i in np.where(o["filled"])[0]:
                recs.append({"model": name, "row": int(i), "key": keys[i],
                             "fold": int(o["fold"][i]), "assay": t.standard_type.iloc[i], "y": float(y[i]),
                             "mu": float(o["mu"][i]),
                             "sigma": (float(o["sigma"][i])
                                       if np.isfinite(o["sigma"][i]) else np.nan)})
        pd.DataFrame(recs).to_csv(f"{stem}_oof.csv", index=False)
        verdict["oof_sha256"] = sha256_file(f"{stem}_oof.csv")

    verdict["best_by_rmse"] = S.index[0]
    verdict["best_rmse"] = float(S.rmse_mean.iloc[0])
    rho = S.spearman_mean.dropna()
    verdict["best_by_spearman"] = rho.idxmax() if len(rho) else None
    verdict["best_spearman"] = float(rho.max()) if len(rho) else None
    verdict["summary"] = json.loads(S[show].to_json(orient="index"))
    S.to_csv(summary_path)
    Path(f"{stem}.json").write_text(json.dumps(verdict, indent=2, allow_nan=False))
    print(f"[zoo] Lowest mean development RMSE: {S.index[0]} ({S.rmse_mean.iloc[0]:.3f})")
    print(f"[zoo] wrote {summary_path}, {stem}_folds.csv, {stem}_oof.csv and {stem}.json")
    if incomplete:
        print(f"[zoo] Incomplete models excluded from ranking: {incomplete}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
