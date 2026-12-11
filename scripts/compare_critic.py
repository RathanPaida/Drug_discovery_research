"""Compare the shared Stage 2 and Stage 4 predictions on the same development rows."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.run_stage4_uq import read_oof
from tnk1.context import Ctx
from tnk1.evaluation.stats import adjust_comparisons, corrected_resampled_ttest
from tnk1.uq.metrics import full_report
from tnk1.utils.common import sha256_file


def paired_rows(base, neural):
    # A key may have more than one assay. Joining on key alone multiplies errors.
    columns = ["row", "fold", "key", "assay"]
    result = neural[columns + ["y", "mu"]].merge(
        base[columns + ["y", "mu"]], on=columns, how="outer", validate="one_to_one",
        suffixes=("_ensemble", "_baseline"), indicator=True)
    values = result[["y_ensemble", "y_baseline", "mu_ensemble", "mu_baseline"]].to_numpy()
    if (result.empty or not result._merge.eq("both").all() or not np.isfinite(values).all()
            or not np.allclose(result.y_ensemble, result.y_baseline, rtol=0, atol=1e-7)):
        raise ValueError("Unpaired development predictions or incompatible labels")
    return result.drop(columns=["_merge", "y_baseline"]).rename(columns={"y_ensemble": "y"})


def load_baselines(ctx):
    path = ctx.runs / "stage2_baselines_oof.csv"
    meta = json.loads((ctx.runs / "stage2_baselines.json").read_text())
    if (meta["dataset_sha256"] != ctx.sha or meta["version"] != ctx.version
            or meta["split_sha256"] != sha256_file(ctx.proc / f"splits_{ctx.version}.json")
            or meta["oof_sha256"] != sha256_file(path) or meta["incomplete"]):
        raise ValueError("Stale or incomplete baseline predictions. Rerun baselines.")
    base = pd.read_csv(path, dtype={"key": str}, keep_default_na=False)
    if set(base.model) != set(meta["models_run"]):
        raise ValueError("Baseline library differs from its report")
    return base, meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config")
    ap.add_argument("--version", default="v3")
    ap.add_argument("--oof", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    ctx = Ctx(a.config, a.version, "cpu")
    stem = a.out or ctx.runs / "critic_comparison"
    stem.parent.mkdir(exist_ok=True, parents=True)
    neural = read_oof(ctx, a.oof or ctx.runs / "stage4_oof_predictions.csv")
    base, meta = load_baselines(ctx)
    rows, paired = [], []
    for fold, part in neural.groupby("fold"):
        rows.append({"fold": fold, "model": "DeepEnsemble", **full_report(part.y, part.mu)})
    for name, group in base.groupby("model"):
        frame = paired_rows(group, neural)
        paired.append(frame.assign(model=name))
        for fold, part in frame.groupby("fold"):
            rows.append({"fold": fold, "model": name, **full_report(part.y, part.mu_baseline)})
    report = pd.DataFrame(rows)
    report.to_csv(f"{stem}.csv", index=False)
    pd.concat(paired, ignore_index=True).to_csv(f"{stem}_per_row.csv", index=False)
    summary = report.groupby("model")[["rmse", "mae", "spearman", "pearson"]].mean().sort_values("rmse")
    verdict = {"dataset_sha256": ctx.sha, "version": a.version, "n_folds": len(ctx.splits["cv"]),
               "best_model_by_rmse": summary.index[0], "comparisons": {},
               "interpretation": "Frozen development folds only. Positive differences favour the ensemble."}
    rho = summary.spearman.dropna()
    verdict["best_model_by_spearman"] = rho.idxmax() if len(rho) else None
    for metric, direction in (("rmse", 1), ("spearman", -1)):
        values = report.pivot(index="fold", columns="model", values=metric)
        tests = {}
        for name in meta["models_run"]:
            diff = direction * (values[name] - values["DeepEnsemble"]).values
            if len(diff) >= 3 and np.isfinite(diff).all():
                tests[name] = corrected_resampled_ttest(diff, np.zeros_like(diff),
                                                        n_train=len(diff) - 1, n_test=1)
        adjust_comparisons(tests.values())
        for name, result in tests.items():
            verdict["comparisons"].setdefault(name, {})[metric] = result
    Path(f"{stem}.json").write_text(json.dumps(verdict, indent=2, allow_nan=False))
    print(summary.round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
