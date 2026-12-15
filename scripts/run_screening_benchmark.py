"""Compare prespecified rankers on existing development predictions without fitting models."""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.compare_critic import load_baselines, paired_rows
from scripts.run_stage4_uq import read_oof
from tnk1.context import Ctx
from tnk1.evaluation import retrieval
from tnk1.utils.common import sha256_file, write_json_atomic


def benchmark(ctx):
    split = sha256_file(ctx.proc / f"splits_{ctx.version}.json")
    neural_path = ctx.runs / "stage4_oof_predictions.csv"
    neural = read_oof(ctx, neural_path)
    base, base_meta = load_baselines(ctx)
    path = ctx.runs / "stage4b_stack_oof.csv"
    meta = json.loads((ctx.runs / "stage4b_stack.json").read_text())
    if (meta.get("dataset_sha256") != ctx.sha or meta.get("version") != ctx.version
            or meta.get("split_sha256") != split or meta.get("oof_sha256") != sha256_file(path)
            or meta.get("final_test_used") is not False or base_meta.get("final_test_used") is not False):
        raise ValueError("Stale or unverified development predictions. Rebuild baselines and stack.")
    stack = pd.read_csv(path, dtype={"key": str}, keep_default_na=False)
    rows = neural[["row", "key", "fold", "smiles", "scaffold", "assay", "y"]].copy()
    if ctx.tnk1 in ctx.cfg["offtarget_panel"]:
        raise ValueError("TNK1 cannot be its own off-target")
    if set(rows.key) & ctx.test_keys or not set(rows.key).issubset(ctx.dev_keys):
        raise ValueError("Non-development rows in screening benchmark")
    rows["train_similarity"] = retrieval.training_similarity(rows)
    rows["DeepEnsemble"] = neural.mu
    comparisons = {name: base[base.model == name] for name in ("rf_fp", "knn_tanimoto")}
    comparisons["nested_selection"] = stack.rename(columns={"stacked": "mu"})
    for name, predictions in comparisons.items():
        aligned = paired_rows(predictions, neural).set_index("row")
        rows[name] = aligned.mu_baseline.reindex(rows.row).to_numpy()
    models = ["DeepEnsemble", *comparisons]
    report = {
        "version": ctx.version, "dataset_sha256": ctx.sha, "split_sha256": split,
        "prediction_sha256": {"baseline": base_meta["oof_sha256"], "ensemble": sha256_file(neural_path),
                              "nested_selection": meta["oof_sha256"]},
        "evaluation": "Retrospective development scaffold CV, exact endpoints only",
        "final_test_used": False,
        "diagnostic_only": bool(getattr(ctx, "subsampled", False)
                                or ctx.cfg["data"].get("allow_transductive_ssl", False)),
        "primary": "IC50 distant, rf_fp versus DeepEnsemble. Kd measures binding.",
        "active_pactivity_strictly_above": retrieval.ACTIVE_ABOVE,
        "max_similarity_strictly_below": retrieval.DISTANT_BELOW,
        "reference": "Morgan radius 2, 2048 bits, exact TNK1 rows in other development folds",
        "budget_per_fold": retrieval.BUDGET,
        "aggregation": "Fractional cutoff ties. Skip folds of size <= budget. Sum hits / sum random hits.",
        "assay_counts": {str(k): int(n) for k, n in rows.assay.value_counts().items()},
        "offtarget_coverage": retrieval.panel_coverage(
            rows, ctx.df, ctx.cfg["offtarget_panel"], ctx.cfg["al"]["exploit_min_sel"]),
        "results": retrieval.summarize(rows, models),
    }
    json.dumps(report, allow_nan=False)  # Reject invalid values before publishing either file.
    out = ctx.runs / "screening_benchmark_rows.csv"
    rows.to_csv(out, index=False)
    report["rows_sha256"] = sha256_file(out)
    write_json_atomic(ctx.runs / "screening_benchmark.json", report)
    print(json.dumps(report["results"], indent=2, allow_nan=False))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--version", default="v3")
    ap.add_argument("--config")
    a = ap.parse_args(argv)
    benchmark(Ctx(a.config, a.version, "cpu"))


if __name__ == "__main__":
    main()
