"""Pool validated prospective returns and report slice-specific hit rates and exact intervals.
The family of Fisher comparisons includes both concentration thresholds. By default
read cycle_*/results.csv under the configured runs directory.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tnk1.evaluation.stats import hit_rate_table, fisher_slice_comparison, holm  # noqa: E402
from tnk1.active_learning.ingest import attach_contract, count_hits, validate_returns
from tnk1.utils.common import load_config, write_json_atomic  # noqa: E402

# A wet-lab return must carry these to be interpretable at all.
REQUIRED_COLUMNS = ("compound_id", "pact", "censored", "purity_pct")

# (label, pActivity threshold). pAct 6.0 == 1 uM, 7.0 == 100 nM.
THRESHOLDS = (("IC50<1uM", 6.0), ("IC50<100nM", 7.0))


def load_cycle_results(runs: Path, censor_tau=5.0, *, allow_unverified=False) -> tuple[pd.DataFrame, list[str]]:
    """Concatenate every `cycle_*/results.csv`, tagging each row with its cycle."""
    paths = sorted(runs.glob("cycle_*/results.csv"))
    frames, used = [], []
    for p in paths:
        df = pd.read_csv(p)
        if df.empty:
            raise ValueError(f"No measurements in return file {p}")
        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            # Fail closed on a malformed return rather than averaging a wrong column away.
            raise ValueError(
                f"{p} is missing required column(s) {missing}; "
                f"found {sorted(df.columns)[:12]}..."
            )
        if (p.parent / "contract_to_team_b.csv").is_file():
            if not (p.parent / "contract_manifest.json").is_file() and not allow_unverified:
                raise ValueError(f"{p} has no contract manifest. Use --allow-unverified for historical analysis only.")
            df = attach_contract(df, p.parent, int(p.parent.name.split("_")[-1]), censor_tau=censor_tau)
        elif (p.parent / "contract_manifest.json").exists():
            raise ValueError(f"{p} has a contract manifest but the frozen contract is missing")
        elif allow_unverified:
            print(f"Warning: {p} has no frozen contract. Using supplied slice labels.")
        else:
            raise ValueError(f"{p} has no frozen contract. Use --allow-unverified for historical analysis only.")
        df = validate_returns(df, censor_tau)
        frames.append(df.assign(cycle=p.parent.name.split("cycle_")[-1]))
        used.append(str(p))
    if not frames:
        return pd.DataFrame(columns=[*REQUIRED_COLUMNS, "cycle"]), used
    combined = pd.concat(frames, ignore_index=True)
    if combined.compound_id.duplicated().any():
        raise ValueError("Duplicate returned compound ID across cycles")
    if "inchikey" in combined:
        study = combined.loc[combined.batch_slice.ne("REF_STD"), "inchikey"].dropna()
        if study.str[:14].duplicated().any():
            raise ValueError("Repeated candidate structures across cycles. Pooled tests require distinct compounds.")
    return combined, used


def hit_rates(R: pd.DataFrame, *, comparisons=True) -> dict:
    R = validate_returns(R)
    out, tests = {}, []
    for name, threshold in THRESHOLDS:
        groups = dict(list(R.groupby("batch_slice", observed=True)))
        counts = {key: count_hits(g, threshold) for key, g in groups.items()}
        table = hit_rate_table(counts)
        for key, (_, n) in counts.items():
            table[key]["unresolved"] = len(groups[key]) - n
            if not n:
                table[key].update(rate=None, ci95=None)
        if not comparisons:
            out[name] = table
            continue
        table["fisher_p_holm"] = {}
        if counts.get("CONTROL", (0, 0))[1]:
            for arm in ("EXPLOIT", "EXPLORE"):
                if counts.get(arm, (0, 0))[1]:
                    p = fisher_slice_comparison(counts[arm], counts["CONTROL"])
                    tests.append((name, f"{arm}_vs_CONTROL", p))
        else:
            table["fisher_note"] = "No evaluable CONTROL returns"
        out[name] = table
    adjusted = holm([item[2] for item in tests])
    for (name, comparison, _), p in zip(tests, adjusted):
        out[name]["fisher_p_holm"][comparison] = p
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--min-purity", type=float, default=95.0,
                    help="drop returns below this purity%% (default 95)")
    ap.add_argument("--allow-unverified", action="store_true", help="Include legacy returns without a contract")
    ap.add_argument("--out", default=None,
                    help="default: <runs>/stage9_hit_rates.csv")
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    runs = Path(cfg["paths"]["runs"])          # absolute: load_config resolved it
    out_csv = Path(a.out) if a.out else runs / "stage9_hit_rates.csv"

    if not 0 <= a.min_purity <= 100 or out_csv.suffix.lower() != ".csv":
        ap.error("Expected purity in [0,100] and a CSV output path")
    tau = cfg.get("data", {}).get("censor_tau", 5.0)
    R, used = load_cycle_results(runs, tau, allow_unverified=a.allow_unverified)
    protected = {Path(p).resolve() for p in used}
    for directory in runs.glob("cycle_*"):
        protected.update((directory / name).resolve() for name in
                         ("contract_to_team_b.csv", "contract_novel_team_b.csv", "contract_manifest.json", "results.csv"))
    if out_csv.resolve() in protected or out_csv.with_suffix(".json").resolve() in protected:
        ap.error("The report cannot replace an input file")
    if R.empty:
        if out_csv.exists() or out_csv.with_suffix(".json").exists():
            print(f"Warning: no current results. Existing report {out_csv} was not refreshed.")
        print(f"Stage 9: no wet-lab returns found under {runs}/cycle_*/results.csv")
        print("         This is expected until Team B reports. Nothing to compute.")
        print("         A return needs columns: " + ", ".join(REQUIRED_COLUMNS))
        return 0

    n_before = len(R)
    R = R[R.purity_pct >= a.min_purity]
    print(f"Stage 9: {n_before} returned compounds from {len(used)} cycle file(s); "
          f"{len(R)} pass purity >= {a.min_purity}%")
    if R.empty:
        print(f"         No compound met the purity bar; refusing to report a hit rate.")
        return 1

    res = hit_rates(R)
    print(json.dumps(res, indent=2, default=float))

    table = pd.DataFrame({
        label: {
            s: (f"{v['hits']}/{v['n']} ({v['ci95'][0]:.2f}-{v['ci95'][1]:.2f})"
                if v["n"] else "No resolved measurements")
            for s, v in d.items() if s not in ("fisher_p_holm", "fisher_note")
        }
        for label, d in res.items()
    })
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_csv)
    write_json_atomic(out_csv.with_suffix(".json"),
                      {"sources": used, "censor_tau": tau,
                       "sources_without_contract": [p for p in used if not (Path(p).parent / "contract_to_team_b.csv").is_file()],
                       "sources_without_manifest": [p for p in used if not (Path(p).parent / "contract_manifest.json").is_file()],
                       "min_purity": a.min_purity, "n_analysed": len(R),
                       "n_excluded_purity": n_before - len(R), "results": res,
                       "by_cycle": {str(c): hit_rates(group, comparisons=False) for c, group in R.groupby("cycle")},
                       "interpretation": "Pooled comparisons are exploratory and may reflect cycle differences.",
                       "holm_family": "All pooled arm vs control tests across both thresholds"})
    print(f"\nwrote {out_csv}\nwrote {out_csv.with_suffix('.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
