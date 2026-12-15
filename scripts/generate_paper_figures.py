#!/usr/bin/env python3
"""
Publication-Quality Figure Generator for IEEE Transactions Research Paper:
"Pharmacological Reinforcement Learning and Conformal Active Learning for
 De Novo Kinase Inhibitor Design: Multi-Objective Prioritization of Novel TNK1 Candidates"

Generates 7 high-resolution figures (300 DPI PNG & PDF):
  - fig1_pipeline_architecture.png & .pdf
  - fig2_benchmarks_and_conformal.png & .pdf
  - fig3_rl_generative_distributions.png & .pdf
  - fig4_selectivity_admet_radars.png & .pdf
  - fig5_docking_and_divergence.png & .pdf
  - fig6_lead_molecules_grid.png
  - fig7_novelty_tanimoto_audit.png & .pdf
"""
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches


# Global publication styling
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.titlesize'] = 11
plt.rcParams['axes.labelsize'] = 10
plt.rcParams['figure.titlesize'] = 12
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['savefig.bbox'] = 'tight'

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = REPO_ROOT / "runs"
CYCLE_DIR = RUNS_DIR / "cycle_01"
OUT_DIR = REPO_ROOT / "paper" / "figures"
sys.path.insert(0, str(REPO_ROOT))
from tnk1.utils.common import sha256_file
from tnk1.utils.validation import flags, numbers, require_columns

# ------------------------------------------------------------------------------
# FIGURE 1: Pipeline Architecture Diagram
# ------------------------------------------------------------------------------
def generate_fig1():
    print("[1/7] Generating Fig 1: Pipeline Architecture Flowchart...")
    fig, ax = plt.subplots(figsize=(12, 6.8))
    ax.axis('off')

    c_blue = '#2b5c8f'
    c_teal = '#178a87'
    c_green = '#2e8b57'
    c_orange = '#d97724'
    c_red = '#b22222'
    c_purple = '#6a3d9a'
    c_box = '#f8f9fa'

    def draw_box(x, y, w, h, title, bullets, color):
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.08",
                                      facecolor=c_box, edgecolor=color, linewidth=2.0)
        ax.add_patch(rect)
        t_rect = patches.FancyBboxPatch((x, y + h - 0.28), w, 0.28, boxstyle="round,pad=0.02,rounding_size=0.04",
                                        facecolor=color, edgecolor=color, linewidth=1.0)
        ax.add_patch(t_rect)
        ax.text(x + w / 2, y + h - 0.14, title, ha='center', va='center',
                fontsize=9.5, fontweight='bold', color='white')
        y_text = y + h - 0.42
        for b in bullets:
            ax.text(x + 0.08, y_text, b, ha='left', va='top', fontsize=8.0, color='#2c3e50')
            y_text -= 0.18

    def draw_arrow(x1, y1, x2, y2, label=""):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(facecolor='#34495e', edgecolor='#34495e', width=1.5, headwidth=7, shrink=0.05))
        if label:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.06, label, ha='center', va='bottom',
                    fontsize=7.5, fontweight='bold', color='#2c3e50')

    # Column 1
    draw_box(0.05, 3.4, 2.7, 2.0, "Data curation",
             ["• Activity and assay checks", "• Standardized structures",
              "• Replicate aggregation", "• Frozen scaffold splits"], c_blue)
    draw_box(0.05, 0.6, 2.7, 2.3, "Molecular representations",
             ["• Morgan fingerprints", "• Molecular descriptors",
              "• Molecular graphs", "• Kinase representations"], c_teal)
    draw_box(3.2, 3.4, 2.8, 2.0, "Model development",
             ["• Development folds", "• Model comparisons",
              "• Transfer experiments", "• Held-out evaluation"], c_green)
    draw_box(3.2, 0.6, 2.8, 2.3, "Prediction uncertainty",
             ["• Uncertainty decomposition", "• Conformal intervals",
              "• Coverage diagnostics", "• Applicability checks"], c_purple)
    draw_box(6.4, 3.4, 2.8, 2.0, "Candidate scoring",
             ["• Predicted TNK1 activity", "• Off-target margins",
              "• Predicted ADMET endpoints", "• Chemical filters"], c_orange)
    draw_box(6.4, 0.6, 2.8, 2.3, "Candidate generation",
             ["• Policy sampling", "• Structure standardization",
              "• Duplicate removal", "• Measured-compound exclusion"], c_red)
    draw_box(9.6, 3.4, 2.2, 2.0, "Screening",
             ["• Independent checks", "• Pareto ranking", "• Route evidence",
              "• Registry checks", "• Matched docking"], c_blue)
    draw_box(9.6, 0.6, 2.2, 2.3, "Prospective evaluation",
             ["• Frozen predictions", "• Returned measurements",
              "• Purity and censoring", "• Hit rates by group"], c_green)

    draw_arrow(2.75, 4.4, 3.2, 4.4, "Features")
    draw_arrow(2.75, 1.7, 3.2, 1.7, "Embeddings")
    draw_arrow(1.4, 3.4, 1.4, 2.9)
    draw_arrow(4.6, 3.4, 4.6, 2.9)
    draw_arrow(6.0, 4.4, 6.4, 4.4, "Checkpoints")
    draw_arrow(6.0, 1.7, 6.4, 1.7, "UQ Bounds")
    draw_arrow(7.8, 3.4, 7.8, 2.9, "Reward")
    draw_arrow(9.2, 2.55, 9.6, 3.75)
    draw_arrow(10.7, 3.4, 10.7, 2.9)

    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 5.8)
    fig.suptitle("Closed-Loop Pharmacological Reinforcement Learning & Conformal Active Learning Architecture",
                 fontsize=13, fontweight='bold', y=0.98)
    
    fig.savefig(OUT_DIR / "fig1_pipeline_architecture.png", dpi=300)
    fig.savefig(OUT_DIR / "fig1_pipeline_architecture.pdf")
    plt.close(fig)
    print("  [OK] Saved fig1_pipeline_architecture.png & .pdf")

# ------------------------------------------------------------------------------
# FIGURE 2: Retrospective Benchmarks & Conformal Calibration
# ------------------------------------------------------------------------------
def generate_fig2():
    print("[2/7] Generating Fig 2: Retrospective Benchmarks & Conformal Curves...")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))

    # Missing measurements must never be replaced with invented curves or scores.
    def unavailable(ax, title, message):
        ax.set_title(title)
        ax.text(.5, .5, message, ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()

    stage2_file = RUNS_DIR / "stage2_baselines.csv"
    if stage2_file.exists():
        df = pd.read_csv(stage2_file).sort_values("rmse_mean")
        for key in ("rmse_mean", "mae_mean"):
            df[key] = numbers(df[key], low=0)
        labels = np.arange(len(df))
        axes[0].barh(labels - .18, df.rmse_mean, .36, label="RMSE", color="#2b5c8f")
        axes[0].barh(labels + .18, df.mae_mean, .36, label="MAE", color="#d97724")
        axes[0].set_yticks(labels, df.model, fontsize=8)
        axes[0].invert_yaxis()
        axes[0].set_xlabel("Error in pActivity units")
        nested = "evaluation" in df and df.evaluation.eq("development_nested_scaffold_cv").all()
        axes[0].set_title("(A) TNK1 development CV" if nested else "(A) Historical TNK1 errors")
        axes[0].legend()
    else:
        unavailable(axes[0], "(A) TNK1 baseline errors", "No baseline results available")

    source = RUNS_DIR / "stage4_oof_predictions.csv"
    stamp = source.with_suffix(".json")
    if source.is_file() and stamp.is_file() and json.loads(stamp.read_text())["sha256"] != sha256_file(source):
        raise ValueError("Changed OOF prediction table")
    rows = pd.read_csv(source) if source.exists() else pd.DataFrame()
    if not rows.empty and {"y", "mu", "sigma_tot"}.issubset(rows):
        from scipy.stats import norm
        for key in ("y", "mu", "sigma_tot"):
            rows[key] = numbers(rows[key], low=0 if key == "sigma_tot" else None)
        levels = np.arange(.1, 1., .05)
        z = np.abs(rows.y.to_numpy() - rows.mu.to_numpy()) / np.maximum(rows.sigma_tot.to_numpy(), 1e-9)
        axes[1].plot(levels, [(z <= norm.ppf((1 + level) / 2)).mean() for level in levels], "o-")
        axes[1].plot([0, 1], [0, 1], "--", color="grey")
        axes[1].set(xlabel="Nominal coverage", ylabel="Observed coverage",
                    title="(B) Raw ensemble OOF intervals")
    else:
        unavailable(axes[1], "(B) OOF coverage", "No OOF results available")
    if not rows.empty and {"sigma_epi", "sigma_ale"}.issubset(rows):
        axes[2].scatter(numbers(rows.sigma_epi, low=0), numbers(rows.sigma_ale, low=0), s=14, alpha=.7)
        axes[2].set(xlabel="Between-member SD", ylabel="Within-member SD",
                    title="(C) OOF uncertainty by observation")
    else:
        unavailable(axes[2], "(C) OOF uncertainty", "No recorded uncertainty components")

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig2_benchmarks_and_conformal.png", dpi=300)
    fig.savefig(OUT_DIR / "fig2_benchmarks_and_conformal.pdf")
    plt.close(fig)
    print("  [OK] Saved fig2_benchmarks_and_conformal.png & .pdf")

# ------------------------------------------------------------------------------
# FIGURE 3: Reinforcement Learning & Generative Distributions
# ------------------------------------------------------------------------------
def _save(fig, name):
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"{name}.{suffix}")
    plt.close(fig)


def _missing(ax, title):
    ax.set_title(title)
    ax.text(.5, .5, "No matching records available", ha="center", va="center", transform=ax.transAxes)
    ax.set_axis_off()


def _read(path):
    return pd.read_csv(path) if path.is_file() else pd.DataFrame()


def _contract():
    path = CYCLE_DIR / "contract_to_team_b.csv"
    stamp = CYCLE_DIR / "contract_manifest.json"
    if stamp.is_file():
        if not path.is_file() or sha256_file(path) != json.loads(stamp.read_text())["sha256"]:
            raise ValueError("Missing or changed frozen contract")
    elif not path.is_file():
        path = CYCLE_DIR / "contract_novel_team_b.csv"
    df = _read(path)
    if not df.empty:
        require_columns(df, ["compound_id", "canonical_smiles", "batch_slice"])
        if "cycle_id" in df and not df.cycle_id.eq(int(CYCLE_DIR.name.split("_")[-1])).all():
            raise ValueError("Contract belongs to a different cycle")
        if df[["compound_id", "canonical_smiles", "batch_slice"]].isna().any().any() or not df.compound_id.is_unique:
            raise ValueError("Invalid contract IDs")
    return df


def _matched(contract, table):
    if contract.empty or table.empty:
        return pd.DataFrame()
    keys = ["compound_id", "canonical_smiles"]
    require_columns(table, keys)
    if not table.compound_id.is_unique or table[keys].isna().any().any():
        raise ValueError("Missing or repeated result identities")
    aligned = contract[keys].merge(table, on=keys, how="left", validate="one_to_one", indicator=True)
    if len(table) != len(aligned) or not aligned["_merge"].eq("both").all():
        raise ValueError("Results do not match the contract for this cycle")
    return aligned.drop(columns="_merge")


def _metric(df, *fields):
    for field in fields:
        if field in df:
            return numbers(df[field]).to_numpy()
    return None


def generate_fig3():
    df = _read(CYCLE_DIR / "candidates_pre_docking.csv")
    if df.empty and CYCLE_DIR.name == "cycle_01" and not (CYCLE_DIR / "funnel.json").exists():
        df = _read(RUNS_DIR / "rl_novel_candidates_pharmacology.csv")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    reward = _metric(df, "R", "reward_rl_total", "reward_pharmacology")
    if reward is None or not len(reward):
        _missing(axes[0], "Candidate rewards")
    else:
        axes[0].hist(reward, bins=35, color="#2b5c8f")
        axes[0].set(xlabel="Recorded reward", ylabel="Compounds", title=f"Scored pool (n = {len(df):,})")
    pairs = [
        (("mu", "mu_tnk1", "predicted_pic50"), ("mu_sel", "pred_mu_sel"),
         "Predicted pActivity", "Selectivity margin", "Potency and selectivity"),
        (("sa_score", "sa"), ("qed_score", "qed"), "SA score", "QED", "Molecular properties"),
    ]
    for ax, (a, b, xlabel, ylabel, title) in zip(axes[1:], pairs):
        x, y = _metric(df, *a), _metric(df, *b)
        if x is None or y is None or df.empty:
            _missing(ax, title)
            continue
        ax.scatter(x, y, color="#178a87", alpha=.35, s=12)
        ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    _save(fig, "fig3_rl_generative_distributions")


def generate_fig4():
    # Display only exported endpoints. Keep the historical filename for the manuscript.
    df = _contract()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    sel = _metric(df, "pred_mu_sel", "mu_sel")
    if sel is None or df.empty:
        _missing(axes[0], "Predicted selectivity")
    else:
        axes[0].hist(sel, color="#2b5c8f")
        axes[0].axvline(0, color="#333333", ls="--")
        axes[0].set(title=f"Predicted selectivity (n = {len(df)})", xlabel="TNK1 margin", ylabel="Compounds")
    risks = {"hERG": "tox_herg_prob", "Ames": "tox_ames_prob",
             "CYP3A4": "cyp3a4_inhibition_prob", "CYP2D6": "cyp2d6_inhibition_prob"}
    present = {label: numbers(df[col], low=0, high=1) for label, col in risks.items() if col in df}
    if not present or df.empty:
        _missing(axes[1], "Predicted ADMET risks")
    else:
        axes[1].boxplot(list(present.values()))
        axes[1].set_xticks(range(1, len(present) + 1), list(present))
        axes[1].set(ylim=(0, 1), ylabel="Predicted probability", title="Predicted ADMET risks")
    _save(fig, "fig4_selectivity_admet_radars")


def generate_fig5():
    c = _contract()
    path = CYCLE_DIR / "docking_results_40_compounds.csv"
    summary = CYCLE_DIR / "docking_summary.json"
    meta = json.loads(summary.read_text()) if summary.is_file() else {}
    if meta.get("status") == "running":
        raise ValueError("Docking output is still being written")
    if "contract_sha256" in meta:
        source = CYCLE_DIR / "contract_to_team_b.csv"
        if not source.exists():
            source = CYCLE_DIR / "contract_novel_team_b.csv"
        if sha256_file(source) != meta["contract_sha256"]:
            raise ValueError("Docking was run against a different contract")
    d = _matched(c, _read(path))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    titles = ["Docking scores", "Nearest hinge atom", "Predicted activity and docking"]
    if not d.empty:
        require_columns(d, ["docking_success", "docking_affinity_kcal_mol"])
        ok = flags(d.docking_success)
        pred = _metric(c, "pred_mu_tnk1", "predicted_pic50")
        d = d.loc[ok].copy()
        d["batch_slice"] = c.batch_slice.to_numpy()[ok.to_numpy()]
        fig.suptitle(f"Successful docking jobs {len(d)}/{len(c)}" +
                     ("  ·  historical inputs without checksums" if "contract_sha256" not in meta else ""))
    if d.empty:
        for ax, title in zip(axes, titles):
            _missing(ax, title)
    else:
        scores = numbers(d.docking_affinity_kcal_mol)
        groups = list(scores.groupby(d.batch_slice))
        axes[0].boxplot([values.to_numpy() for _, values in groups])
        axes[0].set_xticks(range(1, len(groups) + 1), [name for name, _ in groups], rotation=25, fontsize=8)
        axes[0].set(title=titles[0], ylabel="Vina score (kcal/mol)")
        if "hinge_min_dist_A" in d:
            axes[1].hist(numbers(d.hinge_min_dist_A, low=0), color="#178a87")
            axes[1].set(title=titles[1], xlabel="Minimum heavy-atom distance (Å)", ylabel="Compounds")
        else:
            _missing(axes[1], titles[1])
        if pred is None:
            _missing(axes[2], titles[2])
        else:
            x = pred[ok.to_numpy()]
            axes[2].scatter(x, scores, color="#2b5c8f")
            axes[2].set(title=titles[2], xlabel="Predicted pActivity", ylabel="Vina score (kcal/mol)")
            if len(d) >= 3 and np.ptp(x) > 0 and np.ptp(scores.to_numpy()) > 0:
                from scipy.stats import pearsonr
                r, p = pearsonr(x, scores)
                axes[2].text(.04, .96, f"r = {r:.3f}, p = {p:.3g}", transform=axes[2].transAxes, va="top")
    _save(fig, "fig5_docking_and_divergence")


def generate_fig6():
    df = _contract()
    pred = _metric(df, "pred_mu_tnk1", "predicted_pic50")
    if df.empty or pred is None:
        fig, ax = plt.subplots(figsize=(7, 4))
        _missing(ax, "Predicted candidate structures")
        fig.savefig(OUT_DIR / "fig6_lead_molecules_grid.png")
        plt.close(fig)
        return
    from rdkit import Chem
    from rdkit.Chem import Draw
    top = df.assign(predicted=pred).nlargest(8, "predicted")
    mols = [Chem.MolFromSmiles(s) for s in top.canonical_smiles]
    if any(m is None for m in mols):
        raise ValueError("Invalid structure in the contract")
    legends = [f"{row.compound_id} ({row.batch_slice})\nPredicted pActivity {row.predicted:.2f}"
               for row in top.itertuples()]
    img = Draw.MolsToGridImage(mols, molsPerRow=4, subImgSize=(350, 300), legends=legends, useSVG=False)
    img.save(OUT_DIR / "fig6_lead_molecules_grid.png")


def generate_fig7():
    contract = _contract()
    df = _matched(contract, _read(CYCLE_DIR / "novelty_verification_results.csv"))
    if df.empty:
        df = _matched(contract, _read(CYCLE_DIR / "local_similarity_788k.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    similarity = "max_tanimoto_kinome788k"
    if similarity in df and df[similarity].notna().any():
        vals = numbers(df[similarity].dropna(), low=0, high=1)
        axes[0].hist(vals, bins=12, range=(0, 1), color="#2b5c8f")
        axes[0].axvline(vals.mean(), color="#178a87", label=f"Mean {vals.mean():.3f}")
        axes[0].axvline(.85, color="#b22222", ls="--", label=f"At least 0.85 ({int(vals.ge(.85).sum())})")
        axes[0].set(title=f"Kinome similarity ({len(vals)}/{len(df)} checked)", xlabel="Maximum Tanimoto", ylabel="Compounds")
        axes[0].legend()
    else:
        _missing(axes[0], "Kinome similarity")
    cols = {"PubChem": "in_pubchem", "UniChem": "in_unichem",
            "Local exact": "in_local_store_exact", "Connectivity": "in_local_store_skeleton"}
    if df.empty or not set(cols.values()).issubset(df.columns):
        _missing(axes[1], "Registry and local matches")
    else:
        matched, absent, missing = [], [], []
        for col in cols.values():
            values = df[col]
            if col.startswith("in_local") and "local_store_loaded" in df:
                values = values.where(flags(df.local_store_loaded))
            known = flags(values.dropna())
            matched.append(int(known.sum()))
            absent.append(int((~known).sum()))
            missing.append(len(df) - len(known))
        left = np.zeros(len(cols))
        for label, counts, color in (("Match", matched, "#b65335"), ("No match", absent, "#178a87"),
                                     ("Unchecked", missing, "#aaaeb5")):
            axes[1].barh(list(cols), counts, left=left, color=color, label=label)
            left += counts
        axes[1].set(title="Registry and local matches", xlabel="Compounds")
        axes[1].legend(loc="upper center", bbox_to_anchor=(.5, -.14), ncol=3, fontsize=8)
    _save(fig, "fig7_novelty_tanimoto_audit")


GENERATORS = {
    "fig1": generate_fig1, "fig2": generate_fig2, "fig3": generate_fig3,
    "fig4": generate_fig4, "fig5": generate_fig5, "fig6": generate_fig6,
    "fig7": generate_fig7,
}


def main(argv=None) -> int:
    """Regenerate the manuscript figures.

    This script had an `if __name__ == "__main__"` guard but NO argument parsing, so
    `python scripts/generate_paper_figures.py --help` ignored the flag and regenerated all
    seven figures, overwriting the committed `paper/figures/*.{png,pdf}` that
    `paper/tnk1_ai_discovery_ieee.tex` includes. Asking the script what it does rewrote the
    manuscript's figures. (It happened during this pass and had to be reverted from git.)

    Two of the three scripts that write published artifacts had the same shape --
    `dock_40_molecules_tnk1.py` and `dock_controls.py` were the others. All three now parse
    arguments and refuse to overwrite without `--force`.
    """
    global OUT_DIR, RUNS_DIR, CYCLE_DIR
    import argparse
    ap = argparse.ArgumentParser(
        description="Regenerate the 7 IEEE manuscript figures into paper/figures/.",
        epilog="Overwriting committed figures requires --force.")
    ap.add_argument("--only", nargs="*", choices=sorted(GENERATORS), default=None,
                    help="regenerate only these (default: all 7)")
    ap.add_argument("--runs", type=Path, default=REPO_ROOT / "runs")
    ap.add_argument("--cycle", type=int, default=1)
    ap.add_argument("--out", default=None,
                    help="output directory (default: paper/figures/)")
    ap.add_argument("--force", action="store_true",
                    help="overwrite existing figure files")
    a = ap.parse_args(argv)

    if a.cycle < 1 or not a.runs.is_dir():
        ap.error("Provide an existing runs directory and a positive cycle")
    RUNS_DIR = a.runs
    CYCLE_DIR = RUNS_DIR / f"cycle_{a.cycle:02d}"
    OUT_DIR = Path(a.out) if a.out else REPO_ROOT / "paper" / "figures"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    wanted = a.only or list(GENERATORS)
    existing = sorted(p.name for f in wanted for p in OUT_DIR.glob(f"{f}_*"))
    if existing and not a.force:
        print(f"Refusing to run: {len(existing)} figure file(s) already exist in")
        print(f"  {OUT_DIR}")
        print("These are committed and included by paper/tnk1_ai_discovery_ieee.tex.")
        print("Pass --force to regenerate, or --out <dir> to write elsewhere.")
        return 1

    for f in wanted:
        GENERATORS[f]()
    print(f"\n[SUCCESS] {len(wanted)} figure(s) written to {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
