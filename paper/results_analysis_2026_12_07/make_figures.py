"""Publication figures for the 2026-12-07 TNK1 manuscript.

Every value is read from results_master.py -- no number is typed twice.
Design rules applied: validated 3-slot categorical palette (#257de0/#f47230/#00b894,
all-pairs CVD dEE 12.6 / normal 23.0), secondary encoding (hatch + marker) so the
figures survive IEEE grayscale printing, direct value labels (the relief required by
the contrast check), recessive grid, single axis per panel, legend whenever >=2 series.
"""
import os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from results_master import M, _dock, _ctrl, _nov, _pool, _mrg, A

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)

S1, S2, S3 = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#d8d8d8"
COL1, COL2 = 3.5, 7.16          # IEEE single / double column width (inches)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": INK2, "axes.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.labelcolor": INK, "grid.color": GRID, "grid.linewidth": 0.5,
    "legend.frameon": False, "figure.dpi": 150, "savefig.dpi": 600,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "hatch.linewidth": 0.6,
})

def tidy(ax, xgrid=True):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x" if xgrid else "y", linestyle="-", alpha=0.9)
    if xgrid: ax.grid(axis="y", visible=False)
    else:     ax.grid(axis="x", visible=False)

def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"))
    plt.close(fig)
    print("  wrote", name)

# ---------------------------------------------------------------- Fig 1 critic
def fig1():
    v3 = dict((m, (r, e)) for m, r, e in M["critic"]["v3"]["rows"])
    v4 = dict((m, (r, e)) for m, r, e in M["critic"]["v4"]["rows"])
    models = ["RF", "XGB", "kNN", "DeepEnsemble"]
    lbl = ["RF", "XGB", "kNN", "Deep\nensemble"]
    y = np.arange(len(models)); h = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 1.95))
    for ax, idx, title, xlab in (
            (axes[0], 0, r"(a) Spearman $\rho$ (higher is better)", r"$\rho$"),
            (axes[1], 1, "(b) RMSE (lower is better)", "RMSE (log units)")):
        a = [v3[m][idx] for m in models]; b = [v4[m][idx] for m in models]
        ax.barh(y + h/2, a, h, color=S1, edgecolor="white", linewidth=0.8,
                label="v3 freeze (recomputed)")
        ax.barh(y - h/2, b, h, color=S2, edgecolor="white", linewidth=0.8,
                hatch="///", label="v4 freeze (reported)")
        for yy, v in zip(y + h/2, a):
            ax.text(v + 0.012, yy, f"{v:.3f}", va="center", ha="left", fontsize=6.3, color=INK)
        for yy, v in zip(y - h/2, b):
            ax.text(v + 0.012, yy, f"{v:.3f}", va="center", ha="left", fontsize=6.3, color=INK)
        ax.set_yticks(y); ax.set_yticklabels(lbl)
        ax.invert_yaxis(); ax.set_xlabel(xlab); ax.set_title(title, loc="left")
        ax.set_xlim(0, max(a + b) * 1.26); tidy(ax)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.10))
    fig.subplots_adjust(wspace=0.32)
    save(fig, "fig1_critic_comparison")

# ----------------------------------------------------------- Fig 2 uncertainty
def fig2():
    rows = [(n, v) for n, v, _ in M["uncertainty"]["err_sigma_rho"]["rows"]]
    rows.sort(key=lambda r: r[1])
    names = [r[0] for r in rows]; vals = [r[1] for r in rows]
    cols = [S1 if v > 0 else S2 for v in vals]
    hat  = ["" if v > 0 else "///" for v in vals]
    fig, ax = plt.subplots(figsize=(COL1, 2.25))
    y = np.arange(len(names))
    for yy, v, c, hh in zip(y, vals, cols, hat):
        ax.barh(yy, v, 0.68, color=c, edgecolor="white", linewidth=0.8, hatch=hh)
        ax.text(v + (0.012 if v >= 0 else -0.012), yy, f"{v:+.3f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=6.3, color=INK)
    ax.axvline(0, color=INK2, linewidth=0.7)
    ax.set_yticks(y); ax.set_yticklabels(names)
    ax.set_xlabel(r"Spearman $\rho$ between $|$error$|$ and predicted $\sigma$")
    ax.set_xlim(-0.40, 0.56); tidy(ax)
    ax.legend(handles=[Patch(facecolor=S1, edgecolor="white", label="informative"),
                       Patch(facecolor=S2, edgecolor="white", hatch="///",
                             label="uninformative / inverted")],
              loc="lower right")
    save(fig, "fig2_uncertainty_quality")

# ------------------------------------------------- Fig 3 transfer & finetuning
def fig3():
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.2))
    # (a) ablation ladder; A1 is the known-broken rung -> clipped with a marker
    ab = M["ablation"]["rows"]
    arms = [r[0] for r in ab]; rmse = [r[2] for r in ab]
    cap = 1.30
    shown = [min(v, cap) for v in rmse]
    ax = axes[0]; x = np.arange(len(arms))
    cols = [S2 if r[4] else S1 for r in ab]
    hats = ["///" if r[4] else "" for r in ab]
    for xx, v, c, hh in zip(x, shown, cols, hats):
        ax.bar(xx, v, 0.66, color=c, edgecolor="white", linewidth=0.8, hatch=hh)
    for xx, v, raw in zip(x, shown, rmse):
        txt = f"{raw:.3f}" + (r"$\dagger$" if raw > cap else "")
        ax.text(xx, v + 0.025, txt, ha="center", va="bottom", fontsize=6.0, color=INK,
                rotation=90 if raw > cap else 0)
    best = min(rmse)
    ax.axhline(best, color=INK2, linestyle=(0, (3, 2)), linewidth=0.7)
    ax.text(-0.45, best - 0.035, f"best {best:.3f}", ha="left", va="top",
            fontsize=6.1, color=INK2)
    ax.set_xticks(x); ax.set_xticklabels(arms)
    ax.set_ylim(0, cap * 1.30); ax.set_ylabel("RMSE (log units), 45 held-out rows")
    ax.set_title("(a) Pretraining ablation ladder", loc="left")
    tidy(ax, xgrid=False)
    ax.legend(handles=[Patch(facecolor=S1, edgecolor="white", label="sound arm"),
                       Patch(facecolor=S2, edgecolor="white", hatch="///",
                             label=r"offset-suspect ($\dagger$ clipped)")],
              loc="upper right", fontsize=6.0)
    # (b) fine-tuning strategies
    ft = sorted(M["finetune"]["rows"], key=lambda r: r[1])
    names = [r[0] for r in ft]; rho = [r[1] for r in ft]
    ax = axes[1]; y = np.arange(len(names))
    inc = M["finetune"]["incumbent"]
    cols = [S3 if n == inc else S1 for n in names]
    hats = ["xx" if n == inc else "" for n in names]
    for yy, v, c, hh in zip(y, rho, cols, hats):
        ax.barh(yy, v, 0.68, color=c, edgecolor="white", linewidth=0.8, hatch=hh)
        ax.text(v + 0.004, yy, f"{v:.3f}", va="center", ha="left", fontsize=6.3, color=INK)
    ax.set_yticks(y); ax.set_yticklabels(names)
    ax.set_xlim(0.60, 0.712)
    ax.set_xlabel(r"Spearman $\rho$ (5 folds)")
    ax.set_title("(b) Fine-tuning strategies: all Holm $p=1.0$", loc="left")
    tidy(ax)
    ax.legend(handles=[Patch(facecolor=S3, edgecolor="white", hatch="xx",
                             label="incumbent (l2sp)"),
                       Patch(facecolor=S1, edgecolor="white", label="challenger")],
              loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=6.3)
    fig.subplots_adjust(wspace=0.40)
    save(fig, "fig3_transfer_and_finetuning")

# ----------------------------------------------------------------- Fig 4 RL
def fig4():
    rows = M["rl"]["rows"]
    names = [r[1] for r in rows]; mult = [r[3] for r in rows]
    valid = [r[8] == "validated" for r in rows]
    fig, ax = plt.subplots(figsize=(COL1, 2.1))
    y = np.arange(len(names))
    for yy, v, ok in zip(y, mult, valid):
        ax.barh(yy, v, 0.68, color=S1 if ok else S2, edgecolor="white", linewidth=0.8,
                hatch="" if ok else "///")
        ax.text(v + 0.09, yy, f"{v:.2f}" + ("" if ok else r"$^{\ast}$"), va="center",
                ha="left", fontsize=6.3, color=INK)
    ax.axvline(1.0, color=INK2, linewidth=0.7, linestyle=(0, (3, 2)))
    ax.text(1.05, len(names) - 0.4, "no gain over prior", fontsize=6.1, color=INK2,
            va="center", ha="left")
    ax.set_yticks(y); ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlabel("terminal reward, multiple of the pre-trained prior")
    ax.set_xlim(0, max(mult) * 1.22); tidy(ax)
    ax.legend(handles=[Patch(facecolor=S1, edgecolor="white", label="validated run"),
                       Patch(facecolor=S2, edgecolor="white", hatch="///",
                             label=r"quarantined$^{\ast}$ (implementation defect)")],
              loc="lower right")
    save(fig, "fig4_rl_objectives")

# ----------------------------------------------------------- Fig 5 optimism
def fig5():
    rows = M["optimism"]["rows"]
    names = [r[0] for r in rows]; learned = [r[1] for r in rows]
    frac = [r[2] for r in rows]; gap = [r[3] for r in rows]; pear = [r[4] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 1.9))
    y = np.arange(len(names))
    ax = axes[0]
    for yy, v, L in zip(y, frac, learned):
        ax.barh(yy, v, 0.66, color=S1 if L else S2, edgecolor="white", linewidth=0.8,
                hatch="" if L else "///")
        ax.text(v + 0.012, yy, f"{v:.3f}", va="center", ha="left", fontsize=6.3, color=INK)
    ax.axvline(0.5, color=INK2, linewidth=0.7, linestyle=(0, (3, 2)))
    ax.text(0.52, -0.42, "models agree", fontsize=6.1, color=INK2, ha="left")
    ax.set_yticks(y); ax.set_yticklabels(names); ax.invert_yaxis()
    ax.set_xlabel(r"fraction with $\mu_{\mathrm{ens}} > \mu_{\mathrm{GP}}$")
    ax.set_xlim(0, 1.16); ax.set_title("(a) Direction of disagreement", loc="left")
    tidy(ax)
    ax.legend(handles=[Patch(facecolor=S1, edgecolor="white", label="objective learned"),
                       Patch(facecolor=S2, edgecolor="white", hatch="///",
                             label="failed to learn")], loc="lower right")
    ax = axes[1]
    for yy, (g, p, L) in enumerate(zip(gap, pear, learned)):
        ax.scatter(g, yy, s=42, marker="o" if L else "s", color=S1 if L else S2,
                   edgecolor="white", linewidth=0.8, zorder=3)
        right = g > 0.3                      # keep the label inside the axes
        ax.annotate(rf"$R$ vs $|$gap$|$ = {p:+.3f}", (g, yy),
                    textcoords="offset points", xytext=(-8 if right else 8, 0),
                    ha="right" if right else "left", va="center",
                    fontsize=6.1, color=INK)
    ax.axvline(0, color=INK2, linewidth=0.7)
    ax.axvline(M["optimism"]["audit_tol"], color=INK2, linewidth=0.8, linestyle=(0, (1, 2)))
    ax.annotate("audit tolerance 1.0", xy=(M["optimism"]["audit_tol"], 1.015),
                xycoords=("data", "axes fraction"), fontsize=6.1, color=INK2,
                ha="center", va="bottom")
    ax.set_yticks(y); ax.set_yticklabels(names); ax.invert_yaxis()
    ax.set_xlabel(r"median signed gap $\mu_{\mathrm{ens}}-\mu_{\mathrm{GP}}$ (log units)")
    ax.set_xlim(-0.80, 1.30); ax.set_title("(b) Size of disagreement", loc="left")
    tidy(ax)
    save(fig, "fig5_optimism_asymmetry")

# ------------------------------------------------------------- Fig 6 docking
def fig6():
    fig, axes = plt.subplots(1, 3, figsize=(COL2, 2.25),
                             gridspec_kw={"width_ratios": [1.0, 1.0, 1.25]})
    rng = np.random.default_rng(7)
    # (a) candidate affinities vs clinical controls
    ax = axes[0]
    slices = list(_dock.groupby("batch_slice"))
    for i, (k, g) in enumerate(slices):
        ax.scatter(rng.normal(i, 0.085, len(g)), g[A], s=11, color=S1, alpha=0.85,
                   edgecolor="white", linewidth=0.35, zorder=3)
        ax.plot([i - 0.28, i + 0.28], [g[A].mean()] * 2, color=INK, linewidth=1.3, zorder=4)
    cmean = M["cycle01_controls"]["control_mean"]
    ax.axhline(cmean, color=S2, linewidth=1.1, linestyle=(0, (3, 2)), zorder=2)
    ax.text(-0.42, cmean - 0.10, f"clinical controls {cmean:.2f}",
            fontsize=6.0, color=S2, ha="left", va="bottom")
    ax.set_xticks(range(len(slices)))
    ax.set_xticklabels([k.replace("_", "\n").title() for k, _ in slices], fontsize=6.0)
    ax.set_ylabel(r"Vina $\Delta G$ (kcal mol$^{-1}$)")
    ax.set_title("(a) Candidates vs controls", loc="left")
    ax.set_ylim(-3.4, -9.9); tidy(ax, xgrid=False)
    # (b) critic vs docking -- the orthogonality null
    ax = axes[1]
    o = M["cycle01_orthogonality"]["critic_pic50_vs_docking"]
    ax.scatter(_mrg.predicted_pic50, _mrg[A], s=13, color=S1, alpha=0.85,
               edgecolor="white", linewidth=0.35, zorder=3)
    ax.set_xlabel(r"predicted pIC$_{50}$ (critic)")
    ax.set_title("(b) No orthogonal agreement", loc="left")
    ax.set_ylim(-3.4, -9.9)
    ax.tick_params(labelleft=False)
    ax.annotate(rf"$\rho={o['spearman']:+.3f}$" + "\n"
                rf"95% CI [{o['ci95'][0]:+.2f}, {o['ci95'][1]:+.2f}]" + "\n"
                rf"$p={o['p']:.2f}$",
                xy=(0.04, 0.05), xycoords="axes fraction", fontsize=6.3, color=INK,
                va="bottom", ha="left")
    tidy(ax, xgrid=False); ax.grid(axis="x", visible=True)
    # (c) selectivity margin: 12,000-candidate pool vs the docked 40
    ax = axes[2]
    sc = M["selectivity_collapse"]
    ax.hist(_pool.mu_sel, bins=48, color=S1, edgecolor="white", linewidth=0.25,
            label=f"Cycle-01 pool (n={sc['stage7_pool']['n']:,})")
    ax.hist(_nov.pred_mu_sel, bins=18, color=S2, edgecolor="white", linewidth=0.3,
            hatch="///", weights=np.full(len(_nov), 60.0),
            label=f"docked shortlist (n={sc['docked40']['n']}, $\\times$60)")
    thr = sc["threshold_exploit_min_sel"]
    ax.axvline(0, color=INK2, linewidth=0.7)
    ax.axvline(thr, color=INK, linewidth=1.2, linestyle=(0, (3, 2)), zorder=5)
    n_plot = sc["combined_totals"]["cycle01_total_plotted"]
    ax.annotate(f"selection threshold {thr}\n0 of {n_plot:,} reach it",
                xy=(thr - 0.14, 0.55), xycoords=("data", "axes fraction"),
                fontsize=6.1, color=INK, ha="right", va="center")
    ax.set_xlim(-3.3, 1.95)
    ax.set_xlabel(r"selectivity margin $\mu_{\mathrm{sel}}$ (log units)")
    ax.set_ylabel("candidates", labelpad=1.0)
    ax.set_title("(c) Selectivity collapse", loc="left")
    tidy(ax, xgrid=False)
    ax.legend(loc="upper left", fontsize=5.8, bbox_to_anchor=(-0.03, 1.03))
    fig.subplots_adjust(wspace=0.20)
    save(fig, "fig6_docking_and_selectivity")

if __name__ == "__main__":
    print("figures ->", OUT)
    for f in (fig1, fig2, fig3, fig4, fig5, fig6): f()
