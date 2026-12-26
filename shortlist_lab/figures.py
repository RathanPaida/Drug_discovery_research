"""Generate the overview from aggregate data."""

import pandas as pd
from matplotlib import pyplot as plt
from prepare import OUT

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    }
)
f, (a, b) = plt.subplots(1, 2, figsize=(10.8, 4.6), layout="constrained")
t = pd.read_csv(OUT / "policies.csv")
colors = ["#213D65", "#C85D31", "#07867E"]
for name, color, title in zip(
    ["score", "uniform", "round_robin"],
    colors,
    ["Highest score", "Uniform", "Scaffold round robin"],
):
    y = t[t.policy == name].groupby("threshold").impossible.mean()
    a.plot(y.index, 100 * y.values, "o-", lw=2.4, color=color, label=title)
a.set(
    xticks=[7, 8, 9],
    ylim=(0, 103),
    xlabel="pIC50 threshold for a measured hit",
    ylabel="Infeasible lists (%)",
)
a.set_title("A    Acquisition changes feasibility", loc="left", weight="bold", pad=12)
a.legend(frameon=False, loc="upper left")
d = (
    pd.read_csv(OUT / "stopping_stress.csv")
    .query('kind=="observed"')
    .sort_values("stop_rate")
)
b.barh(d.task, 100 * d.stop_rate, color=colors[2], height=0.55)
for i, v in enumerate(d.stop_rate):
    b.text(100 * v + 1.5, i, f"{v:.1%}", va="center")
b.set(
    xlim=(0, 119),
    xticks=[0, 25, 50, 75, 100],
    xlabel="Simulated audits stopping before census (%)",
)
b.set_title("B    Early detection varies by assay", loc="left", weight="bold", pad=12)
for ax in (a, b):
    ax.set_axisbelow(True)
    ax.grid(axis="y" if ax is a else "x", alpha=0.17)
f.suptitle(
    "Can a 20-compound list include 15 hits at two per scaffold?",
    weight="bold",
    fontsize=14,
)
for ext in ("png", "pdf"):
    f.savefig(OUT / ("overview." + ext), dpi=145)
