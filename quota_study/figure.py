"""Plot the exact envelope, overlay the panel estimates, and audit the coupling bound."""

from design import ROOT, OUT
from stress import arrival
from fractions import Fraction
from math import ceil
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

mpl.rcParams.update(
    {
        "font.size": 8,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
p = pd.read_csv(OUT / "panels.csv").query("method=='path'")
rows = []
for h in range(21):
    for j in range(h // 2 + 1):
        a, v = arrival(h - 2 * j, j)
        m = ceil(max(0, 15 - h) / 2)
        loss = a * Fraction(1, 2) ** m + (v - a) * Fraction(1, 4) ** m
        assert loss <= Fraction(709, 16384)
        rows.append(
            dict(
                h=h,
                doubles=j,
                early=float(a),
                prob=float(v),
                missing_groups=m,
                weighted_risk=float(loss),
            )
        )
d = pd.DataFrame(rows)
d.to_csv(OUT / "envelope.csv", index=False)
t = d.groupby("h").prob.agg(["min", "max"])
g = p[p.capacity <= 20].groupby("capacity").stop.mean()
fig, ax = plt.subplots(figsize=(3.48, 2.04), layout="constrained")
ax.fill_between(
    t.index, t["min"], t["max"], color="#90c8cf", label="Exact range over compositions"
)
ax.plot(t.index, t["max"], lw=0.85, c="#146775")
ax.plot(t.index, t["min"], lw=0.85, c="#146775")
ax.scatter(
    g.index,
    g,
    s=11,
    marker="o",
    facecolor="#a03f14",
    zorder=3,
    label="Archive mean at each total",
)
ax.axvline(14.5, lw=0.85, ls="--", c="#565656")
ax.text(15, 0.39, "Feasible", fontsize=7, color="#363636")
ax.set(
    xlim=(-0.45, 20.35),
    ylim=(-0.045, 1.045),
    xlabel="Capped positives in the full panel",
    ylabel="Early rejection",
    xticks=[0, 3, 6, 9, 12, 15, 18, 20],
)
ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
ax.grid(axis="y", alpha=0.22)
ax.legend(loc="upper right", frameon=False, fontsize=6.8, handlelength=1.2)
folder = ROOT / "paper/ieee_quota_study"
folder.mkdir(exist_ok=True, parents=True)
fig.savefig(folder / "power.pdf")
print(t.loc[10:15])
