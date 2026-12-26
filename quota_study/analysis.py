"""Paired cluster intervals. A cluster retains all folds and policies."""

from design import OUT, verify_lock
import pandas as pd
import numpy as np

verify_lock()


def read(name):
    return pd.read_csv(OUT / (name + ".csv"))


def save(d, name):
    d.to_csv(OUT / (name + ".csv"), index=False)
    print(d.round(4).to_string(index=False))


lit = {
    492947,
    1030,
    743075,
    743080,
    588795,
    2101,
    602179,
    504327,
    995,
    493208,
    1777,
    1631,
    743094,
    651631,
    504847,
}
d = pd.concat([read("panels"), read("alternatives")], ignore_index=True)
assert (
    d.groupby(["task", "method"]).size().eq(5).all()
    and not d.duplicated(["task", "method", "panel"]).any()
)
d["lit"] = d.task.str.split("-").str[1].astype(int).isin(lit)
print(d.task[d.lit].unique())
p = d.query('method=="path"')
print(
    "size fails",
    (p["size"] < 20).sum(),
    "invalid",
    p.invalid.sum(),
    "total",
    len(p),
    "groups",
    p.groups.min(),
    p.groups.max(),
)
assert p["size"].min() >= 20
d["power"] = d.stop.where(d.capacity < 15)
d["false"] = d.stop.where(d.capacity >= 15)


def boot(d, key, method, metrics, base):
    rows = []
    ids = sorted(d[key].unique())
    rng = np.random.default_rng(7331)
    counts = rng.multinomial(len(ids), [1 / len(ids)] * len(ids), size=5000)
    for v in metrics:
        est = {}
        for m, s in d.groupby(method):
            t = s.groupby(key)[v].agg(["sum", "count"]).reindex(ids, fill_value=0)
            a = counts @ t.to_numpy(float)
            num, den = t.sum()
            est[m] = np.r_[
                num / den,
                np.divide(
                    a[:, 0], a[:, 1], where=a[:, 1] > 0, out=np.full(len(a), np.nan)
                ),
            ]
        for m, value in est.items():
            for ref in ["none", base] if m != base else ["none"]:
                x = value if ref == "none" else value - est[ref]
                lo, hi = np.nanpercentile(x[1:], [2.5, 97.5])
                rows.append(
                    dict(metric=v, method=m, minus=ref, point=x[0], lo=lo, hi=hi)
                )
    return pd.DataFrame(rows)


main = boot(
    d,
    "task",
    "method",
    ["power", "false", "saved", "incremental", "labels", "rounds", "net10", "net50"],
    "path",
)
main.to_csv(OUT / "assay_ci.csv", index=False)
print(
    main.query('metric in ["power","false","saved"] or method=="path"')
    .round(5)
    .to_string(index=False)
)
print(
    d.groupby("method")[["labels", "rounds", "net10", "net50", "incremental"]]
    .mean()
    .round(4)
)
print(
    "sensitivity",
    d.query('~lit and method=="path"')[["power", "false", "saved"]].mean(),
)
print(
    "tasks",
    p.groupby(p.capacity >= 15).task.nunique(),
    "stops",
    p.groupby(p.capacity >= 15).stop.sum() * 500,
)
severity = pd.cut(
    p.capacity,
    [-1, 2, 5, 9, 14, 19, 1000],
    labels=["0-2", "3-5", "6-9", "10-14", "15-19", "20+"],
)
save(
    p.groupby(severity, observed=True)
    .agg(
        tasks=("task", "nunique"),
        panels=("panel", "size"),
        stop=("stop", "mean"),
        saved=("saved", "mean"),
        increment=("incremental", "mean"),
    )
    .reset_index(),
    "severity",
)
a = read("acquisition")
a["failure"] = a.capped < 15
a["conditional"] = a.failure.astype(float).where(a.reason != "size")
a["success"] = a.capped >= 15
a["initial"] = a.original < 15
for k in ["size", "cap", "raw"]:
    a["fail_" + k] = a.reason == k
counts = ["initial", "fail_size", "fail_raw", "fail_cap", "ranking_failure", "success"]
assert a[counts[1:]].sum(axis=1).eq(1).all()
save(a.groupby(["threshold", "policy"])[counts].sum().reset_index(), "reasons")
save(
    a[a.initial]
    .groupby(["threshold", "policy", "reason"])
    .size()
    .unstack(fill_value=0)
    .reset_index(),
    "original_counts",
)
b = pd.concat(
    [
        boot(
            t,
            "target",
            "policy",
            ["failure", "conditional", "ranking_failure"],
            "score",
        ).assign(threshold=i)
        for i, t in a.groupby("threshold")
    ]
)
b.to_csv(OUT / "policy_ci.csv", index=False)
print(
    b.query(
        'threshold==8 and metric!="ranking_failure" and (minus=="score" or method=="score")'
    ).round(4)
)
c = read("calibration")
save(boot(c, "target", "method", ["brier", "ece", "logloss"], "raw"), "calibration_ci")
print(c.groupby("method")[["fallback", "expected", "safe", "observed"]].sum())
for col in ["expected", "safe"]:
    print(c[c[col]].groupby("method")["observed"].sum())
x = read("extensions")
print(len(x), (x.iloc[:, 1:] >= 0).sum(), x.graded.describe())
s = read("scale")
e = read("exchange")
print(
    "scale",
    len(s),
    len(e),
    e.feasible.sum(),
    s.retained.max(),
    (s.flow_ms + s.pruning_ms).median(),
    s.milp_ms.median(),
)
print(e.iloc[:, -3:].median())
