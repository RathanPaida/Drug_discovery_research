"""Independent small-instance, exact path, file interface and saved-output checks."""

from design import OUT, verify_lock, exact, brute, boundaries
from stress import arrival, low
from specialized import check_exchange
from inspect_panel import decision, freeze
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
import pandas as pd
from itertools import combinations


def check():
    verify_lock()
    assert brute() == 45
    assert check_exchange() == 2188
    assert boundaries()[0].tolist() == [-1, -1, 2, 5]
    for r in exact().itertuples():
        assert Fraction(r.exact_risk) == (
            0 if r.look < 10 else arrival(r.ones, r.doubles)[int(r.look == 15)]
        )
    for j in range(8):
        for i in range(16 - 2 * j, 33):
            assert arrival(i, j)[1] <= Fraction(709, 16384)
    edges = [(a, b) for a in range(3) for b in range(3)] + [(0, 0)]
    for k in range(len(edges) + 1):
        for sub in combinations(edges, k):
            best = max(
                s
                for s in range(k + 1)
                if any(
                    all(
                        sum(e[d] == i for e in z) <= 2 for d in (0, 1) for i in range(3)
                    )
                    for z in combinations(sub, s)
                )
            )
            for b in (2, 5):
                assert low(sub, b) == (best <= b)
    with TemporaryDirectory() as folder:
        p = Path(folder) / "plan.csv"
        observed_path = p.with_name("observed.csv")
        observed_path.write_text("group\na\na\nb\n")
        freeze(observed_path, p)
        assert len(pd.read_csv(p)) == 2
        try:
            freeze(observed_path, p)
        except FileExistsError:
            pass
        else:
            raise AssertionError("plan overwritten")
        p.write_text("group,size,tag\n" + "".join(f"{i},2,10\n" for i in range(10)))
        for count in (0, 2, 3, 5, 6, 14, 15, 20):
            observed_path.write_text(
                "group,measured,hits\n"
                + "".join(f"{i},2,{min(2, max(0, count - 2 * i))}\n" for i in range(10))
            )
            r = decision(p, observed_path, 20)
            assert r["look"] == (
                10 if count <= 2 or count >= 15 else 15 if count <= 5 else 20
            )
            assert r["action"] == (
                "early_rejection"
                if count <= 5
                else "hit_shortage"
                if count < 15
                else "feasible"
            )
        observed_path.write_text("group,measured,hits\n")
        try:
            decision(p, observed_path, 10)
        except ValueError:
            pass
        else:
            raise AssertionError("accepted missing data")
    for name, n in {
        "panels": 2560,
        "acquisition": 3600,
        "stress": 720,
        "extensions": 48,
        "calibration": 480,
        "exchange": 36,
        "scale": 12,
    }.items():
        assert len(pd.read_csv(OUT / (name + ".csv"))) == n
    a = pd.read_csv(OUT / "acquisition.csv").query("policy=='full'")
    x = pd.read_csv(OUT / "stress.csv")
    both = a.merge(x, on=["target", "seed", "threshold", "raw"], validate="one_to_one")
    assert (
        len(both) == 720
        and (both.capacity.clip(upper=20) == both.ceiling).all()
        and (both.cross_max <= both.ceiling).all()
    )
    print(
        "Passed 45 toy risks, 32 boundary risks, 2188 quotas, 1024 crossing graphs, panel decisions and aggregate checks."
    )


if __name__ == "__main__":
    check()
