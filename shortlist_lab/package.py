"""Integrity checks and portable snapshots of completed work only."""

from pathlib import Path
import json, hashlib, zipfile, sys, importlib.metadata, re
from prepare import OUT, ROOT, HERE
import pandas as pd

paper = ROOT / "paper" / "ieee_shortlist_updated"
assert (OUT / "recheck.log").read_text(encoding="utf-8", errors="ignore").find(
    "Results"
) >= 0 or (OUT / "recheck.log").read_text(encoding="utf-16").find("Results") >= 0
checks = {
    "audit": 16200,
    "comparisons": 200,
    "external_audit": 180,
    "intervention": 15,
    "language": 1800,
    "policies": 1800,
    "frontier": 1308,
    "stopping_stress": 125,
}
for name, n in checks.items():
    d = pd.read_csv(OUT / (name + ".csv"))
    assert len(d) == n, (name, len(d))
x = pd.read_csv(OUT / "comparisons.csv")
assert x.opdiv_score.equals(x.graph_milp_score) and (x.opdiv_status == "optimal").all()
assert len(list((OUT / "folds").glob("*.parquet"))) == 40
assert len(list((OUT / "rl").glob("*.pt"))) == 10
assert len(list((OUT / "external").glob("*.json"))) == 15
assert (HERE / "THEORY.md").stat().st_size > 10000
assert (
    len(
        re.findall(
            r"\\bibitem\{", (paper / "references.tex").read_text(encoding="utf8")
        )
    )
    == 32
)
sys.path.insert(0, str(OUT / "vendor"))
packages = [
    "numpy",
    "pandas",
    "pyarrow",
    "scipy",
    "networkx",
    "scikit-learn",
    "torch",
    "rdkit",
    "matplotlib",
    "opdiv",
    "ortools",
    "protobuf",
    "absl-py",
    "immutabledict",
]
versions = ["Python " + sys.version] + [
    k + "==" + importlib.metadata.version(k) for k in packages
]
(HERE / "versions.txt").write_text("\n".join(versions) + "\n", encoding="utf8")


def archive(name, base, files):
    f = ROOT / "paper" / name
    tmp = f.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(set(files)):
            assert p.is_file() and p.stat().st_size > 0, p
            z.write(p, p.relative_to(base))
        sums = {
            p.relative_to(base).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in files
        }
        z.writestr("checksums.json", json.dumps(sums, indent=2))
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None
        assert all(hashlib.sha256(z.read(k)).hexdigest() == v for k, v in sums.items())
        for k in sums:
            if k.endswith(".csv"):
                header = z.read(k).splitlines()[0].lower()
                assert b"smiles" not in header and b"inchikey" not in header
        print(name, len(sums), tmp.stat().st_size)
    tmp.replace(f)


papers = (
    list(paper.glob("*.tex"))
    + list((paper / "figures").glob("*.pdf"))
    + [paper / "main.pdf", paper / "README.md"]
)
archive("IEEE_Shortlist_Updated.zip", paper, papers)
files = [
    p
    for p in HERE.iterdir()
    if p.suffix in {".py", ".ps1", ".md", ".tex", ".json", ".pdf", ".txt"}
]
files += list(OUT.glob("*.csv")) + [
    OUT / f for f in ["overview.png", "overview.pdf", "manifest.json", "verified.json"]
]
files += list((OUT / "rl").glob("*.csv"))
archive("Shortlist_Research_Results.zip", ROOT, files + papers)
