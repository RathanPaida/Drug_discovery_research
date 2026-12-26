"""Make self-contained source and aggregate-replication bundles, then verify both."""

from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from tempfile import TemporaryDirectory
from hashlib import sha256
import sys
import subprocess

root = Path(__file__).resolve().parents[1]
p = root / "paper"
src = p / "ieee_quota_study"
t = root / "runs/quota_study"


def bundle(name, files, base):
    assert len(files) == len(set(files))
    path = p / name
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as z:
        entries = []
        for file in sorted(files):
            rel = file.relative_to(base).as_posix()
            z.write(file, rel)
            entries.append(sha256(file.read_bytes()).hexdigest() + "  " + rel)
        z.writestr("SHA256SUMS.txt", "\n".join(entries) + "\n")
    with ZipFile(path) as z:
        assert z.testzip() is None
        for line in z.read("SHA256SUMS.txt").decode().splitlines():
            digest, key = line.split("  ", 1)
            assert sha256(z.read(key)).hexdigest() == digest
    print(path.name, len(files), path.stat().st_size, flush=True)
    return path


if __name__ == "__main__":
    bundle(
        "IEEE_Quota_Audit.zip",
        list(src.glob("*.tex"))
        + [src / i for i in ("power.pdf", "main.pdf", "README.md")],
        src,
    )
    files = [
        f
        for f in (root / "quota_study").iterdir()
        if f.suffix in {".py", ".md", ".txt"}
    ]
    files += [
        root / "shortlist_lab" / f
        for f in [
            "exact.py",
            "overlap.py",
            "prepare.py",
            "protocol.json",
            "stopping.py",
        ]
    ]
    files += [
        root / "runs/shortlist_lab/manifest.json",
        t / "lock.json",
        t / "exchange_checks.txt",
    ] + list(t.glob("*.csv"))
    archive = bundle("Quota_Audit_Replication.zip", files, root)
    with TemporaryDirectory() as work:
        with ZipFile(archive) as z:
            z.extractall(work)
        for file in ["design", "checks", "limits", "analysis", "figure"]:
            result = subprocess.run(
                [sys.executable, "quota_study/" + file + ".py"],
                cwd=work,
                capture_output=True,
                text=True,
            )
            if result.returncode:
                raise RuntimeError(result.stderr)
            print(file, "OK", flush=True)
        for csv in [
            "assay_ci",
            "severity",
            "calibration_ci",
            "policy_ci",
            "reasons",
            "rules",
            "boundary",
            "envelope",
        ]:
            key = "runs/quota_study/" + csv + ".csv"
            # Git may normalize CSV line endings when checking out on another OS.
            assert (Path(work) / key).read_text(encoding="utf-8") == (
                root / key
            ).read_text(encoding="utf-8"), key
        print("Eight result tables reproduced after newline normalization.")
