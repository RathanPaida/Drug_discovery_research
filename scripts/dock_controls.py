"""Dock identity-checked reference compounds in the same pocket as the candidates."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tnk1.docking.validation import check_job, cpu_budget, validate_receptor
from tnk1.utils.common import sha256_file, write_json_atomic
from scripts.dock_40_molecules_tnk1 import resolve_vina, run_docking_single  # noqa: E402

from tnk1.docking.references import DEFAULT_PANEL, reference_panel, docking_controls


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cycle", type=int, default=1)
    ap.add_argument("--cpu", type=int, default=min(cpu_budget(), 4), help="Vina CPU threads per job")
    ap.add_argument("--receptor", default=None,
                    help="default: data/structures/tnk1_kinase.pdbqt")
    ap.add_argument("--panel", type=Path, default=DEFAULT_PANEL)
    ap.add_argument("--vina", default=None,
                    help="path to the Vina executable; else $TNK1_VINA, PATH, tools/")
    ap.add_argument("--out", default=None, help="default: runs/cycle_<cycle>/")
    ap.add_argument("--seed", type=int, default=None,
                    help="Vina RNG seed; default is dock_40_molecules_tnk1.DOCK_SEED. "
                         "-1 seeds from the clock and makes the run irreproducible")
    ap.add_argument("--force", action="store_true",
                    help="overwrite an existing docking_controls.json for this cycle")
    a = ap.parse_args(argv)

    if a.cycle < 1:
        ap.error("--cycle must be positive")
    controls = docking_controls(reference_panel(a.panel))
    panel_hash = sha256_file(a.panel)
    receptor = Path(a.receptor) if a.receptor else ROOT / "data" / "structures" / "tnk1_kinase.pdbqt"
    runs_base = Path(a.out) if a.out else ROOT / "runs" / f"cycle_{a.cycle:02d}"

    # Fail closed, naming every missing input, instead of letting Vina fail opaquely.
    # The binary itself goes through the shared resolver (--vina / $TNK1_VINA / PATH /
    # tools/) so this script and dock_40_molecules_tnk1.py cannot disagree about where
    # Vina lives -- and so neither of them assumes a Windows .exe on a Linux HPC.
    if not receptor.is_file():
        print("Cannot dock; missing input:", file=sys.stderr)
        print(f"  {receptor}", file=sys.stderr)
        print("Provide the prepared receptor with --receptor.", file=sys.stderr)
        return 1
    _, notes = validate_receptor(receptor)
    vina = resolve_vina(a.vina)

    out = runs_base / "docking_controls.json"
    if out.exists() and not a.force:
        print(f"Refusing to run: {out} already exists.")
        print("Use a new output directory or explicitly replace with --force.")
        return 1

    poses = runs_base / "docking_poses"
    if not a.force and any((poses / f"{cid}_docked.pdbqt").exists() for cid, _, _ in controls):
        ap.error("Control poses already exist. Use --force to replace them.")
    poses.mkdir(parents=True, exist_ok=True)

    from scripts.dock_40_molecules_tnk1 import DOCK_SEED
    seed = DOCK_SEED if a.seed is None else (None if a.seed == -1 else a.seed)

    check_job("controls", a.cpu, seed)
    results = []
    receptor_sha, vina_sha = sha256_file(receptor), sha256_file(vina)
    for cid, bslice, smi in controls:
        print(f"Docking {cid}... (seed={seed if seed is not None else 'clock'})", flush=True)
        res = run_docking_single(cid, bslice, smi, receptor, vina, poses,
                                 cpu_per_job=a.cpu, seed=seed)
        print(f"{cid}: Affinity={res['docking_affinity_kcal_mol']} kcal/mol, "
              f"Hinge_dist={res['hinge_min_dist_A']} A, Contact={res['hinge_contact']}",
              flush=True)
        res.update(reference_panel_sha256=panel_hash, receptor_sha256=receptor_sha, receptor_warnings=notes, vina_sha256=vina_sha, cpu_per_job=a.cpu)
        results.append(res)

    write_json_atomic(out, results)
    print(f"Saved {len(results)} control results -> {out}")
    return int(any(not row["docking_success"] for row in results))


if __name__ == "__main__":
    raise SystemExit(main())
