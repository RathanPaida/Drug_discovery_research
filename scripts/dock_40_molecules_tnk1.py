"""Dock one cycle's contract into the prepared receptor and write a separate result table."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tnk1.docking.paths import cycle_paths, resolve_vina
from tnk1.docking.validation import check_job, cpu_budget, validate_receptor, read_pose
from tnk1.utils.common import sha256_file, write_json_atomic
from tnk1.utils.validation import require_columns

DOCK_SEED = 42
RECEPTOR_PDBQT = ROOT / "data" / "structures" / "tnk1_kinase.pdbqt"


def prepare_ligand_pdbqt(smiles: str, out_pdbqt: Path) -> bool:
    """Generates 3D conformer and prepares ligand PDBQT via Meeko."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    import meeko
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or not mol.GetNumHeavyAtoms() or '.' in smiles or '*' in smiles:
            return False
        mol = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        code = AllChem.EmbedMolecule(mol, params)
        if code != 0:
            # Fallback embedding
            if AllChem.EmbedMolecule(mol, useRandomCoords=True, randomSeed=42) != 0:
                return False
        if AllChem.MMFFOptimizeMolecule(mol, maxIters=500) != 0:
            return False

        preparator = meeko.MoleculePreparation()
        mol_setups = preparator.prepare(mol)
        if len(mol_setups) != 1:
            return False
        res = meeko.PDBQTWriterLegacy.write_string(mol_setups[0])
        if isinstance(res, tuple) and len(res) > 1 and not res[1]:
            return False
        pdbqt_str = res[0] if isinstance(res, tuple) else res

        with open(out_pdbqt, "w") as f:
            f.write(pdbqt_str)
        return True
    except Exception as e:
        print(f"Error preparing ligand {smiles}: {e}", flush=True)
        return False


def run_docking_single(cid: str, bslice: str, smi: str, receptor_pdbqt: Path, vina_exe: Path,
                       poses_dir: Path, cpu_per_job: int = 4, seed: int | None = DOCK_SEED):
    """Only publish a pose after this invocation has produced a validated result."""
    check_job(cid, cpu_per_job, seed)
    poses_dir = Path(poses_dir)
    poses_dir.mkdir(parents=True, exist_ok=True)
    row = dict(compound_id=cid, batch_slice=bslice, canonical_smiles=smi, seed=seed,
               docking_success=False, docking_affinity_kcal_mol=None, docking_modes_count=0,
               hinge_min_dist_A=None, hinge_contact=None, error=None)
    try:
        with TemporaryDirectory(dir=poses_dir) as tmp:
            ligand = Path(tmp) / "ligand.pdbqt"
            pose = Path(tmp) / "pose.pdbqt"
            if not prepare_ligand_pdbqt(smi, ligand):
                raise ValueError("Ligand preparation failed")
            cmd = [str(vina_exe), "--receptor", str(receptor_pdbqt), "--ligand", str(ligand),
                   "--center_x", "-14.0", "--center_y", "-1.0", "--center_z", "0.0",
                   "--size_x", "24.0", "--size_y", "24.0", "--size_z", "24.0",
                   "--exhaustiveness", "8", "--num_modes", "5",
                   "--cpu", str(cpu_per_job), "--out", str(pose)]
            if seed is not None:
                cmd.extend(["--seed", str(seed)])
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=360)
            if proc.returncode:
                raise RuntimeError(f"Vina exit {proc.returncode}: {proc.stderr[-1000:]}")
            affinity, modes, distance = read_pose(pose, ligand, receptor_pdbqt)
            row["pose_sha256"] = sha256_file(pose)
            pose.replace(poses_dir / f"{cid}_docked.pdbqt")
            row.update(docking_success=True, docking_affinity_kcal_mol=affinity,
                       docking_modes_count=modes, hinge_min_dist_A=distance,
                       hinge_contact=distance <= 3.5)
    except (OSError, ImportError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        row["error"] = str(exc)
    return row


def summarize(results):
    good = results.loc[results.docking_success]
    scores = good.docking_affinity_kcal_mol.astype(float)
    n, k = len(results), len(good)
    contacts = int(good.hinge_contact.sum())
    return dict(total_molecules=n, docking_success_rate=f"{k}/{n}",
                docking_success_fraction=k/n if n else None,
                mean_affinity_kcal_mol=float(scores.mean()) if k else None,
                std_affinity_kcal_mol=float(scores.std()) if k > 1 else None,
                best_affinity_kcal_mol=float(scores.min()) if k else None,
                worst_affinity_kcal_mol=float(scores.max()) if k else None,
                hinge_contact_rate=f"{contacts}/{k}" if k else None,
                failed=n-k)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cycle", type=int, default=1)
    ap.add_argument("--vina")
    ap.add_argument("--receptor", type=Path, default=RECEPTOR_PDBQT)
    ap.add_argument("--cpu", type=int, default=min(cpu_budget(), 4), help="Vina threads per job")
    ap.add_argument("--seed", type=int, default=DOCK_SEED, help="Use -1 for clock seeding")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    seed = None if a.seed == -1 else a.seed
    check_job("batch", a.cpu, seed)
    paths = cycle_paths(a.cycle)
    # Prefer the frozen hand-off over a legacy annotated copy in the same directory.
    contract = paths["contract_fallback"] if paths["contract_fallback"].is_file() else paths["contract"]
    stamp = paths["runs"] / "contract_manifest.json"
    if stamp.exists():
        import json
        if contract != paths["contract_fallback"] or sha256_file(contract) != json.loads(stamp.read_text())["sha256"]:
            ap.error("Missing or changed frozen contract")
    if not contract.is_file():
        ap.error(f"No selected contract in {paths['runs']}. Complete Stage 8 selection first.")
    table = pd.read_csv(contract, dtype={"compound_id": str})
    require_columns(table, ["compound_id", "batch_slice", "canonical_smiles"])
    if table.empty or table[["compound_id", "batch_slice", "canonical_smiles"]].isna().any().any():
        ap.error("Empty or incomplete contract")
    if "cycle_id" in table and not table.cycle_id.eq(a.cycle).all():
        ap.error("The contract belongs to another cycle")
    if table.compound_id.str.casefold().duplicated().any():
        ap.error("Duplicate compound IDs in docking contract")
    if a.limit is not None:
        if a.limit < 1:
            ap.error("--limit must be positive")
        table = table.head(a.limit)
        # Keep debug runs separate from the completed cycle and its contracts.
        for key in ("poses", "summary", "results"):
            paths[key] = paths["runs"] / f"docking_preview_{a.limit}" / paths[key].name
    for cid in table.compound_id:
        check_job(cid, a.cpu, seed)
        if cid.upper().startswith("CTRL_"):
            ap.error("CTRL_ IDs are reserved for reference runs")
    poses = paths["poses"]
    if not a.force and (paths["results"].exists() or paths["summary"].exists()
                        or any((poses / f"{cid}_docked.pdbqt").exists() for cid in table.compound_id)):
        ap.error("Docking results exist. Use --force to replace them.")
    vina = resolve_vina(a.vina)
    if not os.access(vina, os.X_OK):
        ap.error(f"Vina is not executable: {vina}")
    _, notes = validate_receptor(a.receptor)
    poses.mkdir(parents=True, exist_ok=True)
    workers = min(len(table), 4, cpu_budget() // a.cpu)
    metadata = dict(seed=seed, cpu_per_job=a.cpu, workers=workers, cycle=a.cycle, receptor_warnings=notes,
                    receptor_sha256=sha256_file(a.receptor), vina_sha256=sha256_file(vina),
                    contract_sha256=sha256_file(contract), contract=str(contract), limit=a.limit)
    write_json_atomic(paths["summary"], dict(metadata, status="running"))
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        jobs = [executor.submit(run_docking_single, r.compound_id, r.batch_slice, r.canonical_smiles,
                                a.receptor, vina, poses, a.cpu, seed) for r in table.itertuples()]
        results = pd.DataFrame([job.result() for job in jobs])
    results.to_csv(paths["results"], index=False)
    summary = summarize(results)
    summary.update(metadata, runtime_seconds=round(time.monotonic()-start, 1),
                   status="failed" if summary["failed"] else "complete")
    write_json_atomic(paths["summary"], summary)
    print(f"Docked {summary['docking_success_rate']} ({summary['docking_success_fraction']:.1%})")
    print(f"Results saved to {paths['results']}")
    return int(bool(summary["failed"]))


if __name__ == "__main__":
    raise SystemExit(main())

