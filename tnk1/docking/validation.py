"""Validate docking inputs and read geometry and scores from the same pose."""
from __future__ import annotations

import os
from pathlib import Path
import re
import warnings

import numpy as np


def cpu_budget():
    limits = [os.cpu_count() or 1]
    if hasattr(os, "sched_getaffinity"):
        limits.append(len(os.sched_getaffinity(0)))
    if "SLURM_CPUS_PER_TASK" in os.environ:
        limits.append(int(os.environ["SLURM_CPUS_PER_TASK"]))
    return min(limits)


def check_job(cid, cpu, seed):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", str(cid)):
        raise ValueError(f"Unsafe docking compound ID: {cid!r}")
    if type(cpu) is not int or not 1 <= cpu <= cpu_budget():
        raise ValueError("Docking CPU count must fit the current CPU allocation")
    if seed is not None and (type(seed) is not int or not 0 < seed < 2**31):
        raise ValueError("Use a positive 32-bit seed or explicitly request clock seeding")


def validate_protocol(cfg):
    seeds = cfg["seeds"]
    if not isinstance(seeds, list) or len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("Matched docking requires at least two distinct seeds")
    for seed in seeds:
        if type(seed) is not int or not 0 < seed < 2**31:
            raise ValueError("Each docking seed must be a positive integer")
    for key in ("cpu_per_job", "max_per_scaffold", "max_final_candidates"):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("max_reference_similarity", "min_predicted_pactivity", "min_selectivity_margin",
                "min_docking_improvement", "max_docking_std", "min_ligand_efficiency",
                "min_heavy_atom_separation"):
        if type(cfg[key]) not in (float, int) or not np.isfinite(cfg[key]) or cfg[key] < 0:
            raise ValueError(f"Invalid docking threshold {key}")
    if not 0 < cfg["max_reference_similarity"] <= 1 or cfg["min_heavy_atom_separation"] <= 0:
        raise ValueError("Invalid reference similarity or atom separation threshold")


def heavy_coordinates(path, first_pose=False, hinge=False):
    coords = []
    model = False
    for line in Path(path).read_text().splitlines():
        if line.startswith("MODEL"):
            if model or coords:
                if first_pose:
                    break
                raise ValueError(f"Expected a single structure in {path}")
            model = True
        if first_pose and line.startswith("ENDMDL"):
            break
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        if hinge and not 194 <= int(line[22:26]) <= 202:
            continue
        if line.split()[-1] in {"H", "HD", "HS"}:
            continue
        coords.append([float(line[i:i+8]) for i in (30, 38, 46)])
    xyz = np.asarray(coords, dtype=float)
    if not len(coords) or not np.isfinite(xyz).all():
        raise ValueError(f"Missing or invalid heavy atom coordinates in {path}")
    return xyz


def validate_receptor(path):
    """Check the coordinate frame inputs and surface preparation concerns for review."""
    xyz = heavy_coordinates(path)
    heavy_coordinates(path, hinge=True)
    lines = [line for line in Path(path).read_text().splitlines()
             if line.startswith(("ATOM  ", "HETATM"))]
    charges = np.asarray([float(line.split()[-2]) for line in lines])
    if not np.isfinite(charges).all():
        raise ValueError("Nonfinite receptor charges")
    notes = []
    if not charges.any():
        notes.append("All receptor partial charges are zero. Verify preparation and atom typing.")
    if any(line[17:20].strip() == "UNK" for line in lines):
        notes.append("Receptor has UNK records. Check hydrogen and residue assignments.")
    for note in notes:
        warnings.warn(note, RuntimeWarning, stacklevel=2)
    return xyz, notes


def read_pose(path, ligand, receptor):
    """Accept only complete Vina output with a finite score for each numbered mode."""
    expected = len(heavy_coordinates(ligand))
    scores = []
    active = False
    result = None
    atoms = 0
    for line in Path(path).read_text().splitlines():
        if line.startswith("MODEL"):
            if active or line.split()[1:] != [str(len(scores) + 1)]:
                raise ValueError("Invalid Vina model order")
            active, result, atoms = True, None, 0
        elif line.startswith("REMARK VINA RESULT:"):
            values = line.split(":", 1)[1].split()
            if not active or result is not None or not values:
                raise ValueError("Malformed Vina score")
            result = float(values[0])
        elif line.startswith(("ATOM  ", "HETATM")):
            if not active:
                raise ValueError("Atom outside Vina model")
            if line.split()[-1] not in {"H", "HD", "HS"}:
                if not np.isfinite([float(line[i:i+8]) for i in (30, 38, 46)]).all():
                    raise ValueError("Nonfinite docked atom")
                atoms += 1
        elif line.startswith("ENDMDL"):
            if not active or not atoms or result is None or not np.isfinite(result):
                raise ValueError("Vina model has no atoms or valid score")
            if atoms != expected:
                raise ValueError("Docked and input heavy atom counts differ")
            scores.append(result)
            active = False
    if active or not scores:
        raise ValueError("Incomplete Vina pose file")
    xyz = heavy_coordinates(path, first_pose=True)
    hinge = heavy_coordinates(receptor, hinge=True)
    distance = np.linalg.norm(xyz[:, None, :] - hinge[None, :, :], axis=2).min()
    return scores[0], len(scores), float(distance)
