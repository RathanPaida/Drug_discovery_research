# Single-source layout — 13 December 2026

The main checkout is the only maintained implementation. Local runs, Slurm jobs,
tests and the optional notebook use the same packages and scripts.

## Consolidation performed

- Removed 203 byte-identical duplicate files (398.1 MiB) after SHA-256 comparison
  with their retained canonical files, including mirrored code and copied inputs.
- Moved unique HPC scripts, profiles and resource-cap tests into the main layout.
- Retained the unique ChEMBL 37 feature table and build record in `data/features/`.
- Preserved HPC result tables, logs, feature-manifest provenance and stage state
  separately under `runs/archive/hpc_export/`.
- Archived 57 historical/reference files, including all three executed legacy
  notebooks and the unrelated GAMA submission. Archive contents were hash-verified
  before their active copies were removed.
- Replaced old notebook implementations with one launcher. Removed the redundant
  `setup.py` shim; packaging metadata lives in `pyproject.toml`.
- Centralized the legacy fitted-member adapter's prediction logic while retaining
  its pickle import name, and removed an unused panel helper.

## Path changes

Paths are relative to the checkout root.

| Previous location | Current location |
|---|---|
| GPU copies of `tnk1/`, `rl_min/`, `scripts/`, `tests/` | Corresponding root directories |
| `TO_RUN_ON_GPU/hpc/` | `hpc/` |
| `TO_RUN_ON_GPU/configs/hpc*.yaml` | `configs/hpc*.yaml` |
| `TO_RUN_ON_GPU/results_hpc/` | `runs/archive/hpc_export/` |
| GPU `runs/pipeline/state.json` | `runs/archive/hpc_export/pipeline_state.json` |
| GPU subset feature manifest | `runs/archive/hpc_export/feature_manifest.json` |
| `NEW_DATA/` | `data/raw/acquisition_2026_11_23/` |
| `envs/tnk1-*.yml` | `configs/environments/tnk1-*.yml` |
| Root professor briefings/result reports | `docs/reports/` |
| Root master documents/manuals | `docs/reference/` |
| Root `CHANGES_V2.md`, `CHANGES_V3.md` | `docs/archive/` |
| Old notebooks/generator/launcher and GAMA reference | `docs/archive/legacy_interfaces_2026_12_13.zip` |

The [machine-readable manifest](maintenance/consolidation_2026_12_13.json) records
individual moves, duplicate destinations and hashes. Historical result JSONs may
retain original path strings; the migration mapping explains their current
locations. Reanalysis scripts read the relocated result tables.

## Maintenance

Edit code once, run the single test suite, then use `scripts/package_hpc.py` to
build an upload artifact. `dist/` archives are generated deliverables, not another
maintained source tree. See [the runbook](RUNBOOK.md).

Raw acquisitions, distinct experiment records and deliberately isolated experiment
input snapshots remain intact. Similarly named Python package initialization files
are necessary package boundaries, not redundant source mirrors.

Feature lookup now uses `data/features/` or the explicit `TNK1_FEATURES_DIR`
override. Removed legacy/current-directory fallbacks cannot silently select a
second dataset copy.

## Validation

- 729 offline tests passed; 2 network/slow tests were deselected.
- All 12 manifest-listed feature files passed size and SHA-256 verification.
- All 62 relocated historical/data files and all 57 legacy archive entries
  matched their recorded original hashes.
- The deployment archive test confirmed one canonical copy of the code and no
  previous run state or runtime environment.
- Every HPC shell script passed `bash -n`; no Slurm jobs were submitted.
- A wheel built successfully from `pyproject.toml` without `setup.py`.
- Current guide links resolved, and no byte-identical nontrivial source files
  remained across the active packages, scripts, tests and HPC directories.

## Remaining local cleanup

Windows blocked deletion of a binary in the copied, unused Python environment.
Elevated deletion was declined, so remaining files in `TO_RUN_ON_GPU/envs/` were
left in place. No subsequent deletion was attempted there. The active pipeline
and deployment packager do not use or include that directory. It is the only
retained part of the former deployment source tree.
