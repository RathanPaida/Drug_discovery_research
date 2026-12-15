"""Local fingerprint similarity only. No external lookups or edits to a cycle contract."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tnk1.docking.paths import cycle_paths
from tnk1.utils.validation import require_columns


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--cycle", type=int, default=1)
    source.add_argument("--contract", type=Path)
    parser.add_argument("--outdir", type=Path)
    args = parser.parse_args(argv)
    path = args.contract
    if path is None:
        paths = cycle_paths(args.cycle)
        path = paths["contract_fallback"] if paths["contract_fallback"].is_file() else paths["contract"]
    output = (args.outdir or path.parent) / "local_similarity_788k.csv"
    if output.resolve() == path.resolve():
        parser.error("Choose a different --outdir to preserve the input")
    table = pd.read_csv(path)
    require_columns(table, ["compound_id", "canonical_smiles"])
    if table.empty or table.compound_id.isna().any() or not table.compound_id.is_unique:
        parser.error("Expected a nonempty contract with unique compound IDs")
    from tnk1.novelty.verifier import NoveltyVerifier
    verifier = NoveltyVerifier()
    verifier.require_stores()
    smiles = table.canonical_smiles.tolist()
    keys = [verifier.smiles_to_inchikey(s)[0] for s in smiles]
    if not all(keys) or ("inchikey" in table and keys != table.inchikey.tolist()):
        parser.error("Invalid or mismatched candidate identity")
    values = verifier.compute_max_tanimoto(smiles)
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("Incomplete local similarity scan")
    results = table[["compound_id", "canonical_smiles"]].copy()
    results["inchikey"] = keys
    results["max_tanimoto_kinome788k"] = values
    output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output, index=False)
    print(f"{len(values)} compounds, mean max Tanimoto {values.mean():.3f}, "
          f"{int((values >= .85).sum())} at or above 0.85. Saved {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
