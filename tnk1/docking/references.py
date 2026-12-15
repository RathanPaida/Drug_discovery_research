"""One reference panel shared by data preparation, scoring and docking."""
from pathlib import Path

import pandas as pd

DEFAULT_PANEL = Path(__file__).resolve().parents[2] / "data" / "raw" / "reference_panel.csv"

# Pinned independently of the input CSV. Sources are listed in docs/TNK1_SCREENING_STUDY.md.
EXPECTED = {
    "dasatinib": "ZBNZXTGUTAYRHI-UHFFFAOYSA-N",  # ChEBI 49375
    "bosutinib": "UBPYILGKFZZVDX-UHFFFAOYSA-N",  # PubChem 5328940
    "tp-0903": "YUAALFPUEOYPNX-UHFFFAOYSA-N",    # Dubermatinib, PubChem 56839178
}


def reference_panel(path=DEFAULT_PANEL):
    from rdkit import Chem

    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if not {"name", "smiles"}.issubset(df):
        raise ValueError(f"Missing reference columns in {path}")
    df["name"] = df.name.str.strip().str.lower()
    if not df.name.is_unique or set(df.name) != set(EXPECTED):
        raise ValueError(f"Expected one row per reference compound in {path}")
    for row in df.itertuples():
        mol = Chem.MolFromSmiles(row.smiles)
        if mol is None or Chem.MolToInchiKey(mol) != EXPECTED[row.name]:
            raise ValueError(f"Reference identity mismatch for {row.name} in {path}")
    df["inchikey"] = df.name.map(EXPECTED)
    return df.set_index("name").loc[list(EXPECTED)].reset_index()


def control_similarity(panel):
    """Return a maximum-similarity function for the validated panel."""
    from rdkit import Chem, DataStructs
    from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

    gen = GetMorganGenerator(radius=2, fpSize=2048)
    refs = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in panel.smiles]

    def maximum(mol):
        return max(DataStructs.BulkTanimotoSimilarity(gen.GetFingerprint(mol), refs))

    return maximum


def docking_controls(panel):
    return [("CTRL_" + row.name.upper().replace("-", ""), "CONTROL", row.smiles)
            for row in panel.itertuples()]
