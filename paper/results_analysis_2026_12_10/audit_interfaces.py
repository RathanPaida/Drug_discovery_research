"""Reproduce the saved-AD dimension mismatch and local hERG scaffold overlap."""
from pathlib import Path
import hashlib
import json
import pickle
import sys

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))
from tnk1.zoo.features import featurize
from tnk1.admet.admet import load_tdc
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

ad = pickle.loads((ROOT / 'data/processed/ad.pkl').read_bytes())
x, _ = featurize('ecfp4_count', ['CCO'])
error = None
try:
    ad.distances(x, x)
except ValueError as e:
    error = str(e)

# Explicitly select this repository's store, irrespective of caller environment.
import os
os.environ['TNK1_FEATURES_DIR'] = str(ROOT / 'data/features')
tr, va, te = load_tdc('Tox', 'hERG_Karim')
def scaffolds(df):
    return {MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(s)) for s in df.Drug}
train_scaffolds, test_scaffolds = scaffolds(tr), scaffolds(te)
paths = ['data/processed/ad.pkl', 'data/features/admet_7endpoints.parquet',
         'tnk1/admet/admet.py', 'tnk1/zoo/critic.py', 'tnk1/zoo/deployment.py',
         'rl_min/run_rl.py', 'scripts/export_selected_predictor.py', 'scripts/run_stage4b_stack.py']
r = {'saved_ad_shape': list(ad.Z.shape), 'zoo_latent_shape': list(x.shape),
     'dimension_mismatch_reproduced': error is not None, 'exception': error,
     'herg_rows': {'train': len(tr), 'validation': len(va), 'test': len(te)},
     'herg_test_scaffolds': len(test_scaffolds),
     'herg_test_scaffolds_shared_with_train': len(train_scaffolds & test_scaffolds),
     'source_sha256': {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in paths}}
(OUT / 'interface_checks.json').write_text(json.dumps(r, indent=2), encoding='utf-8')
print(json.dumps(r, indent=2))
