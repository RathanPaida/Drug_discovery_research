"""CPU integration smoke test on real frozen TNK1/TNK2 rows; not a research benchmark.

Fits small forests on a capped panel in a separate directory, optionally selects
a tiny classical library, and checks scoring, calibration, applicability and selectivity.
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tnk1.context import Ctx
from tnk1.zoo.production import save_bundle
from tnk1.zoo.deployment import load_scoring_stack
from tnk1.uq.decomposition import decompose
from tnk1.baselines.features import morgan_count
from tnk1.selectivity.selectivity import selectivity_stats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config'); ap.add_argument('--version', default='v3')
    ap.add_argument('--out', default='runs/reliability_smoke')
    ap.add_argument('--backend', choices=['zoo', 'selected'], default='zoo')
    a = ap.parse_args()
    C = Ctx(a.config, a.version, 'cpu')
    original_proc = C.proc
    dest = Path(a.out).resolve()
    if dest.exists() and any(dest.iterdir()):
        raise ValueError('Smoke output must be a new empty directory')
    if dest == original_proc.resolve() or original_proc.resolve() in dest.parents:
        raise ValueError('Smoke output must be outside the production processed directory')
    dest.mkdir(parents=True, exist_ok=True)
    off = C.cfg['targets']['tnk2']
    target = C.df[C.df.uniprot_id == C.tnk1]
    other = C.df[(C.df.uniprot_id == off) & (C.df.censored == 0)]
    other = other.sample(min(120, len(other)), random_state=42)
    C.df = pd.concat([target, other], ignore_index=True)
    C.proc = dest / 'processed'; C.proc.mkdir(exist_ok=True)
    C.cfg['offtarget_panel'] = [off]
    C.cfg['critic'] = {'backend': a.backend, 'zoo_model': 'rf_fp',
                       'zoo_params': {'n_estimators': 16, 'n_jobs': 2},
                       'min_rows': 10, 'calibration_fraction': .25, 'seed': 42,
                       'selected_models': ['mean_baseline', 'knn_tanimoto'], 'tune': False}
    C.cfg.setdefault('data', {})['validation_smoke_only'] = True
    save_bundle(C, a.backend)
    nested_rows = 0
    if a.backend == 'selected':
        from tnk1.zoo.selection import nested_evaluate
        from tnk1.zoo.benchmark import folds_from_splits
        dev = C.tnk1_rows(C.dev_keys, censored=False)
        folds = folds_from_splits(C.splits, dev.inchikey_block1.values)
        pred, _, _ = nested_evaluate(dev.smiles.values, dev.pact.values, dev.scaffold.values,
            C.cfg['critic']['selected_models'], folds=[(f.train, f.test) for f in folds], tune=False)
        assert np.isfinite(pred).all()
        nested_rows = len(pred)
    predictor, calibrator, ad = load_scoring_stack(C)
    test = C.tnk1_rows(C.test_keys, censored=False).head(12)
    smiles = list(test.smiles)
    if not smiles:
        raise ValueError('No held-out rows available for the smoke test')
    mu, lv = predictor.predict_members(smiles, [C.tnk1, off])
    d = decompose(mu[..., 0], lv[..., 0])
    lo, hi = calibrator.interval(d['mu'], d['sigma_tot'])
    distances, _ = ad.distances(predictor.latent(smiles), morgan_count(smiles))
    sel = selectivity_stats(mu[..., 0], mu[..., 1:], joint_members=False)
    assert all(np.isfinite(x).all() for x in (mu, lv, lo, hi, distances, sel['sigma_sel']))
    assert (lo <= hi).all()
    report = {'status': 'passed', 'purpose': 'interface smoke test, NOT performance evidence',
              'dataset_sha256': C.sha, 'backend': a.backend, 'rows_scored': len(smiles),
              'nested_rows_checked': nested_rows,
              'panel': [C.tnk1, off], 'sampled_offtarget_rows': len(other),
              'ad_dimensions': ad.Z.shape[1], 'calibration_q': calibrator.q,
              'all_outputs_finite': True}
    (dest / 'report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
