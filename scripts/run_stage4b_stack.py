"""Nested scaffold evaluation of a classical model/stack selection procedure.

Every outer fold refits base models, hyperparameters and the combiner using only
its training scaffolds. Global OOF tables are never reused as validation features.
Neural OOF predictions cannot be safely nested without refitting the neural model;
compare them separately on the same frozen outer splits.
"""
import argparse
import json
import pickle
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tnk1.context import Ctx
from tnk1.zoo.selection import fit_library, nested_evaluate
from tnk1.zoo.benchmark import folds_from_splits
from tnk1.uq.metrics import full_report
from tnk1.utils.common import sha256_file


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config')
    ap.add_argument('--version', default='v3')
    ap.add_argument('--models', help='Comma-separated prespecified classical library')
    ap.add_argument('--metric', choices=['rmse', 'mae', 'spearman'])
    ap.add_argument('--seed', type=int)
    ap.add_argument('--out')
    ap.add_argument('--no-tune', action='store_true', help='Fixed registry defaults; record as an ablation')
    a = ap.parse_args(argv)
    C = Ctx(a.config, a.version, 'cpu')
    crit = C.cfg.get('critic', {})
    metric = a.metric or crit.get('selection_metric', 'rmse')
    seed = a.seed if a.seed is not None else crit.get('seed', 42)
    tune = not a.no_tune and crit.get('tune', True)
    t = C.tnk1_rows(C.dev_keys, censored=False).reset_index(drop=True)
    names = (a.models.split(',') if a.models else
             C.cfg.get('critic', {}).get('selected_models', ['rf_fp', 'extratrees', 'gp_tanimoto']))
    names = [n.strip() for n in names]
    folds = folds_from_splits(C.splits, t.inchikey_block1.values)
    options = dict(seed=seed, metric=metric, tune=tune)
    pred, fold_id, reports = nested_evaluate(
        t.smiles.values, t.pact.values, t.scaffold.values, names,
        folds=[(f.train, f.test) for f in folds], **options)
    fitted = fit_library(t.smiles.values, t.pact.values, t.scaffold.values, names, **options)
    stem = Path(a.out) if a.out else C.runs / 'stage4b_stack'
    stem.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({'row': np.arange(len(t)), 'key': t.inchikey_block1, 'y': t.pact.to_numpy(dtype=float),
                  'stacked': pred, 'assay': t.standard_type, 'scaffold': t.scaffold,
                  'fold': np.asarray([f.fold for f in folds])[fold_id]}).to_csv(f'{stem}_oof.csv', index=False)
    report = {'dataset_sha256': C.sha, 'version': a.version, 'models': names,
              'split_sha256': sha256_file(C.proc / f'splits_{a.version}.json'),
              'oof_sha256': sha256_file(f'{stem}_oof.csv'), 'final_test_used': False,
              'metric': metric, 'seed': seed, 'tune': tune, 'n_rows': len(t), 'n_models': len(names),
              'evaluation': 'Fully nested scaffold refitting of the entire classical selection procedure',
              'nested_report': full_report(t.pact.values, pred),
              'outer_folds': reports, 'discrete_super_learner': fitted.selection_report,
              'note': 'Internal selection risk is not test performance. Production export reserves independent calibration scaffolds.'}
    Path(f'{stem}.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    # Compatibility artifact for inspection; production export deliberately reselects
    # without using its reserved calibration labels, rather than deploying this object.
    (C.proc / 'stack.pkl').write_bytes(pickle.dumps(
        {'dsl': fitted.dsl, 'names': names, 'metric': metric,
         'dataset_sha256': C.sha, 'purpose': 'development-selection inspection only'}))
    print(json.dumps(report['nested_report'], indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
