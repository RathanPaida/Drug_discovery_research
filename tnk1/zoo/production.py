"""Fit and load immutable, critic-specific scoring artifacts.

Calibration scaffolds and test compounds are excluded from all panel fits.
Coverage is empirical under scaffold shift; no exchangeability guarantee is claimed.
"""
import hashlib
import json
import pickle
from uuid import uuid4
import numpy as np
from ..data.splits import scaffold_holdout
from ..uq.applicability import ApplicabilityDomain
from ..uq.calibration import Calibrator, conformal_quantile
from .scoring import applicability_inputs, predict_panel, validate_stack

SCHEMA = 3


def identity(C, backend):
    from importlib.metadata import version, PackageNotFoundError
    versions = {}
    for package in ('numpy', 'scikit-learn', 'rdkit'):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = 'unavailable'
    critic = dict(C.cfg.get('critic', {})); critic['backend'] = backend
    return {'schema': SCHEMA, 'backend': backend, 'version': C.version, 'dataset_sha256': C.sha,
            'splits_sha256': hashlib.sha256(json.dumps(C.splits, sort_keys=True).encode()).hexdigest(),
            'critic': critic, 'target': C.tnk1, 'panel': list(C.cfg['offtarget_panel']),
            'alpha': C.cfg['uq']['alpha'],
            'ad': {k: C.cfg['uq'].get(k) for k in ('ad_k', 'ad_percentile')},
            'model_source_sha256': source_hash(), 'software_versions': versions,
            'data_policy': C.cfg.get('data', {}), 'split_policy': C.cfg.get('splits', {})}


def source_hash():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    h = hashlib.sha256()
    h.update((root / 'context.py').read_bytes())
    h.update((root / 'data' / 'splits.py').read_bytes())
    for folder in ('zoo', 'uq', 'ensembles', 'baselines', 'selectivity'):
        for p in sorted((root / folder).glob('*.py')):
            h.update(p.relative_to(root).as_posix().encode()); h.update(p.read_bytes())
    return h.hexdigest()


def scoring_contract(predictor, cal, ad):
    """Describe the actual target inputs, separately from the off-target panel."""
    from .deployment import SelectedPredictor
    from .critic import StackedCritic
    if isinstance(predictor, SelectedPredictor):
        critic = 'selected:' + predictor.bundle['dsl'].chosen_
        panel = predictor.neural
    elif isinstance(predictor, StackedCritic):
        critic = 'zoo_stack:' + '+'.join(predictor.model_names)
        panel = predictor
    else:
        critic = 'zoo:' + predictor.model_name
        panel = predictor
    return {'critic_id': critic, 'target': predictor.target,
            'target_inputs': [[m.name, m.rep] for m in predictor.ad_members],
            'panel_inputs': [[m.name, m.rep] for m in panel.ad_members],
            'latent_dim': ad.Z.shape[1], 'fp_dim': ad.FP.shape[1],
            'fingerprint': 'ecfp4_count', 'reference_rows': len(ad.Z),
            'scale': 'decompose.sigma_tot', 'tau': cal.tau, 'q': cal.q}


def fit_bundle(C, backend):
    from .critic import ZooCritic, StackedCritic
    from .deployment import SelectedPredictor
    from .selection import fit_library
    if backend not in ('selected', 'zoo', 'zoo_stack'):
        raise ValueError('Production export supports selected, zoo, or zoo_stack')
    crit = C.cfg.get('critic', {})
    seed = int(crit.get('seed', 42))
    t = C.tnk1_rows(C.dev_keys, censored=False).reset_index(drop=True)
    hold = scaffold_holdout(t.scaffold.values, float(crit.get('calibration_fraction', .25)), seed)
    train, cal_rows = t[~hold], t[hold]
    alpha = float(C.cfg['uq']['alpha'])
    if len(cal_rows) < int(np.ceil(1 / alpha) - 1) or train.scaffold.nunique() < 4:
        raise ValueError('Too few calibration rows or training scaffolds for a production bundle')
    # Exclude full held-out scaffolds from every kinase, not only TNK1 labels.
    test_scaffolds = set(C.df.loc[C.df.inchikey_block1.isin(C.test_keys), 'scaffold'])
    if set(t.scaffold) & test_scaffolds or set(t.inchikey_block1) & set(C.test_keys):
        raise ValueError('Development and test structures/scaffolds overlap')
    blocked = set(cal_rows.scaffold) | test_scaffolds
    panel_train = C.kinome_train_df()
    panel = [C.tnk1] + list(C.cfg['offtarget_panel'])
    # Use exactly the AD reference rows for the primary fit, even if the
    # kinome table contains additional target rows outside the frozen split.
    panel_train = panel_train[~panel_train.scaffold.isin(blocked)
                              & ~panel_train.inchikey_block1.isin(cal_rows.inchikey_block1)
                              & ((panel_train.uniprot_id != C.tnk1)
                                 | panel_train.inchikey_block1.isin(train.inchikey_block1))]
    # A run may explicitly quarantine one audited, unparseable panel row.
    # The critic config is part of the bundle identity. Never edit the frozen table.
    quarantine = crit.get('invalid_panel_row')
    if quarantine is not None:
        from rdkit import Chem
        uid, smiles = quarantine['uniprot_id'], quarantine['smiles']
        mask = (panel_train.uniprot_id.eq(uid) & panel_train.smiles.eq(smiles)
                & panel_train.censored.eq(0))
        if (uid not in panel[1:] or uid == C.tnk1 or mask.sum() != 1
                or Chem.MolFromSmiles(smiles) is not None):
            raise ValueError('Expected one unparseable off-target row for quarantine')
        panel_train = panel_train.loc[~mask]
        print(f'Quarantined one invalid {uid} row from panel training', flush=True)
    common = {'min_rows': int(crit.get('min_rows', 30)), 'seed': seed,
              'rep': crit.get('zoo_rep')}
    if backend == 'zoo_stack':
        predictor = StackedCritic(models=tuple(crit.get('zoo_models', ('rf_fp', 'gp_tanimoto'))),
                                 stacker=crit.get('zoo_stacker', 'nnls'), **common).fit(panel_train, panel, tnk1=C.tnk1)
    else:
        predictor = ZooCritic(model=crit.get('zoo_model', 'rf_fp'),
                              params=crit.get('zoo_params'),
                              aleatoric=crit.get('zoo_aleatoric', 'residual'), **common).fit(panel_train, panel, tnk1=C.tnk1)
    selection = None
    if backend == 'selected':
        names = crit.get('selected_models', ['rf_fp', 'extratrees', 'gp_tanimoto'])
        library = fit_library(train.smiles.values, train.pact.values, train.scaffold.values,
                              names, seed=seed, metric=crit.get('selection_metric', 'rmse'),
                              tune=crit.get('tune', True))
        selection = library.selection_report
        predictor = SelectedPredictor({'names': library.names, 'members': library.members,
                                       'dsl': library.dsl, 'residual_sd': library.residual_sd},
                                      predictor, C.tnk1)
    _, d = predict_panel(predictor, list(cal_rows.smiles), panel)
    calibrator = Calibrator(alpha)
    # One untouched calibration set; no reuse for tuning or temperature fitting.
    calibrator.tau = 1.0
    calibrator.q = conformal_quantile(cal_rows.pact.values, d['mu'], d['sigma_tot'], alpha, strict=True)
    ad = ApplicabilityDomain(C.cfg['uq']['ad_k'], C.cfg['uq']['ad_percentile']).fit(
        *applicability_inputs(list(train.smiles), predictor))
    ad.distances(*applicability_inputs(list(cal_rows.smiles), predictor))
    validate_stack(C, predictor, calibrator, ad)
    # Separate fits can have identical dimensions, configuration and dataset.
    predictor.bundle_id = calibrator.bundle_id = ad.bundle_id = uuid4().hex
    meta = identity(C, backend)
    meta.update(bundle_id=predictor.bundle_id, scoring=scoring_contract(predictor, calibrator, ad),
                train_keys=sorted(set(train.inchikey_block1)),
                calibration_keys=sorted(set(cal_rows.inchikey_block1)),
                calibration_scaffolds=sorted(set(cal_rows.scaffold)),
                label_semantics='pooled pActivity; not assay-specific pIC50',
                activity_types=(t.standard_type.value_counts().to_dict() if 'standard_type' in t else {}),
                selection=selection, calibration_n=len(cal_rows),
                uncertainty_note='Held-out scaffold residual calibration of deployed total scale; empirical under shift',
                selectivity_note='Marginal uncertainty penalty; no artificial cross-target member covariance')
    return {'metadata': meta, 'predictor': predictor, 'calibrator': calibrator, 'ad': ad}


def save_bundle(C, backend):
    bundle = fit_bundle(C, backend)
    C.proc.mkdir(parents=True, exist_ok=True)
    path = C.proc / f'{backend}_bundle.pkl'
    temp = path.with_suffix('.tmp')
    with temp.open('wb') as f:
        pickle.dump(bundle, f)
    temp.replace(path)
    path.with_suffix('.json').write_text(json.dumps(bundle['metadata'], indent=2), encoding='utf-8')
    return path


def load_bundle(C, backend):
    path = C.proc / f'{backend}_bundle.pkl'
    if not path.exists():
        raise FileNotFoundError(f'{path} missing. Run scripts/export_selected_predictor.py '
                                f'--version {C.version} --backend {backend} with the same config.')
    try:
        with path.open('rb') as f:
            bundle = pickle.load(f)
    except (pickle.UnpicklingError, EOFError) as exc:
        raise ValueError(f'Invalid critic bundle {path}; re-export before scoring') from exc
    if not isinstance(bundle, dict) or not isinstance(bundle.get('metadata'), dict):
        raise ValueError('Invalid critic bundle metadata; re-export before scoring')
    meta = bundle['metadata']
    expected = identity(C, backend)
    mismatch = [k for k, v in expected.items() if meta.get(k) != v]
    for name in ('predictor', 'calibrator', 'ad'):
        if not meta.get('bundle_id') or getattr(bundle.get(name), 'bundle_id', None) != meta['bundle_id']:
            mismatch.append(name)
    if mismatch:
        raise ValueError(f'Critic bundle mismatch ({", ".join(mismatch)}); re-export before scoring')
    predictor, cal, ad = bundle['predictor'], bundle['calibrator'], bundle['ad']
    if meta.get('scoring') != scoring_contract(predictor, cal, ad) or predictor.target != C.tnk1:
        raise ValueError('Critic bundle mismatch in representation or calibration; re-export before scoring')
    validate_stack(C, predictor, cal, ad)
    return bundle
