"""Read-only audit of existing results; writes only this directory's audit artifacts.

Run from any directory: python <path>/audit_results.py
Registry fields are historical records, not fresh online verification.
"""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd
from scipy import stats
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
RDLogger.DisableLog('rdApp.warning')
manifest = {}


def record(path):
    p = ROOT / path
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    manifest[path] = h.hexdigest()
    return p


def csv(path):
    return pd.read_csv(record(path))


def canonical(s):
    m = Chem.MolFromSmiles(s)
    return Chem.MolToSmiles(m) if m else None


def corr(x, y):
    r = stats.spearmanr(x, y)
    return {'rho': float(r.statistic), 'p_exploratory': float(r.pvalue)}


def partial_rank(x, y, controls):
    # Descriptive sensitivity analysis, not causal identification.
    x, y = stats.rankdata(x), stats.rankdata(y)
    z = np.column_stack([np.ones(len(x))] + [stats.rankdata(c) for c in controls])
    rx = x - z @ np.linalg.lstsq(z, x, rcond=None)[0]
    ry = y - z @ np.linalg.lstsq(z, y, rcond=None)[0]
    return float(stats.pearsonr(rx, ry).statistic)


result = {'scope': 'Local saved artifacts, audited 2026-12-10; no training or fresh registry query'}
folds = csv('runs/archive/hpc_export/runs/critic_comparison.csv')
wide = folds.pivot(index='fold', columns='model', values='rmse')
result['critic_v3'] = {
    'fold_means': folds.groupby('model')[['rmse', 'mae', 'spearman']].mean().to_dict('index'),
    'n_oof': int(folds.query("model == 'RF'")['n'].sum()),
    'rf_rmse_wins': int((wide.RF < wide.DeepEnsemble).sum()),
    'rf_fold_wilcoxon_p': float(stats.wilcoxon(wide.RF, wide.DeepEnsemble).pvalue),
    'rf_relative_rmse_reduction': float(1 - wide.RF.mean() / wide.DeepEnsemble.mean()),
}
result['uq_saved_tables'] = {}
for path in ['runs/stage4_uq_comparison.csv', 'runs/archive/hpc_export/runs/stage4_uq_comparison.csv']:
    df = csv(path)
    result['uq_saved_tables'][path] = df.rename(columns={df.columns[0]: 'model'}).to_dict('records')

cur = csv('data/features/tnk1_curated.csv')
exact = cur[cur.is_censored == 0]
result['target_data'] = {'rows': len(cur), 'exact': len(exact),
                         'censored': int(cur.is_censored.sum()),
                         'exact_activity_types': exact.activity_type.value_counts().to_dict()}
nov = csv('runs/cycle_01/novelty_verification_results.csv')
dock = csv('runs/cycle_01/docking_results_40_compounds.csv')
pool = csv('runs/stage7_scored_candidates.csv')
controls = pd.read_json(record('runs/cycle_01/docking_controls.json'))
joined = dock.merge(nov, on='compound_id', validate='one_to_one', suffixes=('_dock', '_nov'))
assert all(canonical(a) == canonical(b) for a, b in zip(joined.canonical_smiles_dock, joined.canonical_smiles_nov))
aff = 'docking_affinity_kcal_mol'
result['docking'] = {
    'n': len(dock), 'success': int(dock.docking_success.sum()),
    'mean': float(dock[aff].mean()), 'sd': float(dock[aff].std()),
    'best': float(dock[aff].min()), 'hinge_contacts': int(dock.hinge_contact.sum()),
    'control_mean': float(controls[aff].mean()), 'control_best': float(controls[aff].min()),
    'n_better_than_best_control': int((dock[aff] < controls[aff].min()).sum()),
    'potency_vs_docking': corr(joined.predicted_pic50, joined[aff]),
    'reward_vs_docking': corr(joined.reward_pharmacology, joined[aff]),
    'sa_vs_docking': corr(joined.sa_score, joined[aff]),
    'mw_vs_docking': corr(joined.mol_weight, joined[aff]),
    'reward_vs_docking_partial_rank_sa': partial_rank(joined.reward_pharmacology, joined[aff], [joined.sa_score]),
    'reward_vs_docking_partial_rank_sa_mw_clogp': partial_rank(joined.reward_pharmacology, joined[aff], [joined.sa_score, joined.mol_weight, joined.clogp]),
    'interpretation': 'Docking scores and exploratory correlations; no measured binding or causal confounding established',
}
pool_can = set(pool.smiles.map(canonical))
result['selectivity'] = {
    'pool_n': len(pool), 'pool_negative': int((pool.mu_sel < 0).sum()),
    'pool_max': float(pool.mu_sel.max()), 'pool_median': float(pool.mu_sel.median()),
    'pool_at_least_1p5': int((pool.mu_sel >= 1.5).sum()),
    'docked_n': len(nov), 'docked_negative': int((nov.pred_mu_sel < 0).sum()),
    'docked_max': float(nov.pred_mu_sel.max()),
    'docked_at_least_1p5': int((nov.pred_mu_sel >= 1.5).sum()),
    'canonical_overlap_docked_pool': sum(canonical(s) in pool_can for s in nov.canonical_smiles),
}
result['historical_registry_record'] = {
    'pubchem_matches': int(nov.in_pubchem.sum()), 'unichem_matches': int(nov.in_unichem.sum()),
    'fully_checked_recorded': int(nov.novelty_fully_checked.sum()),
    'stored_mean_max_tanimoto': float(nov.max_tanimoto_kinome788k.mean()),
    'distinct_murcko_scaffolds': len({MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(s)) for s in nov.canonical_smiles}),
    'fresh_online_verification': False,
}
print('Numeric audit complete; checking local chemical novelty.', flush=True)
from tnk1.novelty.verifier import NoveltyVerifier
verifier = NoveltyVerifier(ROOT / 'data/features')
verifier.require_stores()
for path in ['data/features/unique_molecules_788k.parquet', 'data/features/unique_molecules_fingerprints_2048bit.npz', 'data/features/tnk1_curated.parquet']:
    record(path)
local = [verifier.check_local(Chem.MolToInchiKey(Chem.MolFromSmiles(s))) for s in nov.canonical_smiles]
sim = verifier.compute_max_tanimoto(list(nov.canonical_smiles))
result['fresh_local_novelty'] = {
    'stores': verifier.store_status, 'reference_fingerprint_rows': len(verifier.packed_fps),
    'exact_matches': sum(x['in_local_exact'] for x in local),
    'connectivity_matches': sum(x['in_local_skeleton'] for x in local),
    'mean_max_tanimoto': float(sim.mean()), 'peak_max_tanimoto': float(sim.max()),
    'close_analogs_at_least_0p85': int((sim >= .85).sum()),
    'max_difference_from_rounded_saved': float(np.max(np.abs(sim - nov.max_tanimoto_kinome788k))),
}
pd.DataFrame({'compound_id': nov.compound_id, 'max_tanimoto_recomputed': sim}).to_csv(OUT / 'local_novelty_recomputed.csv', index=False)
master = json.loads((ROOT / 'paper/results_analysis_2026_12_07/results_master.json').read_text())
result['previous_audit_input_hashes_match'] = {
    e['path']: manifest.get(e['path'], hashlib.sha256((ROOT / e['path']).read_bytes()).hexdigest()) == e['sha256']
    for e in master['t1_inputs']
}
result['input_sha256'] = manifest
(OUT / 'audit_metrics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
print(json.dumps({k:v for k,v in result.items() if k not in ['input_sha256', 'uq_saved_tables']}, indent=2))
