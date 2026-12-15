"""Compare novel, route-screened candidates with references using matched docking.

Produces a computational shortlist, not a claim of superior biological activity.
Does not prepare a receptor automatically or convert docking scores into measured Ki.
"""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import pandas as pd
import yaml


from tnk1.docking.validation import check_job, heavy_coordinates, validate_protocol, validate_receptor
from tnk1.utils.common import sha256_file, write_json_atomic
from tnk1.utils.validation import flags, numbers, require_columns


def screened_pool(campaign, protocol_path):
    manifest = json.loads((campaign / 'screen_inputs.json').read_text())
    if manifest.get('status') != 'ready' or manifest.get('protocol_sha256') != sha256_file(protocol_path):
        raise ValueError("Incomplete campaign or changed screening protocol")
    if (type(manifest['retro_max_steps']) is not int or manifest['retro_max_steps'] <= 0
            or not 0 <= manifest['retro_min_state_score'] <= 1):
        raise ValueError("Invalid route-screen settings")
    tables = []
    for algo, digest in sorted(manifest['tables'].items()):
        if not algo.isidentifier():
            raise ValueError("Invalid algorithm directory")
        path = campaign / algo / 'novel_route_screened_candidates.csv'
        if sha256_file(path) != digest:
            raise ValueError(f"Changed screening input: {path}")
        table = pd.read_csv(path)
        require_columns(table, ["canonical_smiles", "inchikey14", "inchikey", "R", "mu", "mu_sel",
                                "sa_score", "max_tanimoto_kinome788k", "n_steps", "state_score",
                                "route_method", "routes_json", "stock_name"])
        for key in ("novelty_fully_checked", "is_globally_novel", "retro_ok", "local_store_loaded",
                    "in_pubchem", "in_unichem", "in_local_store_exact", "in_local_store_skeleton"):
            require_columns(table, [key])
            table[key] = flags(table[key])
        table["R"] = numbers(table["R"], low=0, high=1)
        for key in ("mu", "mu_sel", "sa_score", "n_steps", "state_score"):
            table[key] = numbers(table[key])
        table["max_tanimoto_kinome788k"] = numbers(table.max_tanimoto_kinome788k, low=0, high=1)
        table['algorithm'] = algo
        tables.append(table)
    return (pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()), manifest


def route_evidence(row, manifest):
    if (not row.retro_ok or row.route_method != "aizynthfinder" or row.stock_name != "zinc"
            or not 1 <= row.n_steps <= manifest["retro_max_steps"] or row.n_steps % 1 != 0
            or row.state_score < manifest["retro_min_state_score"]):
        return []
    try:
        routes = json.loads(row.routes_json)
    except (TypeError, ValueError):
        return []
    from tnk1.active_learning.retro import has_route_tree
    if not has_route_tree(routes):
        return []
    return routes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--campaign', required=True)
    ap.add_argument('--protocol', default='configs/final_screen.yaml')
    a = ap.parse_args()
    root = Path(__file__).resolve().parent.parent
    protocol_path = Path(a.protocol)
    if not protocol_path.is_absolute(): protocol_path = root / protocol_path
    cfg = yaml.safe_load(protocol_path.read_text())
    validate_protocol(cfg)
    receptor = Path(cfg['receptor'])
    if not receptor.is_absolute(): receptor = root / receptor
    if not receptor.is_file(): raise FileNotFoundError(f'Prepared TNK1 receptor required: {receptor}')
    campaign = Path(a.campaign)
    pool, inputs = screened_pool(campaign, protocol_path)
    from tnk1.docking.paths import resolve_vina
    vina = resolve_vina()
    if inputs['receptor_sha256'] != sha256_file(receptor) or inputs['vina_sha256'] != sha256_file(vina):
        raise ValueError("Docking inputs changed after campaign preflight")
    from tnk1.docking.references import control_similarity, reference_panel, docking_controls
    config = yaml.safe_load((campaign / 'campaign.yaml').read_text())
    panel_path = Path(config['paths']['raw']) / 'reference_panel.csv'
    if inputs.get('reference_panel_sha256') != sha256_file(panel_path):
        raise ValueError("Changed or untracked reference panel. Rebuild the campaign inputs.")
    panel = reference_panel(panel_path)
    references = docking_controls(panel)
    check_job('screen', cfg['cpu_per_job'], cfg['seeds'][0])
    receptor_xyz, notes = validate_receptor(receptor)
    dest = campaign / 'final_screen'
    dest.mkdir(exist_ok=True)
    summary = dest / 'summary.json'
    write_json_atomic(summary, {'status': 'running'})
    empty = pd.DataFrame(columns=['canonical_smiles', 'rejection_reasons'])
    for name in ('ranked_candidates', 'candidate_audit'):
        empty.to_csv(dest / f'{name}.csv', index=False)
    for name in ('reference_docking', 'candidate_docking'):
        pd.DataFrame(columns=['compound_id', 'seed', 'docking_success']).to_csv(dest / f'{name}.csv', index=False)
    provenance = dict(protocol=cfg, receptor_warnings=notes,
                      reference_panel_sha256=inputs['reference_panel_sha256'],
                      reference_identities=dict(zip(panel.name, panel.inchikey)),
                      receptor_sha256=inputs['receptor_sha256'], vina_sha256=inputs['vina_sha256'],
                      inputs=inputs['tables'], failed_stages=inputs['failed_stages'])
    if pool.empty:
        write_json_atomic(summary, dict(provenance, status='partial' if inputs['failed_stages'] else 'complete',
                                        n_evaluated=0, n_selected=0, reason='No eligible screening inputs'))
        return int(bool(inputs['failed_stages']))
    from scripts.dock_40_molecules_tnk1 import run_docking_single
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    max_to_controls = control_similarity(panel)
    pool = pool.sort_values('R', ascending=False, kind='stable').reset_index(drop=True)

    def dock(cid, smi):
        rows = []
        for seed in cfg['seeds']:
            poses = dest / 'poses' / str(seed); poses.mkdir(parents=True, exist_ok=True)
            row = run_docking_single(cid, 'SCREEN', smi, receptor, vina, poses,
                                     cpu_per_job=cfg['cpu_per_job'], seed=int(seed))
            # Keep a score and a geometry heuristic; neither is an experimental Ki/H-bond.
            rows.append(row)
            if row['docking_success']:
                ligand_xyz = heavy_coordinates(poses / f'{cid}_docked.pdbqt', first_pose=True)
                distance = np.linalg.norm(ligand_xyz[:, None, :] - receptor_xyz[None, :, :], axis=2)
                row['min_heavy_atom_separation'] = float(distance.min())
                row['severe_clash'] = bool(distance.min() < cfg['min_heavy_atom_separation'])
        return rows
    controls = []
    for cid, _, smi in references: controls.extend(dock(cid, smi))
    pd.DataFrame(controls).to_csv(dest / 'reference_docking.csv', index=False)
    if not controls or not all(r['docking_success'] and not r['severe_clash'] for r in controls):
        write_json_atomic(summary, dict(provenance, status='failed', reason='Reference docking failed or clashed',
                                        failed_trials=sum(not r['docking_success'] for r in controls)))
        return 1
    reference_scores = pd.DataFrame(controls).groupby('compound_id').docking_affinity_kcal_mol
    if (reference_scores.std(ddof=0) > cfg['max_docking_std']).any():
        write_json_atomic(summary, dict(provenance, status='failed', reason='Unstable reference docking across seeds'))
        return 1
    reference = reference_scores.median().min()
    results, trials, poses_by_key = [], [], {}
    for i, row in pool.iterrows():
        record = row.to_dict(); reasons = []
        smi = row.canonical_smiles
        mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) and '.' not in smi else None
        if mol is None or not mol.GetNumHeavyAtoms() or any(a.GetAtomicNum() == 0 for a in mol.GetAtoms()):
            record['rejection_reasons'] = 'invalid_structure'; results.append(record); continue
        sim = max_to_controls(mol)
        record['max_similarity_to_controls'] = sim
        key = Chem.MolToInchiKey(mol)
        if not key or key != row.inchikey or key[:14] != row.inchikey14:
            reasons.append('identity_mismatch')
        if (not row.novelty_fully_checked or not row.is_globally_novel or not row.local_store_loaded
                or row.in_pubchem or row.in_unichem or row.in_local_store_exact or row.in_local_store_skeleton):
            reasons.append('novelty_unverified')
        if row.R <= 0:
            reasons.append('failed_gate')
        if float(row.max_tanimoto_kinome788k) >= cfg['max_reference_similarity'] or sim >= cfg['max_reference_similarity']:
            reasons.append('too_similar_to_reference_chemistry')
        if not np.isfinite(row.mu) or row.mu < cfg['min_predicted_pactivity']: reasons.append('predicted_potency')
        if not np.isfinite(row.mu_sel) or row.mu_sel < cfg['min_selectivity_margin']: reasons.append('predicted_selectivity')
        routes = route_evidence(row, inputs)
        if not routes: reasons.append('route_evidence_missing')
        record['scaffold'] = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
        if not reasons:
            if key not in poses_by_key:
                cid = f'NOVEL-{i:05d}'
                ds = dock(cid, smi)
                poses_by_key[key] = cid, ds
                trials.extend(ds)
            cid, ds = poses_by_key[key]
            record['pose_id'] = cid
            if not all(r['docking_success'] for r in ds): reasons.append('docking_failed')
            else:
                scores = np.array([r['docking_affinity_kcal_mol'] for r in ds])
                record.update(docking_median=float(np.median(scores)), docking_std=float(scores.std()),
                              improvement_over_best_reference=float(reference - np.median(scores)), pose_id=cid)
                record['ligand_efficiency'] = float(-np.median(scores) / mol.GetNumHeavyAtoms())
                if record['ligand_efficiency'] < cfg['min_ligand_efficiency']: reasons.append('size_driven_docking_score')
                if any(r.get('severe_clash', True) for r in ds): reasons.append('severe_pose_clash')
                if record['improvement_over_best_reference'] < cfg['min_docking_improvement']: reasons.append('reference_comparison')
                if record['docking_std'] > cfg['max_docking_std']: reasons.append('unstable_docking')
            route_file = f'{cid}_{row.algorithm}_{i}_routes.json'
            (dest / route_file).write_text(json.dumps(routes, indent=2))
            record['route_file'] = route_file
        record['rejection_reasons'] = ';'.join(reasons); results.append(record)
    audit = pd.DataFrame(results)
    audit.to_csv(dest / 'candidate_audit.csv', index=False)
    if trials:
        pd.DataFrame(trials).to_csv(dest / 'candidate_docking.csv', index=False)
    failed = sum(not trial['docking_success'] for trial in trials)
    selected = audit[audit.rejection_reasons == ''].copy()
    if len(selected):
        selected = selected.sort_values(['docking_median', 'n_steps', 'sa_score'])
        selected = selected.drop_duplicates('inchikey14')
        selected = selected.groupby('scaffold', sort=False).head(cfg['max_per_scaffold']).head(cfg['max_final_candidates'])
    selected.to_csv(dest / 'ranked_candidates.csv', index=False)
    write_json_atomic(summary, dict(provenance, status='partial' if failed or inputs['failed_stages'] else 'complete',
                                     n_evaluated=len(audit), n_selected=len(selected), failed_trials=failed,
                                     best_reference_median=float(reference),
                                     interpretation='Computational screen only. Inhibition and global novelty remain unverified.'))
    return int(bool(failed or inputs['failed_stages']))

if __name__ == '__main__': raise SystemExit(main())
