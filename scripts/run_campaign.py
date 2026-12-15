"""Complete isolated HPC experiment: all models, stackers, fine-tunes and RL objectives.
No docking or wet-lab activity is inferred from a generated candidate.
"""
import argparse, hashlib, json, os, shutil, subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import yaml
import numpy as np
from tnk1.utils.common import load_config, sha256_file, write_json_atomic
from tnk1.zoo import REGISTRY, available
from rl_min.algos import ALGOS

STAGES = ['baselines', 'store', 'ens', 'oof', 'calibrate', 'critic', 'zoo',
          'stack', 'retrieval', 'taskselect', 'transfer', 'ablate', 'compare', 'admet', 'selectivity', 'prior']

MODEL_STAGES = [s for s in STAGES if s not in {'compare', 'admet', 'selectivity', 'prior'}]


def validate_inputs(root, cfg, version, *, models_only, screen_enabled):
    """Check frozen inputs without starting training or requiring a GPU on the login node."""
    import pandas as pd
    from tnk1.data.splits import validate_tnk1_splits
    from tnk1.models.kinase_features import validate_kinase_table
    from tnk1.utils.common import verify_locked
    from tnk1.utils.paths import features_dir, verify_features

    missing = {n: s for n, s in available().items() if s != 'ok'}
    if missing:
        raise SystemExit(f'All-model campaign cannot omit models: {missing}')
    proc = Path(cfg['paths']['processed'])
    table = proc / f'kinome_long_{version}.parquet'
    digest = verify_locked(table)
    splits_path = proc / f'splits_{version}.json'
    splits = json.loads(splits_path.read_text())
    if splits.get('dataset_sha256', digest) != digest:
        raise ValueError('Frozen split checksum does not match the table')
    target = cfg['targets']['tnk1']
    target_rows = pd.read_parquet(table, columns=['inchikey_block1', 'scaffold'],
                                  filters=[('uniprot_id', '==', target)], engine='pyarrow')
    validate_tnk1_splits(splits, target_rows)
    kinase_path = Path(cfg['data']['kinase_table'])
    validate_kinase_table(pd.read_csv(kinase_path), target)
    inputs = [Path(str(table) + '.sha256'), splits_path, kinase_path,
              features_dir() / 'manifest.json']
    if cfg['data'].get('allow_transductive_ssl', False):
        inputs.append(proc / 'ssl_encoder.pt')
    if not models_only:
        from tnk1.docking.references import reference_panel
        references = Path(cfg['paths']['raw']) / 'reference_panel.csv'
        reference_panel(references)
        inputs.append(references)
        panel = [target, *cfg['offtarget_panel']]
        if len(panel) < 2 or len(set(panel)) != len(panel):
            raise ValueError("Empty or duplicated off-target panel")
    if screen_enabled:
        from tnk1.docking.paths import resolve_vina
        protocol = root / 'configs/final_screen.yaml'
        retro = root / 'configs/aizynth.yml'
        from tnk1.docking.validation import validate_protocol, validate_receptor
        from meeko import MoleculePreparation, PDBQTWriterLegacy  # noqa: F401
        spec = yaml.safe_load(protocol.read_text())
        validate_protocol(spec)
        receptor = root / spec['receptor']
        validate_receptor(receptor)
        rcfg = yaml.safe_load(retro.read_text())
        assets = [*rcfg['expansion']['uspto'], rcfg['filter']['uspto'], rcfg['stock']['zinc']]
        missing = [p for p in assets if not Path(p).is_absolute() or not Path(p).is_file()]
        if missing:
            raise SystemExit(f'Configure absolute paths for AiZynthFinder in {retro}: {missing}. '
                             'Use --models-only to train without screening.')
        from aizynthfinder.aizynthfinder import AiZynthFinder  # noqa: F401
        vina = resolve_vina()
        if not os.access(vina, os.X_OK):
            raise PermissionError(f'Vina is not executable: {vina}')
        inputs.extend([protocol, retro, receptor, vina, *map(Path, assets)])
    for path in inputs:
        if not path.is_file() or not path.stat().st_size or not os.access(path, os.R_OK):
            raise FileNotFoundError(f'Unreadable or empty campaign input: {path}')
    verified = verify_features(strict=True)
    if not verified:
        raise ValueError('Empty feature manifest')
    if not models_only:
        required = {'admet_7endpoints.parquet', cfg['rl_min']['corpus'],
                    'unique_molecules_fingerprints_2048bit.npz', 'tnk1_curated.parquet',
                    'unique_molecules_788k.parquet'}
        if required - verified.keys():
            raise ValueError(f'Unverified campaign features: {sorted(required - verified.keys())}')
    return inputs


def shortlist_order(candidates):
    """Prefer supported predictions and cover distinct scaffolds before repeats."""
    from tnk1.utils.validation import flags, numbers
    data = candidates.copy()
    if (data.scaffold.isna().any() or data.inchikey_block1.isna().any()
            or not data.inchikey_block1.is_unique):
        raise ValueError("Missing scaffold or duplicate screening identity")
    data["in_domain"] = flags(data.in_domain)
    for key in ("R", "pactivity_lower", "mu_sel"):
        data[key] = numbers(data[key])
    rank = ["in_domain", "pactivity_lower", "mu_sel", "R", "inchikey_block1"]
    data = data.sort_values(rank, ascending=[False, False, False, False, True])
    # Preserve rank within each round and give each eligible series one first pick.
    data["scaffold_round"] = data.groupby("scaffold", sort=False).cumcount()
    return data.sort_values("scaffold_round", kind="stable").reset_index(drop=True)


def local_shortlist(data, verifier, max_to_controls, cutoff, limit=40):
    """Spend the public registry budget only on locally eligible structures."""
    from rdkit import Chem
    eligible = []
    checked = 0
    for start in range(0, len(data), limit):
        block = data.iloc[start:start + limit]
        block = block[~block.inchikey_block1.isin(verifier.known_inchikeys14)]
        block = block[block.smiles.map(lambda s: max_to_controls(Chem.MolFromSmiles(s)) < cutoff).astype(bool)]
        if block.empty:
            continue
        similarities = verifier.compute_max_tanimoto(block.smiles.tolist())
        if not np.isfinite(similarities).all():
            raise ValueError("Incomplete local similarity scan")
        checked += len(block)
        eligible.extend(block.index[similarities < cutoff].tolist())
        if len(eligible) >= limit:
            break
    print(f"[campaign] {checked} local similarity checks, {min(len(eligible), limit)} shortlisted")
    return data.loc[eligible[:limit]].copy()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--config')
    ap.add_argument('--version', default='v3')
    ap.add_argument('--device', default='cuda')
    action = ap.add_mutually_exclusive_group()
    action.add_argument('--plan', action='store_true')
    action.add_argument('--check', action='store_true', help='Verify inputs and exit before training')
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument('--models-only', action='store_true',
                      help='Development models, stacking, transfer and ablations only')
    mode.add_argument('--skip-retro', action='store_true',
                      help='Omit route screening and final docking. Candidates remain unverified.')
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    root = Path(__file__).resolve().parent.parent
    stages = MODEL_STAGES if a.models_only else STAGES
    screen_enabled = not (a.skip_retro or a.models_only)
    plan = {'stages': stages, 'models': list(REGISTRY), 'rl': [] if a.models_only else list(ALGOS),
            'candidate_stage_per_algorithm': not a.models_only, 'retro_enabled': screen_enabled}
    if a.plan:
        print(json.dumps(plan, indent=2))
        return 0
    inputs = validate_inputs(root, cfg, a.version, models_only=a.models_only, screen_enabled=screen_enabled)
    if a.check:
        print(f"Campaign input checks passed for {a.version}. Stages: {', '.join(stages)}")
        return 0

    # Keep diagnostic and complete campaigns separate, even with the same config.
    h = hashlib.sha256(json.dumps([cfg, plan, a.version, a.device], sort_keys=True).encode())
    fingerprints = {path: sha256_file(path) for path in inputs}
    for path, digest in fingerprints.items():
        h.update(str(path).encode())
        h.update(digest.encode())
    for folder in ['tnk1', 'rl_min', 'scripts']:
        for p in sorted((root / folder).rglob('*.py')):
            h.update(p.relative_to(root).as_posix().encode())
            h.update(p.read_bytes())
    source_proc = Path(cfg['paths']['processed'])
    dest = Path(cfg['paths']['runs']) / ('campaign_' + h.hexdigest()[:16])
    proc = dest / 'processed'; proc.mkdir(parents=True, exist_ok=True)
    if screen_enabled:
        write_json_atomic(dest / 'screen_inputs.json', {'status': 'running'})
        summary = dest / 'final_screen' / 'summary.json'
        if summary.exists():
            write_json_atomic(summary, {'status': 'running'})
    for name in [f'kinome_long_{a.version}.parquet', f'kinome_long_{a.version}.parquet.sha256',
                 f'splits_{a.version}.json', 'ssl_encoder.pt']:
        if name == 'ssl_encoder.pt' and not cfg.get('data', {}).get('allow_transductive_ssl', False):
            continue
        src = source_proc / name
        dst = proc / name
        if not dst.is_file() or sha256_file(src) != sha256_file(dst):
            tmp = proc / (name + '.partial')
            shutil.copyfile(src, tmp)
            tmp.replace(dst)
    cfg['paths'].update(processed=str(proc), runs=str(dest))
    cfg.setdefault('critic', {})['backend'] = 'ensemble'
    config = dest / 'campaign.yaml'; config.write_text(yaml.safe_dump(cfg))
    statuses = {}
    def run(key, args, config_path=config):
        env = dict(os.environ, TNK1_CONFIG=str(config_path), PYTHONUNBUFFERED='1')
        log = dest / (key + '.log')
        print(f'[campaign] {key} -> {log}', flush=True)
        with log.open('w') as f:
            rc = subprocess.call([sys.executable, *args], cwd=root, env=env, stdout=f, stderr=subprocess.STDOUT)
        statuses[key] = {'exit': rc, 'log': str(log)}
        write_json_atomic(dest / 'campaign_status.json', statuses)
        record = Path(yaml.safe_load(config_path.read_text())['paths']['runs']) / 'pipeline' / 'last_run.json'
        if args[0] == 'scripts/run_pipeline.py' and record.exists():
            report = json.loads(record.read_text())
            if any(v['status'] in ('failed', 'blocked', 'no-output') for v in report.get('stages', {}).values()): return False
        return rc == 0
    base = ['scripts/run_pipeline.py', '--version', a.version, '--device', a.device]
    failures = []
    for stage in stages:
        ok = run(stage, base + ['--only', stage, '--zoo-tag', 'all'])
        if not ok:
            failures.append(stage)
            if stage not in ['transfer', 'ablate']: return 1
    # A sweep must report every requested model, including failures.
    import pandas as pd
    f = pd.read_csv(dest / 'stage2b_zoo_folds.csv')
    bad = sorted(set(REGISTRY) - set(f.loc[f.status == 'ok', 'model']))
    if bad or (f.status != 'ok').any():
        raise SystemExit(f'Incomplete zoo; inspect stage2b_zoo_folds.csv. No successful folds: {bad}')
    if a.models_only:
        print(f'Model artifacts: {dest}. Failed stages: {failures}', flush=True)
        return int(bool(failures))
    if not run('export', ['scripts/export_selected_predictor.py', '--version', a.version]): return 1
    if not run('selected_references', ['scripts/run_stage5_selectivity_admet.py', 'selectivity',
                                       '--version', a.version, '--device', 'cpu',
                                       '--reference-backend', 'selected']):
        return 1
    cfg['critic']['backend'] = 'selected'
    screen_inputs = {}
    if screen_enabled:
        from tnk1.docking.paths import resolve_vina
        protocol = root / 'configs/final_screen.yaml'
        spec = yaml.safe_load(protocol.read_text())
        receptor = root / spec['receptor']
        from tnk1.docking.references import reference_panel, control_similarity
        from tnk1.novelty.verifier import NoveltyVerifier
        max_to_controls = control_similarity(reference_panel(Path(cfg["paths"]["raw"]) / "reference_panel.csv"))
        verifier = None
        vina = resolve_vina()
    for algo in ALGOS:
        run_dir = dest / algo; run_dir.mkdir(exist_ok=True)
        screened = run_dir / 'novel_route_screened_candidates.csv'
        cfg['paths']['runs'] = str(run_dir)
        cp = run_dir / 'config.yaml'; cp.write_text(yaml.safe_dump(cfg))
        if not run('rl_' + algo, base + ['--only', 'rl', '--rl-algo', algo], cp):
            failures.append('rl_' + algo); continue
        agent_dir = run_dir / ('rl_min' if algo == 'dap' else 'rl_' + algo)
        args = ['scripts/run_stage8_cycle.py', 'prepare', '--version', a.version,
                '--cycle', '3', '--device', a.device, '--agent', str(agent_dir / 'agent.pt'),
                '--vocab', str(proc / 'rl_min/vocab.txt')]
        if screen_enabled:
            args.extend(['--screen-protocol', str(protocol)])
        if a.skip_retro: args.append('--skip-retro')
        if not run('candidates_' + algo, args, cp):
            failures.append('candidates_' + algo); continue
        candidates = pd.read_csv(run_dir / 'cycle_03' / 'candidates_pre_docking.csv')
        if len(candidates):
            # A computational shortlist has no prospective control or exploration quotas.
            candidates = candidates[np.isfinite(candidates.mu_sel) &
                                    (candidates.mu_sel >= cfg['al']['exploit_min_sel'])]
            if candidates.empty:
                print(f'[campaign] {algo}: zero candidates meet absolute selectivity; no lab shortlist')
                continue
            candidates = shortlist_order(candidates)
            if screen_enabled:
                if verifier is None:
                    verifier = NoveltyVerifier()
                    verifier.require_stores()
                candidates = local_shortlist(candidates, verifier, max_to_controls,
                                             spec["max_reference_similarity"])
                if candidates.empty:
                    print(f"[campaign] {algo}: zero candidates pass the local novelty criteria")
                    continue
            else:
                candidates = candidates.head(40).copy()
            candidates['canonical_smiles'] = candidates.smiles
            candidates['compound_id'] = [f'{algo}-{i:03d}' for i in range(len(candidates))]
            shortlist = run_dir / 'screening_shortlist.csv'; candidates.to_csv(shortlist, index=False)
            if not run('novelty_' + algo, ['scripts/check_novelty_external.py', '--contract',
                       str(shortlist), '--screening', '--outdir', str(run_dir / 'novelty')], cp):
                failures.append('novelty_' + algo)
                continue
            if screen_enabled:
                checked = pd.read_csv(run_dir / 'novelty' / 'novelty_verification_results.csv')
                from tnk1.utils.validation import flags
                if (len(checked) != len(candidates) or
                        not checked.compound_id.equals(candidates.compound_id.reset_index(drop=True)) or
                        not checked.canonical_smiles.equals(candidates.canonical_smiles.reset_index(drop=True))):
                    raise ValueError("Novelty results do not match this screening shortlist")
                keep = (flags(checked.novelty_fully_checked) & flags(checked.is_globally_novel)
                        & flags(checked.retro_ok))
                checked.loc[keep].to_csv(screened, index=False)
                screen_inputs[algo] = sha256_file(screened)
    from scripts.compare_sweeps import rl_table
    table = rl_table(dest)
    if table is not None:
        table.to_csv(dest / 'rl_comparison.csv', index=False)
    if screen_enabled:
        write_json_atomic(dest / 'screen_inputs.json', {
            'status': 'ready', 'tables': screen_inputs,
            'protocol_sha256': fingerprints[protocol], 'receptor_sha256': fingerprints[receptor],
            'vina_sha256': fingerprints[vina],
            'reference_panel_sha256': fingerprints[Path(cfg['paths']['raw']) / 'reference_panel.csv'],
            'failed_stages': failures, 'retro_max_steps': cfg['al']['retro_max_steps'],
            'retro_min_state_score': cfg['al']['retro_min_state_score']})
    if screen_enabled and not run('final_screen', ['scripts/finalize_candidates.py', '--campaign', str(dest)]):
        failures.append('final_screen')
    print(f'Campaign artifacts: {dest}; failed stages: {failures}', flush=True)
    return int(bool(failures))

if __name__ == '__main__': raise SystemExit(main())
