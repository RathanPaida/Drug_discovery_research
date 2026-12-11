"""Prepare an isolated run from frozen data without copying legacy model artifacts."""
import argparse
import json
import shutil
import sys
from pathlib import Path
import yaml
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tnk1.utils.common import load_config, verify_locked


def prepare(config, version, out):
    cfg = load_config(config)
    source = Path(cfg['paths']['processed']).resolve()
    dest = Path(out).resolve()
    if dest == source or source in dest.parents:
        raise ValueError('Choose a new run directory outside the source processed directory')
    if dest.exists() and any(dest.iterdir()):
        raise ValueError(f'{dest} is not empty; choose a new run directory')
    table = source / f'kinome_long_{version}.parquet'
    sha = verify_locked(table)
    splits = source / f'splits_{version}.json'
    if not splits.exists():
        raise FileNotFoundError(splits)
    proc = dest / 'processed'; proc.mkdir(parents=True, exist_ok=True)
    names = [table.name, table.name + '.sha256', splits.name]
    copied = []
    for name in names:
        p = source / name
        if p.exists():
            shutil.copy2(p, proc / name); copied.append(name)
    cfg.pop('_config_path', None)
    cfg['paths'].update(processed=str(proc), runs=str(dest / 'results'))
    cfg.setdefault('critic', {}).update(backend='selected',
        selected_models=['rf_fp', 'extratrees', 'gp_tanimoto'],
        selection_metric='rmse', calibration_fraction=.25, zoo_model='rf_fp', seed=42)
    cfg.setdefault('data', {})['allow_transductive_ssl'] = False
    path = dest / 'config.yaml'
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
    (dest / 'preparation.json').write_text(json.dumps({
        'source_processed': str(source), 'version': version, 'dataset_sha256': sha,
        'copied': copied, 'legacy_models_copied': False, 'config': str(path)}, indent=2))
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config'); ap.add_argument('--version', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    print(prepare(a.config, a.version, a.out))


if __name__ == '__main__':
    main()
