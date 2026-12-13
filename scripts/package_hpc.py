"""Build a portable HPC archive directly from the canonical checkout.

No maintained source mirror and no trained model artifacts are needed. Use
--with-data to include the feature store and verified frozen dataset inputs.
"""
from __future__ import annotations

import argparse
import io
from pathlib import Path
import sys
import tarfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tnk1.utils.common import verify_locked

SOURCE_DIRS = ('tnk1', 'rl_min', 'scripts', 'tests', 'configs', 'hpc', 'docs', 'notebooks')
SOURCE_FILES = ('README.md', 'LICENSE', 'Makefile', 'pyproject.toml', 'pytest.ini',
                'conftest.py', 'requirements-core.txt', 'requirements-chem.txt',
                'requirements-lock.txt', '.gitattributes', '.gitignore',
                'data/features/README.md', 'data/features/manifest.json',
                'data/raw/README.md', 'data/raw/reference_panel.csv', 'priors/README.md')


def collect_files(root: Path, with_data=False, version='v3'):
    """Select canonical sources and, optionally, immutable experiment inputs."""
    files = {root/name for name in SOURCE_FILES if (root/name).is_file()}
    for name in SOURCE_DIRS:
        directory = root/name
        if not directory.is_dir():
            raise FileNotFoundError(f'Missing canonical directory: {directory}')
        files.update(p for p in directory.rglob('*') if p.is_file()
                     and not any(part in {'__pycache__', '.pytest_cache', '.ipynb_checkpoints'}
                                 for part in p.relative_to(root).parts)
                     and p.suffix not in {'.pyc', '.pyo'})
    if with_data:
        table = root/'data/processed'/f'kinome_long_{version}.parquet'
        verify_locked(table)
        splits = table.parent/f'splits_{version}.json'
        if not splits.is_file():
            raise FileNotFoundError(splits)
        from tnk1.utils.paths import verify_features
        if not verify_features(directory=root/'data/features', strict=True):
            raise ValueError('The feature manifest is empty')
        files.update([table, Path(str(table)+'.sha256'), splits])
        files.update(p for p in (root/'data/features').iterdir() if p.is_file())
        for name in ('data/raw/kinases.csv',
                     'data/raw/kinome_raw_union.parquet',
                     'data/tnk1_kinase.pdbqt'):
            p = root/name
            if p.is_file():
                files.add(p)
        files.update(p for p in (root/'data/structures').glob('*') if p.is_file())
    for p in files:
        if p.is_symlink() or not p.resolve().is_relative_to(root.resolve()):
            raise ValueError(f'Archive input must be a regular file within the checkout: {p}')
    return sorted(files, key=lambda p: p.relative_to(root).as_posix())


def package(root, out, with_data=False, version='v3'):
    root, out = Path(root).resolve(), Path(out).resolve()
    files = collect_files(root, with_data, version)
    if out in files:
        raise ValueError('Archive output cannot overwrite a source file')
    out.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation preserves a previous uploaded or reproducible archive.
    with tarfile.open(out, 'x:gz') as archive:
        for p in files:
            name = 'tnk1_pipeline/' + p.relative_to(root).as_posix()
            if p.suffix == '.sh':
                # sbatch inspects the first bytes and rejects DOS line endings.
                data = p.read_text(encoding='utf-8-sig').encode('utf-8')
                info = archive.gettarinfo(str(p), arcname=name)
                info.size = len(data)
                info.mode |= 0o111
                archive.addfile(info, io.BytesIO(data))
            else:
                archive.add(p, arcname=name, recursive=False)
    return len(files)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', required=True)
    ap.add_argument('--with-data', action='store_true')
    ap.add_argument('--version', default='v3')
    a = ap.parse_args(argv)
    count = package(Path(__file__).resolve().parents[1], a.out, a.with_data, a.version)
    print(f'Packaged {count} files into {Path(a.out).resolve()}')


if __name__ == '__main__':
    main()
