"""The canonical checkout must also be the deployment source."""
import hashlib
import json
import pickle
import tarfile
from pathlib import Path

import numpy as np
import pytest

from scripts.package_hpc import SOURCE_DIRS, collect_files, package

ROOT = Path(__file__).resolve().parents[1]


def test_one_active_source_tree_and_launcher():
    for name in ('tnk1', 'rl_min', 'scripts', 'tests', 'configs', 'hpc'):
        assert (ROOT/name).is_dir()
        assert not (ROOT/'TO_RUN_ON_GPU'/name).exists()
    assert not (ROOT/'run_tnk1.sh').exists()
    assert not (ROOT/'create_master_notebook.py').exists()
    nb = json.loads((ROOT/'notebooks/pipeline.ipynb').read_text())
    for cell in nb['cells']:
        if cell['cell_type'] == 'code':
            compile(''.join(cell['source']), 'pipeline.ipynb', 'exec')


def test_deployment_archive_contains_canonical_code_once(tmp_path):
    out = tmp_path/'release.tar.gz'
    count = package(ROOT, out)
    with tarfile.open(out) as archive:
        names = archive.getnames()
        assert len(names) == len(set(names)) == count
        assert names.count('tnk1_pipeline/tnk1/context.py') == 1
        assert 'tnk1_pipeline/hpc/run_pipeline.sh' in names
        assert 'tnk1_pipeline/configs/hpc.yaml' in names
        assert not any('TO_RUN_ON_GPU' in n or '__pycache__' in n for n in names)
        assert not any(n.startswith('tnk1_pipeline/runs/') for n in names)
        assert archive.extractfile('tnk1_pipeline/tnk1/context.py').read() == (ROOT/'tnk1/context.py').read_bytes()
    before = out.read_bytes()
    with pytest.raises(FileExistsError):
        package(ROOT, out)
    assert out.read_bytes() == before


@pytest.fixture
def package_fixture(tmp_path):
    for folder in SOURCE_DIRS:
        (tmp_path/folder).mkdir()
    proc = tmp_path/'data/processed'; proc.mkdir(parents=True)
    table = proc/'kinome_long_v3.parquet'; table.write_bytes(b'frozen-table')
    Path(str(table)+'.sha256').write_text(hashlib.sha256(table.read_bytes()).hexdigest())
    (proc/'splits_v3.json').write_text('{}')
    for name in ('calibrator.pkl', 'selected_bundle.pkl', 'ssl_encoder.pt'):
        (proc/name).write_bytes(b'old-model')
    features = tmp_path/'data/features'; features.mkdir()
    (features/'fixture.parquet').write_bytes(b'features')
    (features/'manifest.json').write_text(json.dumps({'fixture.parquet': {
        'size_bytes': 8, 'sha256': hashlib.sha256(b'features').hexdigest()}}))
    return tmp_path


def test_windows_shell_script_is_portable_without_modifying_checkout(package_fixture):
    root = package_fixture
    script = root / 'hpc' / 'submit.sh'
    original = b'\xef\xbb\xbf#!/bin/bash\r\necho ok\r\n'
    script.write_bytes(original)
    out = root / 'portable.tar.gz'
    package(root, out)
    with tarfile.open(out) as archive:
        member = archive.getmember('tnk1_pipeline/hpc/submit.sh')
        assert member.mode & 0o111 == 0o111
        assert archive.extractfile(member).read() == b'#!/bin/bash\necho ok\n'
    assert script.read_bytes() == original


def test_input_packaging_keeps_frozen_inputs_and_excludes_legacy_models(package_fixture):
    root = package_fixture
    names = {p.relative_to(root).as_posix() for p in collect_files(root, True)}
    assert 'data/processed/kinome_long_v3.parquet' in names
    assert 'data/processed/splits_v3.json' in names
    assert 'data/features/fixture.parquet' in names
    assert not any(n.endswith(('.pkl', '.pt')) for n in names)


@pytest.mark.parametrize('name', ['data/processed/kinome_long_v3.parquet', 'data/features/fixture.parquet'])
def test_input_packaging_refuses_corruption(package_fixture, name):
    (package_fixture/name).write_bytes(b'tampered')
    with pytest.raises(RuntimeError):
        collect_files(package_fixture, True)


def test_legacy_fitted_member_pickle_retains_predict_behavior():
    pytest.importorskip('rdkit')
    from tnk1.zoo.registry import build
    from tnk1.zoo.deployment import FittedMember
    model = build('mean_baseline').fit(np.zeros((3, 2048)), np.array([5., 6., 7.]))
    old = FittedMember('mean_baseline', model, None, None)
    restored = pickle.loads(pickle.dumps(old))
    np.testing.assert_array_equal(restored.predict(['CCO', 'c1ccccc1']), [6., 6.])
