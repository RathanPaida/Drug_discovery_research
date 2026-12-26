"""Regression and integration checks for the December reliability audit fixes."""
import copy
import json
import pickle
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest


def test_synthetic_members_cannot_cancel_selectivity_uncertainty():
    from tnk1.selectivity.selectivity import selectivity_stats
    target = np.array([[6.], [8.]])
    off = np.array([[[5.]], [[7.]]])
    old = selectivity_stats(target, off)
    corrected = selectivity_stats(target, off, joint_members=False)
    assert old['sigma_sel'][0] == 0
    assert corrected['mu_sel'][0] == 1
    assert corrected['sigma_sel'][0] == 2


def test_applicability_rejects_wrong_representation():
    from tnk1.uq.applicability import ApplicabilityDomain
    rng = np.random.default_rng(12)
    ad = ApplicabilityDomain(k=2).fit(rng.normal(size=(8, 5)), rng.uniform(size=(8, 10)))
    with pytest.raises(ValueError, match='representation mismatch'):
        ad.distances(np.zeros((2, 10)), np.zeros((2, 10)))


def test_local_admet_split_keeps_scaffolds_and_duplicates_together():
    pytest.importorskip('torch'); Chem = pytest.importorskip('rdkit.Chem')
    from rdkit.Chem.Scaffolds import MurckoScaffold
    from tnk1.admet.admet import scaffold_split
    smis = ['CCO', 'CCC', 'c1ccccc1', 'Cc1ccccc1', 'c1ccncc1',
            'C1CC1', 'CC1CC1', 'C1CCC1', 'C1CCCC1', 'C1CCCCC1',
            'c1ccoc1', 'c1ccsc1', 'C1CCCCCC1'] * 2
    frame = pd.DataFrame({'Drug': smis, 'Y': np.arange(len(smis))})
    parts = scaffold_split(frame)
    groups = [{MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(s)) for s in p.Drug}
              for p in parts]
    assert all(not groups[i] & groups[j] for i in range(3) for j in range(i))
    assert set(pd.concat(parts).Y) == set(frame.Y)
    for a, b in zip(parts, scaffold_split(frame)):
        pd.testing.assert_frame_equal(a, b)


def test_nested_selection_never_observes_its_outer_labels(monkeypatch):
    from tnk1.zoo import selection as S
    calls = []
    def fit(smiles, y, groups, names, **kwargs):
        calls.append((list(smiles), list(y)))
        return SimpleNamespace(predict=lambda s: np.full(len(s), np.mean(y)), selection_report={})
    monkeypatch.setattr(S, 'fit_library', fit)
    smiles = np.array([str(i) for i in range(12)])
    y = np.arange(12.)
    folds = [(np.arange(4, 12), np.arange(4)), (np.arange(4), np.arange(4, 12))]
    p, _, _ = S.nested_evaluate(smiles, y, smiles, ['unused'], folds=folds)
    changed = y.copy(); changed[:4] += 1000
    p2, _, _ = S.nested_evaluate(smiles, changed, smiles, ['unused'], folds=folds)
    np.testing.assert_array_equal(p[:4], p2[:4])
    assert set(calls[0][0]) == set(smiles[4:])
    assert set(calls[1][0]) == set(smiles[:4])


def test_nested_evaluation_rejects_shared_scaffolds():
    from tnk1.zoo.selection import nested_evaluate
    with pytest.raises(ValueError, match='Scaffold leakage'):
        nested_evaluate(['a', 'b'], [1., 2.], ['same', 'same'], ['mean_baseline'],
                        folds=[(np.array([0]), np.array([1]))])


def context(tmp_path, backend='zoo'):
    # Synthetic endpoint labels are deliberate: this is interface validation, not a benchmark.
    rows = []
    for i in range(13):
        ring = 'C1' + 'C' * (i + 2) + '1'
        for j, prefix in enumerate(('', 'C', 'CC')):
            for u in ('TNK1', 'OFF'):
                rows.append({'smiles': prefix + ring, 'scaffold': f'g{i}',
                             'inchikey_block1': f'{i}-{j}', 'uniprot_id': u,
                             'pact': 6 + i * .1 + j * .03 + (u == 'TNK1') * .4,
                             'censored': 0, 'standard_type': 'IC50'})
    df = pd.DataFrame(rows)
    test = {f'12-{j}' for j in range(3)}
    C = SimpleNamespace(df=df, test_keys=test, dev_keys=set(df.inchikey_block1) - test,
                        sha='synthetic-fixture', version='test', proc=tmp_path, tnk1='TNK1')
    C.cfg = {'critic': {'backend': backend, 'zoo_model': 'knn_tanimoto', 'zoo_params': {'k': 3},
                       'min_rows': 3, 'zoo_aleatoric': 'fixed', 'calibration_fraction': .25,
                       'selected_models': ['mean_baseline', 'knn_tanimoto'], 'tune': False},
             'offtarget_panel': ['OFF'], 'uq': {'alpha': .2, 'ad_k': 2, 'ad_percentile': 95}}
    C.splits = {'test_keys': sorted(test), 'dev_keys': sorted(C.dev_keys)}
    C.tnk1_rows = lambda keys, censored=False: C.df[(C.df.uniprot_id == 'TNK1') & C.df.inchikey_block1.isin(keys)]
    C.kinome_train_df = lambda: C.df[~C.df.inchikey_block1.isin(C.test_keys)]
    return C


@pytest.mark.parametrize('backend', ['zoo', 'selected', 'zoo_stack'])
def test_real_chemistry_bundle_scores_with_its_own_ad_and_scale(tmp_path, backend):
    pytest.importorskip('rdkit')
    from tnk1.zoo.production import save_bundle, load_bundle
    from tnk1.zoo.deployment import load_scoring_stack
    from tnk1.uq.decomposition import decompose
    from tnk1.baselines.features import morgan_count
    C = context(tmp_path, backend)
    if backend == 'zoo_stack':
        C.cfg['critic']['zoo_models'] = ['mean_baseline', 'knn_tanimoto']
    if backend == 'selected':
        # The companion panel has a different width than either target model.
        C.cfg['critic']['zoo_rep'] = 'maccs'
    save_bundle(C, backend)
    b = load_bundle(C, backend)
    m, cal, ad = load_scoring_stack(C)
    assert not set(b['metadata']['train_keys']) & set(b['metadata']['calibration_keys'])
    assert not (set(b['metadata']['train_keys']) | set(b['metadata']['calibration_keys'])) & C.test_keys
    smiles = ['CCO', 'c1ccccc1']
    mu, lv = m.predict_members(smiles, ['TNK1', 'OFF'])
    d = decompose(mu[..., 0], lv[..., 0])
    lo, hi = cal.interval(d['mu'], d['sigma_tot'])
    assert np.isfinite(mu).all() and np.isfinite(lo).all() and np.all(hi >= lo)
    assert ad.Z.shape[1] == m.latent(smiles).shape[1] == 2048
    if backend == 'selected':
        assert m.neural.latent(smiles).shape[1] == 167
    assert np.isfinite(ad.distances(m.latent(smiles), morgan_count(smiles))[0]).all()
    # Ensure exported q was fitted to exactly the same deployed total scale.
    t = C.tnk1_rows(b['metadata']['calibration_keys'])
    cm, clv = m.predict_members(list(t.smiles), ['TNK1', 'OFF'])
    cd = decompose(cm[..., 0], clv[..., 0])
    from tnk1.uq.calibration import conformal_quantile
    assert cal.q == pytest.approx(conformal_quantile(t.pact.values, cd['mu'], cd['sigma_tot'], .2, strict=True))


@pytest.mark.parametrize('backend', ['zoo', 'zoo_stack'])
def test_applicability_uses_fitted_target_transforms(tmp_path, backend):
    pytest.importorskip('rdkit')
    from tnk1.zoo.production import save_bundle, load_bundle
    from tnk1.zoo.features import featurize_or_raise
    C = context(tmp_path, backend)
    C.cfg['critic'].update(zoo_model='ridge', zoo_params={},
                          zoo_models=['knn_tanimoto', 'ridge'])
    save_bundle(C, backend)
    b = load_bundle(C, backend)
    target = b['predictor']
    smiles = ['CCO', 'CC(=O)Oc1ccccc1C(=O)O']
    features = featurize_or_raise('ecfp4_desc200', smiles)
    ridge = target.ad_members[-1]
    features[:, -200:] = ridge.scaler.transform(features[:, -200:])
    if backend == 'zoo_stack':
        features = np.column_stack([featurize_or_raise('ecfp4_count', smiles), features])
    np.testing.assert_allclose(target.latent(smiles), features)
    assert b['ad'].Z.shape[1] == features.shape[1] == b['metadata']['scoring']['latent_dim']


def test_cpu_rl_and_cycle_share_finite_scores_and_intervals(tmp_path, monkeypatch):
    pytest.importorskip('rdkit')
    torch = pytest.importorskip('torch')
    from rl_min.run_rl import build_pipeline_scorer
    from tnk1.admet.admet import ADMETNet
    from tnk1.baselines.features import DescriptorScaler, rdkit_descriptors
    from tnk1.rl.reward import REQUIRED_ENDPOINTS
    from tnk1.rl.scorer import Scorer
    from tnk1.utils.common import load_config
    from tnk1.zoo.production import save_bundle
    C = context(tmp_path)
    C.device = 'cpu'
    C.cfg = {**load_config(), **C.cfg}
    C.cfg['targets']['tnk1'] = C.tnk1
    C.cfg['rl']['calibrate_at_runtime'] = False
    C.cfg['critic'].update(zoo_model='rf', zoo_params={'n_estimators': 8, 'n_jobs': 1, 'oob_score': False})
    save_bundle(C, 'zoo')
    # Small untrained endpoint networks exercise the real CPU path without a
    # production checkpoint. Only numeric and interface behavior is under test.
    smiles = ['CC(=O)Nc1ccc(O)cc1', 'CC(=O)Oc1ccccc1C(=O)O']
    cfg = {'model': {'hidden': 8, 'depth': 2, 'dropout': 0., 'n_desc': 12}}
    scaler = DescriptorScaler().fit(rdkit_descriptors(smiles, 12))
    endpoints = {}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        for name in REQUIRED_ENDPOINTS:
            task = 'cls' if name in ('herg', 'ames', 'cyp3a4') else 'reg'
            endpoints[name] = dict(members=[ADMETNet(cfg, task)], task=task,
                                   desc_scaler=scaler, mu=1., sd=1.)
    torch.save(endpoints, tmp_path / 'admet_bundles.pt')
    monkeypatch.setattr('tnk1.context.Ctx', lambda *args: C)
    rl, raw, _, _ = build_pipeline_scorer(None, C.version, 'cpu')
    assert raw.critic_id == 'zoo:rf' and raw.ad.Z.shape[1] == 2248
    cycle = Scorer.from_context(C)
    scored = cycle.score(smiles, advance=False)
    assert scored['scorable'].all()
    assert all(np.isfinite(a).all() for a in scored.values())
    np.testing.assert_allclose(rl.static()(smiles)['score'], scored['R'])
    bounds = cycle.cal.interval(scored['mu'], np.hypot(scored['sigma_epi'], scored['sigma_ale']))
    assert np.isfinite(bounds).all()


def test_rejects_cross_fit_components_even_with_equal_width(tmp_path):
    pytest.importorskip('rdkit')
    from tnk1.zoo.production import fit_bundle, save_bundle, load_bundle
    C = context(tmp_path)
    path = save_bundle(C, 'zoo')
    original = pickle.loads(path.read_bytes())
    other = context(tmp_path)
    other.cfg['critic']['zoo_rep'] = 'ecfp4_bits'
    different = fit_bundle(other, 'zoo')
    assert original['ad'].Z.shape == different['ad'].Z.shape
    for key in ('predictor', 'ad', 'calibrator'):
        path.write_bytes(pickle.dumps({**original, key: different[key]}))
        with pytest.raises(ValueError, match=f'bundle mismatch.*{key}'):
            load_bundle(C, 'zoo')
    original['predictor'].rep = 'ecfp4_bits'
    path.write_bytes(pickle.dumps(original))
    with pytest.raises(ValueError, match='representation mismatch'):
        load_bundle(C, 'zoo')


def test_ensemble_checks_latent_width_even_with_matching_manifest(tmp_path, monkeypatch):
    pytest.importorskip('rdkit')
    from tnk1.zoo import deployment
    from tnk1.uq.applicability import ApplicabilityDomain
    from tnk1.uq.calibration import Calibrator
    C = context(tmp_path, 'ensemble')
    predictor = SimpleNamespace(manifest_sha='same', latent=lambda s: np.ones((len(s), 500)),
                                predict_members=lambda s, p: (np.zeros((2, len(s), len(p))),) * 2)
    monkeypatch.setattr(deployment, 'load_predictor', lambda ctx: predictor)
    ad = ApplicabilityDomain(2, 95).fit(np.ones((4, 2048)), np.ones((4, 2048)))
    cal = Calibrator(.2)
    cal.q = 1.
    ad.ensemble_sha = cal.ensemble_sha = predictor.manifest_sha
    (tmp_path / 'ad.pkl').write_bytes(pickle.dumps(ad))
    (tmp_path / 'calibrator.pkl').write_bytes(pickle.dumps(cal))
    with pytest.raises(ValueError, match='representation mismatch'):
        deployment.load_scoring_stack(C)


def test_mismatched_bundle_stops_rl_and_stage8_before_sampling(tmp_path, monkeypatch):
    pytest.importorskip('rdkit')
    pytest.importorskip('torch')
    import sys
    from tnk1.zoo.production import save_bundle
    from rl_min.run_rl import build_pipeline_scorer
    from scripts import run_stage8_cycle as stage8
    C = context(tmp_path)
    C.cfg.update(rl={}, al={'pool_size': 1})
    C.runs, C.device = tmp_path, 'cpu'
    path = save_bundle(C, 'zoo')
    b = pickle.loads(path.read_bytes())
    b['ad'].Z = b['ad'].Z[:, :500]
    path.write_bytes(pickle.dumps(b))
    for name in ('admet_bundles.pt', 'splits_test.json', 'agent.pt', 'vocab.txt'):
        (tmp_path / name).touch()
    monkeypatch.setattr('tnk1.context.Ctx', lambda *args: C)
    with pytest.raises(ValueError, match='representation'):
        build_pipeline_scorer(None, 'test', 'cpu')
    monkeypatch.setattr(stage8, 'Ctx', lambda *args: C)
    monkeypatch.setattr('rl_min.artifacts.checked_agent', lambda *args: {
        'dap_config': {'temperature': 1., 'max_len': 32}, 'calibration': {'pot_c': 7., 'sel_c': 1.}})
    monkeypatch.setattr(stage8, 'pool_from_agent', lambda *a, **kw: pytest.fail('sampled a pool'))
    monkeypatch.setattr(sys, 'argv', ['stage8', 'prepare', '--cycle', '1', '--device', 'cpu',
                                     '--agent', str(tmp_path / 'agent.pt'), '--vocab', str(tmp_path / 'vocab.txt')])
    with pytest.raises(ValueError, match='representation'):
        stage8.main()


def test_calibration_labels_cannot_change_the_selected_predictor(tmp_path):
    pytest.importorskip('rdkit')
    from tnk1.zoo.production import fit_bundle
    C = context(tmp_path, 'selected')
    b = fit_bundle(C, 'selected')
    keys = b['metadata']['calibration_keys']
    C.df.loc[(C.df.uniprot_id == 'TNK1') & C.df.inchikey_block1.isin(keys), 'pact'] += 30
    changed = fit_bundle(C, 'selected')
    a = b['predictor'].predict_members(['CCO'], ['TNK1'])[0]
    c = changed['predictor'].predict_members(['CCO'], ['TNK1'])[0]
    np.testing.assert_array_equal(a, c)
    assert b['calibrator'].q != changed['calibrator'].q


def test_bundle_rejects_stale_dataset_split_and_config(tmp_path):
    pytest.importorskip('rdkit')
    from tnk1.zoo.production import save_bundle, load_bundle
    C = context(tmp_path)
    save_bundle(C, 'zoo')
    for mutate in (lambda: setattr(C, 'sha', 'changed'),
                   lambda: C.splits.update(seed=99),
                   lambda: C.cfg['critic'].update(seed=99)):
        original = (C.sha, copy.deepcopy(C.splits), copy.deepcopy(C.cfg))
        mutate()
        with pytest.raises(ValueError, match='bundle mismatch'):
            load_bundle(C, 'zoo')
        C.sha, C.splits, C.cfg = original


def test_bundle_missing_offtarget_fails_closed(tmp_path):
    pytest.importorskip('rdkit')
    from tnk1.zoo.production import fit_bundle
    C = context(tmp_path)
    C.cfg['offtarget_panel'] = ['UNKNOWN']
    with pytest.raises(ValueError, match='panel model'):
        fit_bundle(C, 'zoo')


def test_training_only_scaler_and_fold_cache_isolation(tmp_path, monkeypatch):
    from tnk1.context import Ctx
    from tnk1.baselines import features
    C = Ctx.__new__(Ctx)
    C.proc, C.sha, C.test_keys = tmp_path, 'fixture', {'test'}
    C.cfg = {'model': {'n_desc': 1}, 'data': {}}
    C.df = pd.DataFrame({'smiles': ['1', '2', '999'], 'inchikey_block1': ['a', 'b', 'test']})
    monkeypatch.setattr(features, 'rdkit_descriptors', lambda s, *a: np.array([[float(x)] for x in s]))
    sc = C.desc_scaler()
    assert sc.med[0] == 1.5
    before = (tmp_path / 'desc_scaler.pkl').read_bytes()
    assert C.desc_scaler(C.df.iloc[:1]).med[0] == 1
    assert before == (tmp_path / 'desc_scaler.pkl').read_bytes()
    (tmp_path / 'desc_scaler.json').write_text('{}')
    with pytest.raises(ValueError, match='provenance'):
        C.desc_scaler()


def test_resume_fingerprint_catches_uncommitted_code_config_and_input_changes(tmp_path):
    from scripts.run_pipeline import Stage, execution_fingerprint, stage_is_current
    (tmp_path / 'tnk1').mkdir()
    source = tmp_path / 'tnk1' / 'model.py'; source.write_text('version = 1')
    artifact = tmp_path / 'data.csv'; artifact.write_text('a,b')
    out = tmp_path / 'ensemble'
    out.mkdir()
    member = out / 'member_00.pt'
    member.write_text('checkpoint')
    stage = Stage('demo', ['python', 'model.py'], needs=[str(artifact)], makes=[str(out)], note='test')
    cfg = {'seed': 1}
    old = execution_fingerprint(tmp_path, cfg, stage, {})
    state = {'demo': {'version': 'v1', 'dataset_sha256': 'abc', 'execution_sha256': old}}
    assert stage_is_current(state, 'demo', 'v1', 'abc', execution_sha256=old)[0]
    for path in (source, artifact, member):
        before = path.read_text(); path.write_text(before + 'changed')
        new = execution_fingerprint(tmp_path, cfg, stage, {})
        assert not stage_is_current(state, 'demo', 'v1', 'abc', execution_sha256=new)[0]
        path.write_text(before)
    assert execution_fingerprint(tmp_path, {'seed': 2}, stage, {}) != old


def test_non_neural_pipeline_requires_bundle_not_neural_artifacts():
    from scripts.run_pipeline import build_plan
    stages = {s.name: s for s in build_plan('v3', 'cpu', 1, True, critic_backend='zoo')}
    assert '{proc}/zoo_bundle.pkl' in stages['rl'].needs
    assert '{proc}/ensemble' not in stages['rl'].needs
    assert stages['export'].makes == ['{proc}/zoo_bundle.pkl']


def test_absolute_screening_threshold_agrees_with_exploitation_config():
    import yaml
    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / 'configs/default.yaml').read_text())
    screen = yaml.safe_load((root / 'configs/final_screen.yaml').read_text())
    assert screen['min_selectivity_margin'] == cfg['al']['exploit_min_sel'] == 1.5


def test_small_forests_accept_explicit_cpu_budget():
    from tnk1.zoo.regressors import ForestStd, ExtraTreesStd
    X = np.arange(40.).reshape(10, 4)
    for cls in (ForestStd, ExtraTreesStd):
        model = cls(n_estimators=4, n_jobs=1).fit(X, np.arange(10.))
        assert model.m.n_jobs == 1
        assert np.isfinite(model.predict(X)).all()


@pytest.mark.parametrize('task', ['cls', 'reg'])
def test_admet_trains_with_own_scaler_and_reports_heldout_metrics(tmp_path, monkeypatch, task):
    torch = pytest.importorskip('torch'); pytest.importorskip('rdkit')
    from tnk1.admet import admet as A
    from tnk1.baselines.features import DescriptorScaler, rdkit_descriptors
    frames = [pd.DataFrame({'Drug': s, 'Y': y}) for s, y in [
        (['C1CC1', 'CC1CC1', 'C1CCC1', 'CC1CCC1', 'CCO', 'CCC'], [0, 1, 0, 1, 0, 1]),
        (['c1ccccc1', 'Cc1ccccc1', 'CCc1ccccc1'], [0, 1, 0]),
        (['c1ccncc1', 'Cc1ccncc1', 'CCc1ccncc1'], [0, 1, 1])]]
    monkeypatch.setattr(A, 'load_tdc', lambda *args: frames)
    cfg = {'model': {'hidden': 8, 'depth': 2, 'dropout': 0., 'n_desc': 12},
           'admet': {'n_members': 1, 'endpoints': {'fixture': {'tdc': ['Tox', 'fixture'], 'task': task}}}}
    bundle = A.train_endpoint(cfg, 'fixture', None, device='cpu', epochs=1)
    expected = DescriptorScaler().fit(rdkit_descriptors(list(frames[0].Drug), 12))
    np.testing.assert_array_equal(bundle['desc_scaler'].med, expected.med)
    assert bundle['split_smiles']['test'] == list(frames[2].Drug)
    assert bundle['heldout_metrics']['n'] == 3
    assert np.isfinite(bundle['heldout_metrics']['brier' if task == 'cls' else 'rmse'])
    # Deployment must need no external kinome descriptor scaler, even after serialization.
    path = tmp_path / 'endpoint.pt'; torch.save(bundle, path)
    loaded = torch.load(path, map_location='cpu', weights_only=False)
    pred, _ = A.predict_endpoint(loaded, list(frames[2].Drug), None, device='cpu')
    assert np.isfinite(pred).all()


def test_prepare_run_copies_only_verified_inputs_and_refuses_overwrite(tmp_path):
    import yaml
    from tnk1.utils.common import save_locked, load_config
    from scripts.prepare_reliable_run import prepare
    source = tmp_path / 'source'; source.mkdir()
    table = source / 'kinome_long_v3.parquet'
    save_locked(pd.DataFrame({'smiles': ['CCO']}), table)
    (source / 'splits_v3.json').write_text('{}')
    (source / 'desc_scaler.pkl').write_bytes(b'legacy')
    config = tmp_path / 'base.yaml'
    config.write_text(yaml.safe_dump({'paths': {'processed': str(source), 'runs': str(tmp_path / 'old')}}))
    dest = tmp_path / 'new'
    prepared = prepare(config, 'v3', dest)
    cfg = load_config(prepared)
    assert cfg['critic']['backend'] == 'selected'
    assert not cfg['data']['allow_transductive_ssl']
    assert Path(cfg['paths']['processed']) == dest / 'processed'
    assert (dest / 'processed' / table.name).read_bytes() == table.read_bytes()
    assert not (dest / 'processed' / 'desc_scaler.pkl').exists()
    before = prepared.read_bytes()
    with pytest.raises(ValueError, match='not empty'):
        prepare(config, 'v3', dest)
    assert prepared.read_bytes() == before
    with pytest.raises(ValueError, match='outside'):
        prepare(config, 'v3', source / 'nested')
    table.write_bytes(b'changed')
    with pytest.raises(RuntimeError, match='Checksum mismatch'):
        prepare(config, 'v3', tmp_path / 'corrupt')
    assert not (tmp_path / 'corrupt').exists()


def test_stack_stage_uses_config_metric_unless_explicitly_overridden():
    from scripts.run_pipeline import build_plan
    stack = next(s for s in build_plan('v3', 'cpu', 1, True) if s.name == 'stack')
    assert '--metric' not in stack.argv
    override = next(s for s in build_plan('v3', 'cpu', 1, True, stack_metric='mae') if s.name == 'stack')
    assert override.argv[override.argv.index('--metric') + 1] == 'mae'
