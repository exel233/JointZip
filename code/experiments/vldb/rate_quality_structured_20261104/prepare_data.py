"""Acquire sealed official archives and fit consumers using TRAIN only.

The TEST member cannot be parsed until the complete scientific protocol exists.
No choice here uses compressed-TEST predictions or a method's TRAIN gain.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import pickle
import platform
import sys
import urllib.request
import zipfile
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[3]
OLD = ROOT / 'experiments/results/vldb_acf_forda_fordb_20261028_v1'
DEFAULT_RUN = ROOT / 'experiments/results/vldb_rate_quality_structured_20261104_v1'
DATASETS = {'Phoneme': {'train': 214, 'test': 1896, 'length': 1024, 'classes': 39},
            'LargeKitchenAppliances': {'train': 375, 'test': 375, 'length': 720, 'classes': 3}}
KINDS = ('catch22', 'spectrum32', 'first_minimum')
SEED = 20261104


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                    allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def setup_runtime():
    global np, features, first_minimum, save_npz
    sys.path.insert(0, str(OLD / 'deps'))
    sys.path.insert(0, str(ROOT / 'tmp/vldb_main_20260907_python_deps'))
    sys.path.insert(0, str(ROOT))
    runtime_protocol = Path(os.environ.get('JOINTZIP_RUNTIME_CONFIG', OLD / 'PROTOCOL.json'))
    old = json.loads(runtime_protocol.read_text(encoding='utf-8'))
    os.environ.update(old['runtime_environment'])
    os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    import numpy as np
    from experiments.vldb.acf_forda_fordb_20261028.pipeline import features, first_minimum, save_npz


def download(run):
    record = run / 'DOWNLOADS.json'
    if record.exists():
        info = json.loads(record.read_text(encoding='utf-8'))
        for dataset, item in info['datasets'].items():
            assert sha(run / item['archive']) == item['sha256'], dataset
        return info
    if (run / 'PROTOCOL.json').exists():
        raise RuntimeError('Cannot acquire replacement archives after protocol freeze.')
    info = dict(created_utc=now(), archive_contents_inspected='member names only; no TEST member read', datasets={})
    for dataset in DATASETS:
        path = run / 'rawdata' / (dataset + '.zip')
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f'https://www.timeseriesclassification.com/aeon-toolkit/{dataset}.zip'
        if not path.exists():
            temporary = path.with_name(path.name + '.download')
            request = urllib.request.Request(url, headers={'User-Agent': 'JointZip reproducibility data preparation'})
            with urllib.request.urlopen(request, timeout=120) as response, temporary.open('wb') as out:
                while True:
                    block = response.read(1024 * 1024)
                    if not block:
                        break
                    out.write(block)
            temporary.replace(path)
        with zipfile.ZipFile(path) as archive:
            members = archive.namelist()
        info['datasets'][dataset] = dict(url=url, archive=str(path.relative_to(run)),
            sha256=sha(path), bytes=path.stat().st_size, members=members,
            test_member_read=False)
        print(json.dumps({'stage': 'archive_sealed', 'dataset': dataset,
                          'bytes': path.stat().st_size, 'members': members}), flush=True)
    write(record, info)
    return info


def parse_member(run, dataset, split):
    """Parse only the explicitly selected split; caller guards TEST access."""
    assert split in ('TRAIN', 'TEST')
    if split == 'TEST' and not (run / 'PROTOCOL.json').exists():
        raise RuntimeError('TEST remains sealed until PROTOCOL.json is frozen.')
    path = run / 'rawdata' / (dataset + '.zip')
    downloads = json.loads((run / 'DOWNLOADS.json').read_text(encoding='utf-8'))
    assert sha(path) == downloads['datasets'][dataset]['sha256']
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        selected = None
        for suffix in ('.txt', '.tsv', '.ts'):
            match = [n for n in names if Path(n).name.lower() == (dataset+'_'+split+suffix).lower()]
            if match:
                assert len(match) == 1
                selected = match[0]
                break
        if selected is None:
            raise RuntimeError('No supported official split member: '+dataset+' '+split)
        raw = archive.read(selected)
    if selected.lower().endswith('.ts'):
        rows, labels, in_data = [], [], False
        for line in raw.decode('utf-8-sig').splitlines():
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            if not in_data:
                if line.lower() == '@data':
                    in_data = True
                continue
            parts = line.split(':')
            assert len(parts) == 2, 'Expected univariate, no timestamp .ts input'
            rows.append([float(v) for v in parts[0].split(',')])
            labels.append(float(parts[1]))
        data = np.column_stack([np.asarray(labels), np.asarray(rows)])
    else:
        data = np.loadtxt(io.BytesIO(raw), dtype=np.float64)
    spec = DATASETS[dataset]
    assert data.shape == (spec[split.lower()], spec['length'] + 1), (dataset, split, data.shape)
    assert np.isfinite(data).all() and np.array_equal(data[:, 0], data[:, 0].astype(np.int64))
    values = np.ascontiguousarray(data[:, 1:], dtype=np.float32)
    labels = data[:, 0].astype(np.int64)
    assert np.isfinite(values).all() and len(np.unique(labels)) == spec['classes']
    return values, labels, dict(member=selected, member_sha256=hashlib.sha256(raw).hexdigest())


def new_model():
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    return make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True),
                         StandardScaler(), LogisticRegression(C=1., class_weight='balanced',
                         solver='lbfgs', max_iter=5000, random_state=SEED))


def training_producers():
    runtime_protocol = Path(os.environ.get('JOINTZIP_RUNTIME_CONFIG', OLD / 'PROTOCOL.json'))
    old = json.loads(runtime_protocol.read_text(encoding='utf-8'))
    paths = {Path(__file__).resolve()}
    paths.update(ROOT / name for name in old['producer_sha256'])
    return {str(p.relative_to(ROOT)):sha(p) for p in sorted(paths)}


def check_convergence(model):
    if int(np.max(model[-1].n_iter_)) >= 5000:
        raise RuntimeError('Frozen consumer did not converge. Do not silently change its policy.')


def prepare_train(run):
    if (run / 'PROTOCOL.json').exists():
        raise RuntimeError('TRAIN artifacts may not be rewritten after scientific freeze.')
    record = run / 'TRAIN_PREPARATION.json'
    if record.exists():
        prior = json.loads(record.read_text(encoding='utf-8'))
        assert prior['passed']
        assert prior['training_producer_sha256'] == training_producers()
        assert sha(run / 'DOWNLOADS.json') == prior['downloads_sha256']
        for item in prior['datasets'].values():
            for path_key, sha_key in [('models', 'models_sha256'), ('train_features', 'train_features_sha256'),
                                      ('train_npz', 'train_npz_sha256'), ('cv_predictions','cv_predictions_sha256'),
                                      ('archive','archive_sha256')]:
                assert sha(run / item[path_key]) == item[sha_key]
        return prior
    downloads = download(run)
    producers = training_producers()
    setup_runtime()
    import scipy
    import sklearn
    from sklearn.metrics import balanced_accuracy_score, accuracy_score
    from sklearn.model_selection import StratifiedKFold
    summary = dict(passed=False, created_utc=now(), split_inspected='TRAIN only',
        selected_max_lag=16, lag_policy='Fixed L=16. TRAIN coverage is descriptive and does not change L.',
        preprocessing='Official values cast to float32; identity normalization (mean=0,std=1); full record/window.',
        model_policy='All catch22 / spectrum32 / diagnostic first minimum; median imputation, StandardScaler, LogisticRegression(C=1,class_weight=balanced,solver=lbfgs,max_iter=5000,random_state=20261104). Raw TRAIN only.',
        cv_policy='K=min(5,min TRAIN class count), fixed stratified shuffle seed20261104. Preprocessing fitted within each fold. Weak if raw OOF BA<=1/Kclasses+0.05. Mark only, never drop or retune.',
        constant_diagnostic='Traditional global-mean normalized ACF is zero at positive lags for a constant row; absent strict first minimum is series length. Separate from codec slice-Pearson contract.',
        versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                      sklearn=sklearn.__version__, pycatch22='0.4.5'),
        datasets={}, test_values_or_labels_read=False, compressed_training_scores_used=False,
        training_producer_sha256=producers, downloads_sha256=sha(run / 'DOWNLOADS.json'))
    for dataset, spec in DATASETS.items():
        x, y, member = parse_member(run, dataset, 'TRAIN')
        classes, counts = np.unique(y, return_counts=True)
        lags = np.asarray([first_minimum(row) for row in x])
        input_path = run / 'inputs' / (dataset + '_train.npz')
        save_npz(input_path, values=x, labels=y, first_minimum_lag=lags)
        feat, names = features(x)
        assert feat['catch22'].shape == (len(y), 22)
        assert feat['spectrum32'].shape == (len(y), 32)
        assert feat['first_minimum'].shape == (len(y), 1)
        feature_path = run / 'train_features' / (dataset + '.npz')
        save_npz(feature_path, labels=y, **feat)
        models, cv, fits = {}, {}, {}
        folds = min(5, int(counts.min()))
        cv_predictions = {}
        for kind in KINDS:
            if folds >= 2:
                oof = np.empty_like(y)
                fold_info = []
                for fold, (tr, val) in enumerate(StratifiedKFold(folds, shuffle=True, random_state=SEED).split(feat[kind], y)):
                    model = new_model().fit(feat[kind][tr], y[tr])
                    check_convergence(model)
                    oof[val] = model.predict(feat[kind][val])
                    fold_info.append(dict(fold=fold, train_n=len(tr), validation_n=len(val),
                                          iterations=model[-1].n_iter_.tolist()))
                ba = float(balanced_accuracy_score(y, oof))
                cv[kind] = dict(folds=folds, balanced_accuracy=ba,
                    accuracy=float(accuracy_score(y, oof)), chance=1/spec['classes'],
                    weak_consumer=ba <= 1/spec['classes']+.05, threshold=1/spec['classes']+.05,
                    folds_info=fold_info, diagnostic_only=kind == 'first_minimum')
                cv_predictions[kind] = oof
            else:
                cv[kind] = dict(folds=folds, balanced_accuracy=None, weak_consumer=True,
                                reason='Minimum TRAIN class count below two; no reliable stratified CV.')
            model = new_model().fit(feat[kind], y)
            check_convergence(model)
            assert np.array_equal(model.classes_, classes)
            models[kind] = model
            fits[kind] = dict(iterations=model[-1].n_iter_.tolist(), n_features=feat[kind].shape[1],
                             missing_features=int(np.sum(~np.isfinite(feat[kind]))))
        model_path = run / 'models' / (dataset + '.pkl')
        model_path.parent.mkdir(parents=True, exist_ok=True)
        model_path.write_bytes(pickle.dumps(models, protocol=5))
        cv_path = run / 'train_features' / (dataset + '_cv_predictions.npz')
        save_npz(cv_path, labels=y, **cv_predictions)
        summary['datasets'][dataset] = dict(**spec, **member,
            archive=downloads['datasets'][dataset]['archive'], archive_sha256=downloads['datasets'][dataset]['sha256'],
            shape=list(x.shape), class_labels=classes.tolist(), class_counts=dict(zip(map(str, classes), map(int, counts))),
            global_train_mean=float(x.mean(dtype=np.float64)), global_train_std=float(x.std(dtype=np.float64)),
            row_mean_abs_max=float(np.max(np.abs(x.mean(axis=1, dtype=np.float64)))),
            row_std_minmax=[float(x.std(axis=1,dtype=np.float64).min()), float(x.std(axis=1,dtype=np.float64).max())],
            max_abs=float(np.max(np.abs(x))), constant_rows=int(np.sum(np.ptp(x,axis=1)==0)),
            normalization=dict(mean=0., std=1., policy='identity, official values retained'),
            traditional_first_minimum_quantiles={str(q):float(np.quantile(lags,q)) for q in (0,.5,.9,.95,.99,1)},
            L16_first_minimum_right_neighbor_coverage=float(np.mean(lags+1<=16)),
            train_cv=cv, fit_info=fits, catch22_feature_names=names,
            models=str(model_path.relative_to(run)), models_sha256=sha(model_path),
            train_features=str(feature_path.relative_to(run)), train_features_sha256=sha(feature_path),
            train_npz=str(input_path.relative_to(run)), train_npz_sha256=sha(input_path),
            cv_predictions=str(cv_path.relative_to(run)), cv_predictions_sha256=sha(cv_path))
        print(json.dumps(dict(stage='train_prepared', dataset=dataset, shape=list(x.shape),
            min_class_count=int(counts.min()), cv={k:{a:b for a,b in v.items() if a!='folds_info'} for k,v in cv.items()},
            L16_coverage=summary['datasets'][dataset]['L16_first_minimum_right_neighbor_coverage'])), flush=True)
    assert producers == training_producers(), 'Training producers changed during preparation'
    summary.update(passed=True, completed_utc=now())
    write(record, summary)
    return summary


def bind_test(run):
    from . import scan
    scan.setup_runtime()
    scan.verify(run, require_test=False)
    setup_runtime()
    protocol_sha = sha(run / 'PROTOCOL.json')
    target = run / 'TEST_BINDING.json'
    if target.exists():
        scan.verify(run, require_test=True)
        return json.loads(target.read_text(encoding='utf-8'))
    prep = json.loads((run / 'TRAIN_PREPARATION.json').read_text(encoding='utf-8'))
    binding = dict(protocol_sha256=protocol_sha, bound_utc=now(), datasets={},
        task_predictions_computed=False, policy='All official records, no filtering; parameters/models already frozen.')
    for dataset, spec in DATASETS.items():
        x, y, member = parse_member(run, dataset, 'TEST')
        assert set(np.unique(y)) == set(prep['datasets'][dataset]['class_labels'])
        path = run / 'inputs' / (dataset + '_test.npz')
        if path.exists():
            with np.load(path) as saved:
                assert np.array_equal(saved['values'].view('u4'),x.view('u4')) and np.array_equal(saved['labels'],y)
        else:
            save_npz(path, values=x, labels=y)
        binding['datasets'][dataset] = dict(npz_sha256=sha(path), count=spec['test'], length=spec['length'],
            classes=spec['classes'], labels={str(k):int(np.sum(y==k)) for k in np.unique(y)}, **member)
    write(target, binding)
    scan.verify(run, require_test=True)
    print(json.dumps(dict(stage='test_bound', protocol_sha256=protocol_sha,
                         counts={d:r['count'] for d,r in binding['datasets'].items()})), flush=True)
    return binding


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',type=Path,default=DEFAULT_RUN)
    actions=parser.add_mutually_exclusive_group(required=True)
    actions.add_argument('--download',action='store_true')
    actions.add_argument('--prepare-train',action='store_true')
    actions.add_argument('--bind-test',action='store_true')
    args=parser.parse_args()
    args.run.mkdir(parents=True,exist_ok=True)
    if args.download:
        download(args.run)
    elif args.prepare_train:
        prepare_train(args.run)
    else:
        bind_test(args.run)


if __name__=='__main__':
    main()
