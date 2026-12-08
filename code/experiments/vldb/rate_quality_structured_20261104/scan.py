"""Checkpointed compression only; downstream scores are computed separately.

This module imports the unchanged tested codec and container. It never invokes
the historical driver, changes old outputs, or trains a model.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import traceback

ROOT = Path(__file__).resolve().parents[3]
OLD = ROOT / 'experiments/results/vldb_acf_forda_fordb_20261028_v1'
DEFAULT_RUN = ROOT / 'experiments/results/vldb_rate_quality_structured_20261104_v1'
DEFAULT_WORK = Path.home() / '.cache/vldb_rate_quality_structured_20261104_v1'
DATASETS = {'Phoneme': 1896, 'LargeKitchenAppliances': 375}
LENGTHS = {'Phoneme': 1024, 'LargeKitchenAppliances': 720}
TRAIN_COUNTS = {'Phoneme': 214, 'LargeKitchenAppliances': 375}
BACKENDS = ('sz3', 'zfp')
CONTROLS = ('native_E', 'framework_E', 'framework_ER')
GRID = tuple(2. ** (-k / 2.) for k in range(9))
CHUNK = 16
MIN_FREE_BYTES = 3 * 1024 ** 3


def now():
    from datetime import datetime, timezone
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


def write_bytes(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_bytes(value)
    temporary.replace(path)


def save_npy(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('wb') as stream:
        np.save(stream, values)
    temporary.replace(path)


def setup_runtime():
    global np, codec, container
    sys.path.insert(0, str(OLD / 'deps'))
    sys.path.insert(0, str(ROOT / 'tmp/vldb_main_20260907_python_deps'))
    sys.path.insert(0, str(ROOT))
    runtime_protocol = Path(os.environ.get('JOINTZIP_RUNTIME_CONFIG', OLD / 'PROTOCOL.json'))
    protocol = json.loads(runtime_protocol.read_text(encoding='utf-8'))
    os.environ.update(protocol['runtime_environment'])
    os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                      MKL_NUM_THREADS='1')
    import numpy as np
    from experiments.vldb.framework_ablation_20261017 import codec, container


def expected_protocol_config():
    return {
        'schema': 'jointzip.rate-quality-structured.fixed-grid.v1',
        'datasets': DATASETS, 'lengths': LENGTHS, 'train_counts': TRAIN_COUNTS,
        'backends': list(BACKENDS),
        'controls': list(CONTROLS), 'epsilon_grid': list(GRID),
        'epsilon_grid_definition': '2**(-k/2), integer k=0..8',
        'max_lag': 16, 'ER_rho': .99,
        'fresh_targets': ['ER', 'ERA_tau005', 'ERA_tau001'],
        'chunk_size': CHUNK, 'lossless_endpoint': 'per-window Zstd3 in complete JZF1',
        'fresh_grid_conditions': 108, 'reused_grid_conditions': 0,
        'additional_fresh_ERA_conditions': 8, 'lossless_conditions': 4,
        'fresh_lossy_conditions': 116, 'base_condition_count': 120,
        'fresh_grid_windows': 122634, 'all_grid_windows': 122634,
        'fresh_lossy_windows': 131718, 'base_windows': 136260,
        'input_format': 'Official UCR values cast to float32, no additional scaling; integer multiclass labels.',
        'test_access': 'Official archive sealed before protocol freeze; TEST parsed only after freeze into separately hash-bound input files.',
        'smoke_rows': 'first two official TRAIN rows per dataset; no labels/scores',
        'accounting': 'raw float32 TEST bytes / complete independently decoded JZF1 bytes',
        'comparison': 'Within dataset/backend/consumer; exact measured points; no interpolation.',
        'native_failure': 'Retain numerical contract failures, mark invalid for E-constrained comparisons.',
        'selection': 'Grid and bounded byte-only refinement frozen before new TEST scoring.',
        'refinement': {
            'rounds': 4, 'relative_budget_gap_goal': .01,
            'targets': ['ER', 'ERA_tau005', 'ERA_tau001'],
            'controls': list(CONTROLS), 'max_extra_conditions': 144,
            'rule': 'Use only full-file bytes and E-validity. Among all adjacent tested epsilon pairs straddling target bytes, choose smallest maximum relative endpoint byte gap, then smallest logarithmic epsilon width, then lower epsilon. Test geometric midpoint. Deduplicate proposals across targets.',
            'stop': 'Smallest feasible epsilon has at most 1% unused target bytes, or no untested interior straddling pair, or four rounds exhausted. Native ZFP additionally stops intervals with no new interior effective power-of-two tolerance.',
            'labels_or_model_scores_used': False,
        },
        'scope': 'Exploratory fixed two-dataset follow-up selected from temporal-structure literature before accessing their TEST outcomes. Report both datasets and all controls.',
    }


def condition_specs():
    output = []
    for dataset in DATASETS:
        for backend in BACKENDS:
            for control in CONTROLS:
                for k, epsilon in enumerate(GRID):
                    output.append(dict(
                        name=f'{dataset}_{backend}_{control}_e{k:02d}',
                        dataset=dataset, backend=backend, control=control,
                        grid_index=k, epsilon=epsilon, tau=-1.,
                        rho=.99 if control == 'framework_ER' else -1.,
                        framework=control != 'native_E', max_lag=16, origin='primary_grid',
                        reuse_arm=None, target_arm='ER' if control == 'framework_ER' and k == 0 else None))
            for arm, tau in [('ERA_tau005', .05), ('ERA_tau001', .01)]:
                output.append(dict(name=f'{dataset}_{backend}_{arm}',
                    dataset=dataset, backend=backend, control=arm,
                    grid_index=None, epsilon=1., tau=tau, rho=.99,
                    framework=True, max_lag=16, reuse_arm=None, target_arm=arm, origin='fresh_target'))
            output.append(dict(name=f'{dataset}_{backend}_lossless',
                dataset=dataset, backend=backend, control='lossless',
                grid_index=None, epsilon=0., tau=0., rho=1., framework=False,
                max_lag=16, reuse_arm=None, target_arm=None, origin='lossless'))
    return output


def source_files(run):
    """Only TRAIN artifacts and sealed archives enter the pre-TEST freeze."""
    files = [OLD / 'PROTOCOL.json', run / 'TRAIN_PREPARATION.json', run / 'DOWNLOADS.json']
    for dataset in DATASETS:
        files += [run / 'rawdata' / f'{dataset}.zip',
                  run / 'inputs' / f'{dataset}_train.npz',
                  run / 'models' / f'{dataset}.pkl',
                  run / 'train_features' / f'{dataset}.npz',
                  run / 'train_features' / f'{dataset}_cv_predictions.npz']
    return files


def producer_files():
    files = list(Path(__file__).parent.glob('*.py'))
    historical = json.loads((OLD / 'PROTOCOL.json').read_text())
    files += [ROOT / path for path in historical['producer_sha256']]
    files += [ROOT / 'experiments/vldb/framework_ablation_20261017' / name
              for name in ('codec.py', 'container.py', 'native_cache.py')]
    files += [ROOT / 'experiments/vldb/main_benchmark/modern_codecs.py']
    return sorted(set(files))


def check_free(run):
    free = shutil.disk_usage(run).free
    if free < MIN_FREE_BYTES:
        raise RuntimeError(f'Checkpoint-preserving stop: run volume has {free} bytes free; '
                           f'at least {MIN_FREE_BYTES} required.')


def validate_old():
    """Validate the unchanged codec/runtime provider without reading its data."""
    p = json.loads((OLD / 'PROTOCOL.json').read_text())
    for backend in BACKENDS:
        if codec.identity(backend) != p['native'][backend]:
            raise RuntimeError('Historical native backend identity differs: ' + backend)
    for relative, digest in p['producer_sha256'].items():
        if sha(ROOT / relative) != digest:
            raise RuntimeError('Historical producer differs: ' + relative)
    for path, digest in p['runtime_sha256'].items():
        if sha(path) != digest:
            raise RuntimeError('Historical runtime differs: ' + path)
    for relative, digest in p['dependency_sha256'].items():
        if sha(OLD / relative) != digest:
            raise RuntimeError('Historical dependency differs: ' + relative)
    return p


def load_input(run, dataset, split):
    if split not in ('train', 'test'):
        raise ValueError('Unknown input split: ' + split)
    if split == 'test':
        if not (run / 'PROTOCOL.json').exists() or not (run / 'TEST_BINDING.json').exists():
            raise RuntimeError('TEST data must be bound after protocol freeze before access.')
        binding = json.loads((run / 'TEST_BINDING.json').read_text())
        if binding['protocol_sha256'] != sha(run / 'PROTOCOL.json'):
            raise RuntimeError('TEST binding has a different frozen protocol.')
    path = run / 'inputs' / f'{dataset}_{split}.npz'
    with np.load(path, allow_pickle=False) as saved:
        values = saved['values']
        labels = saved['labels'] if split == 'train' else None
    count = TRAIN_COUNTS[dataset] if split == 'train' else DATASETS[dataset]
    if values.dtype != np.float32 or values.shape != (count, LENGTHS[dataset]):
        raise RuntimeError(f'Input values shape/dtype differs: {path}')
    if split == 'train' and (labels.dtype != np.int64 or labels.shape != (count,)):
        raise RuntimeError(f'Input label shape/dtype differs: {path}')
    if not np.isfinite(values).all():
        raise RuntimeError(f'Input has nonfinite values: {path}')
    return np.ascontiguousarray(values)


def training_smoke_binding(run):
    return dict(source_sha256={str(f.relative_to(ROOT)): sha(f) for f in source_files(run)},
                producer_sha256={str(f.relative_to(ROOT)): sha(f) for f in producer_files()},
                native={b: codec.identity(b) for b in BACKENDS})


def smoke_condition_specs():
    return [s for s in condition_specs()
            if s['grid_index'] in (0, 4, 8) or s['control'] not in CONTROLS]


def validate_smoke(run, smoke):
    expected_names = sorted(s['name'] for s in smoke_condition_specs())
    if not smoke['passed'] or smoke['config'] != expected_protocol_config():
        raise RuntimeError('Run the current TRAIN smoke before freezing.')
    if (smoke['conditions'] != 48 or smoke['windows'] != 96
            or sorted(r['condition'] for r in smoke['rows']) != expected_names
            or any(r['audit']['windows'] != 2 for r in smoke['rows'])
            or smoke['test_inputs_accessed'] is not False or smoke['test_scores_accessed'] is not False):
        raise RuntimeError('TRAIN smoke coverage or no-TEST evidence differs.')
    if smoke['binding'] != training_smoke_binding(run):
        raise RuntimeError('TRAIN inputs, models, producer code or native identity changed after smoke.')
    for row in smoke['rows']:
        if sha(run / 'smoke' / (row['condition'] + '.jzf')) != row['stream_sha256']:
            raise RuntimeError('TRAIN smoke full-file evidence differs: ' + row['condition'])


def validate_training(run):
    if not (run / 'TRAIN_PREPARATION.json').exists():
        raise RuntimeError('Complete TRAIN preparation before smoke or scientific freeze.')
    from experiments.vldb.rate_quality_structured_20261104 import prepare_data
    training = prepare_data.prepare_train(run)
    if not training['passed'] or set(training['datasets']) != set(DATASETS):
        raise RuntimeError('TRAIN preparation is incomplete or dataset roster differs.')
    return training


def prepare(run):
    if (run / 'PROTOCOL.json').exists():
        return verify(run, require_test=False)
    old = validate_old()
    validate_training(run)
    for dataset in DATASETS:
        load_input(run, dataset, 'train')
    smoke = json.loads((run / 'SMOKE.json').read_text())
    validate_smoke(run, smoke)
    p = dict(config=expected_protocol_config(), created_utc=now(),
             historical_protocol_sha256=sha(OLD / 'PROTOCOL.json'),
             source_sha256={str(f.relative_to(ROOT)): sha(f) for f in source_files(run)},
             producer_sha256={str(f.relative_to(ROOT)): sha(f) for f in producer_files()},
             runtime_sha256=old['runtime_sha256'],
             dependency_sha256=old['dependency_sha256'],
             native={b: codec.identity(b) for b in BACKENDS},
             smoke_sha256=sha(run / 'SMOKE.json'), conditions=condition_specs())
    write(run / 'PROTOCOL.json', p)
    return p


def verify(run, require_test=True):
    p = json.loads((run / 'PROTOCOL.json').read_text())
    if p['config'] != expected_protocol_config() or p['conditions'] != condition_specs():
        raise RuntimeError('Frozen configuration differs.')
    for backend in BACKENDS:
        if codec.identity(backend) != p['native'][backend]:
            raise RuntimeError('Frozen native backend identity differs: ' + backend)
    for key in ('source_sha256', 'producer_sha256'):
        for relative, digest in p[key].items():
            if sha(ROOT / relative) != digest:
                raise RuntimeError('Frozen file differs: ' + relative)
    for path, digest in p['runtime_sha256'].items():
        if sha(path) != digest:
            raise RuntimeError('Frozen runtime differs: ' + path)
    for relative, digest in p['dependency_sha256'].items():
        if sha(OLD / relative) != digest:
            raise RuntimeError('Frozen dependency differs: ' + relative)
    if sha(run / 'SMOKE.json') != p['smoke_sha256']:
        raise RuntimeError('Frozen TRAIN smoke differs.')
    if require_test:
        binding = json.loads((run / 'TEST_BINDING.json').read_text())
        if binding['protocol_sha256'] != sha(run / 'PROTOCOL.json'):
            raise RuntimeError('TEST binding has a different frozen protocol.')
        if set(binding['datasets']) != set(DATASETS):
            raise RuntimeError('TEST binding dataset roster differs.')
        for dataset, count in DATASETS.items():
            record = binding['datasets'][dataset]
            if record['count'] != count or record['length'] != LENGTHS[dataset]:
                raise RuntimeError('TEST binding dimensions differ: ' + dataset)
            if sha(run / 'inputs' / f'{dataset}_test.npz') != record['npz_sha256']:
                raise RuntimeError('Frozen TEST input differs: ' + dataset)
    return p


def smoke(run, work):
    """Exercise every arm on deterministic TRAIN records without opening TEST."""
    validate_old()
    validate_training(run)
    binding = training_smoke_binding(run)
    rows, diagnostics = [], {}
    cache_roots = {b: codec.NativeCandidateCache(work / 'smoke_cache' / b) for b in BACKENDS}
    smoke_specs = smoke_condition_specs()
    assert len(smoke_specs) == 48
    try:
        for dataset in DATASETS:
            train = load_input(run, dataset, 'train')
            centered = train.astype(np.float64) - train.mean(axis=1, dtype=np.float64)[:, None]
            diagnostics[dataset] = dict(train_rows=len(train), length=LENGTHS[dataset],
                train_constant_rows=int(np.count_nonzero(np.sum(centered*centered, axis=1) <= 1e-15)),
                train_nonfinite_values=0, smoke_rows=[0, 1], max_abs_train=float(np.max(np.abs(train))))
            x = np.ascontiguousarray(train[:2, None, :])
            for spec in smoke_specs:
                if spec['dataset'] != dataset:
                    continue
                check_free(run)
                backend, control = spec['backend'], spec['control']
                started = time.perf_counter()
                temporary_root = work / 'smoke_encoding'
                temporary_root.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(prefix='train_', dir=str(temporary_root)) as temporary:
                    folder = Path(temporary)
                    if control == 'lossless':
                        records = [dict(kind=0, cap=0., base=codec.zstd.ZstdCompressor(level=3).compress(row.tobytes()),
                                        correction=b'', count=0) for row in x[:, 0, :]]
                        payload, _ = codec._frame(backend, x.shape, spec['epsilon'], spec['tau'],
                                                  spec['rho'], spec['max_lag'], records)
                        expected = x
                    else:
                        result = codec.encode(backend, x, spec['epsilon'], spec['tau'], spec['rho'],
                            spec['max_lag'], spec['framework'], folder, native_cache=cache_roots[backend])
                        payload, expected = result.payload, result.reconstruction
                    full, _ = container.frame(payload,
                        dict(task='classification', mean=0., std=1., channel=dataset), 'train', x.shape)
                    target = run / 'smoke' / f"{spec['name']}.jzf"
                    write_bytes(target, full)
                    restored, _ = container.decode(target.read_bytes(), folder / 'complete_decode')
                    if not np.isfinite(restored).all():
                        raise RuntimeError('TRAIN smoke reconstructed nonfinite values: ' + spec['name'])
                    assert np.array_equal(restored.view('u4'), expected.view('u4'))
                    audit = codec.audit(x, restored, spec['epsilon'], spec['tau'], spec['rho'], spec['max_lag'])
                    numerical_valid = audit['numerical_pass_windows'] == 2
                    if control != 'native_E' and not numerical_valid:
                        raise RuntimeError('TRAIN smoke framework/lossless constraint violation: ' + spec['name'])
                row = dict(condition=spec['name'], dataset=dataset, backend=backend, control=control,
                           epsilon=spec['epsilon'], tau=spec['tau'], seconds=time.perf_counter()-started,
                           full_bytes=len(full), CR=x.nbytes/len(full), numerical_valid=numerical_valid,
                           stream_sha256=sha(target), audit=audit)
                rows.append(row)
                write(run / 'SMOKE_PROGRESS.json', dict(rows=rows, diagnostics=diagnostics, updated_utc=now()))
                print(json.dumps({k: v for k, v in row.items() if k != 'audit'}), flush=True)
    finally:
        for cache in cache_roots.values():
            cache.close()
    validate_old()
    if binding != training_smoke_binding(run):
        raise RuntimeError('TRAIN sources, producer code or backend identity changed during smoke.')
    write(run / 'SMOKE.json', dict(passed=True, config=expected_protocol_config(), conditions=48, windows=96,
                                  binding=binding,
                                  rows=rows, diagnostics=diagnostics, completed_utc=now(),
                                  test_inputs_accessed=False, test_scores_accessed=False))


def chunk_task(task):
    setup_runtime()
    run_s, work_s, dataset, backend, start, stop, protocol_sha, requested_specs = task
    run, work = Path(run_s), Path(work_s)
    x = np.ascontiguousarray(load_input(run, dataset, 'test')[start:stop, None, :])
    source_sha = hashlib.sha256(x.tobytes()).hexdigest()
    native_cache = codec.NativeCandidateCache(work / 'native_cache' / backend)
    records = []
    try:
        for spec in requested_specs:
            if spec['dataset'] != dataset or spec['backend'] != backend or spec['reuse_arm'] or spec['control'] == 'lossless':
                continue
            folder = run / 'chunks' / spec['name'] / f'{start:04d}_{stop:04d}'
            receipt = folder / 'COMPLETE.json'
            if receipt.exists():
                saved = json.loads(receipt.read_text())
                if saved['source_sha256'] != source_sha or saved['condition'] != spec or saved['protocol_sha256'] != protocol_sha:
                    raise RuntimeError('Checkpoint binding differs: ' + str(receipt))
                for name, digest in saved['files'].items():
                    if sha(folder / name) != digest:
                        raise RuntimeError('Checkpoint bytes differ: ' + str(folder / name))
                records.append(dict(condition=spec['name'], reused=True))
                continue
            check_free(run)
            folder.mkdir(parents=True, exist_ok=True)
            started = time.perf_counter()
            temporary_root = work / 'encoding'
            temporary_root.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix='chunk_', dir=str(temporary_root)) as temporary:
                encoded = codec.encode(backend, x, spec['epsilon'], spec['tau'], spec['rho'],
                                       spec['max_lag'], spec['framework'], Path(temporary),
                                       native_cache=native_cache)
            if not np.isfinite(encoded.reconstruction).all():
                raise RuntimeError('Nonfinite native reconstruction: ' + spec['name'])
            valid = encoded.metadata['audit']['numerical_pass_windows'] == len(x)
            if spec['framework'] and not valid:
                raise RuntimeError('Framework contract violation: ' + spec['name'])
            write_bytes(folder / 'stream.jzp', encoded.payload)
            save_npy(folder / 'decoded.npy', encoded.reconstruction)
            write(folder / 'metadata.json', encoded.metadata)
            saved = dict(condition=spec, start=start, stop=stop, source_sha256=source_sha,
                         protocol_sha256=protocol_sha, numerical_valid=valid,
                         seconds=time.perf_counter()-started,
                         files={name: sha(folder / name) for name in ('stream.jzp', 'decoded.npy', 'metadata.json')})
            write(receipt, saved)
            records.append(dict(condition=spec['name'], reused=False,
                                numerical_valid=valid, seconds=saved['seconds']))
            print(json.dumps(dict(stage='chunk', start=start, stop=stop, **records[-1])), flush=True)
    finally:
        native_cache.close()
    return records


def compress_specs(run, work, workers, specs, phase):
    protocol_sha = sha(run / 'PROTOCOL.json')
    tasks = [(str(run), str(work), dataset, backend, start, min(start+CHUNK, count), protocol_sha,
              [s for s in specs if s['dataset'] == dataset and s['backend'] == backend])
             for dataset, count in DATASETS.items() for backend in BACKENDS
             if any(s['dataset'] == dataset and s['backend'] == backend for s in specs)
             for start in range(0, count, CHUNK)]
    finished = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(chunk_task, task): task for task in tasks}
        try:
            for future in as_completed(futures):
                future.result()
                finished += 1
                write(run / 'STATUS.json', dict(phase=phase, groups_completed=finished,
                      groups_total=len(tasks), updated_utc=now()))
        except BaseException:
            for future in futures:
                future.cancel()
            # Running chunks may finish, but do not start the remaining roster.
            pool.shutdown(wait=True, cancel_futures=True)
            raise
    return len(tasks)


def compress(run, work, workers):
    verify(run)
    groups = compress_specs(run, work, workers, condition_specs(), 'primary_compression')
    write(run / 'COMPRESSION_COMPLETE.json', dict(complete=True,
          groups=groups, fresh_grid_windows=122634, fresh_conditions=116,
          fresh_grid_conditions=108, fresh_lossy_windows=131718, additional_fresh_ERA_conditions=8,
          protocol_sha256=sha(run / 'PROTOCOL.json'), completed_utc=now()))


def assemble_specs(run, work, specs):
    summaries = []
    for spec in specs:
        check_free(run)
        name, dataset = spec['name'], spec['dataset']
        receipt_path = run / 'assembled' / name / 'COMPLETE.json'
        if receipt_path.exists():
            receipt = json.loads(receipt_path.read_text())
            assert receipt['condition'] == spec
            assert receipt['protocol_sha256'] == sha(run / 'PROTOCOL.json')
            row = receipt['summary']
            for path_key, hash_key in [('stream_path', 'stream_sha256'),
                                       ('reconstruction_path', 'reconstruction_sha256')]:
                assert sha(ROOT / row[path_key]) == row[hash_key]
            assert sha(run / 'audits' / (name + '.json')) == receipt['audit_sha256']
            summaries.append(row)
            continue
        x = np.ascontiguousarray(load_input(run, dataset, 'test')[:, None, :])
        count = len(x)
        records, parts = [], []
        if spec['control'] == 'lossless':
            records = [dict(kind=0, cap=0., base=codec.zstd.ZstdCompressor(level=3).compress(row.tobytes()),
                            correction=b'', count=0) for row in x[:, 0, :]]
            restored = x.copy()
        else:
            for start in range(0, count, CHUNK):
                stop = min(start + CHUNK, count)
                folder = run / 'chunks' / name / f'{start:04d}_{stop:04d}'
                receipt = json.loads((folder / 'COMPLETE.json').read_text())
                assert receipt['condition'] == spec and receipt['protocol_sha256'] == sha(run / 'PROTOCOL.json')
                assert receipt['source_sha256'] == hashlib.sha256(x[start:stop].tobytes()).hexdigest()
                for file, digest in receipt['files'].items():
                    assert sha(folder / file) == digest
                header, saved_records = codec.unframe((folder / 'stream.jzp').read_bytes())
                assert header == dict(codec=spec['backend'], shape=(stop-start, 1, LENGTHS[dataset]),
                    epsilon=spec['epsilon'], tau=spec['tau'], rho=spec['rho'], max_lag=16)
                records.extend(saved_records)
                parts.append(np.load(folder / 'decoded.npy'))
            restored = np.concatenate(parts, axis=0)
        inner, _ = codec._frame(spec['backend'], restored.shape, spec['epsilon'],
                                spec['tau'], spec['rho'], 16, records)
        full, _ = container.frame(inner, dict(task='classification', mean=0., std=1., channel=dataset), 'test', restored.shape)
        stream = run / 'artifacts' / (name + '.jzf')
        write_bytes(stream, full)
        decoded, _ = container.decode(stream.read_bytes(), work / 'complete_decode' / name)
        assert np.array_equal(decoded.view('u4'), restored.view('u4'))
        reconstruction_path = run / 'reconstructions' / (name + '.npy')
        save_npy(reconstruction_path, decoded)
        if not np.isfinite(decoded).all():
            raise RuntimeError('Nonfinite final reconstruction: ' + name)
        checks = codec.audit(x, decoded, spec['epsilon'], spec['tau'], spec['rho'], 16)
        numerical_valid = checks['numerical_pass_windows'] == count
        if (spec['framework'] or spec['control'] == 'lossless') and not numerical_valid:
            raise RuntimeError('Final contract violation: ' + name)
        assert len(records) == count
        write(run / 'audits' / (name + '.json'), checks)
        row = dict(**spec, windows=count, full_bytes=len(full), raw_bytes=x.nbytes,
                   CR=x.nbytes/len(full), stream_path=str(stream.relative_to(ROOT)),
                   stream_sha256=sha(stream), reconstruction_path=str(reconstruction_path.relative_to(ROOT)),
                   reconstruction_sha256=sha(reconstruction_path),
                   max_E=checks['max_abs_error'], min_R=checks['min_pearson'],
                   max_slice_ACF=checks['max_acf_error'],
                   enabled_strict_pass=checks['strict_pass_windows'],
                   enabled_numerical_pass=checks['numerical_pass_windows'], numerical_valid=numerical_valid,
                   lossless_windows=sum(r['kind'] == 0 for r in records),
                   repair_values=sum(r['count'] for r in records),
                   correction_bytes=sum(len(r['correction']) for r in records))
        write(receipt_path, dict(condition=spec, summary=row,
              protocol_sha256=sha(run / 'PROTOCOL.json'),
              audit_sha256=sha(run / 'audits' / (name + '.json')),
              completed_utc=now()))
        summaries.append(row)
        write(run / 'ASSEMBLY_PROGRESS.json', dict(conditions=summaries, updated_utc=now()))
        print(json.dumps(dict(stage='assembled', condition=name, CR=row['CR'], valid=numerical_valid)), flush=True)
    return summaries


def save_conditions(run, summaries):
    csv_path = run / 'conditions.csv'
    temporary = csv_path.with_suffix('.csv.tmp')
    with temporary.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    temporary.replace(csv_path)


def assemble(run, work):
    verify(run)
    compressed = json.loads((run / 'COMPRESSION_COMPLETE.json').read_text())
    assert compressed['complete'] and compressed['protocol_sha256'] == sha(run / 'PROTOCOL.json')
    summaries = assemble_specs(run, work, condition_specs())
    assert len(summaries) == 120
    save_conditions(run, summaries)
    write(run / 'BASE_ASSEMBLY_COMPLETE.json', dict(complete=True, conditions=summaries,
          protocol_sha256=sha(run / 'PROTOCOL.json'), completed_utc=now(),
          downstream_scoring_started=False))
    write(run / 'STATUS.json', dict(phase='ready_for_byte_only_refinement', updated_utc=now()))
    return summaries


def next_refinement(rows, target_bytes, backend, control):
    """Pure, label-blind decision from complete-file byte measurements only.

    Rows must be for one dataset/backend; no accuracy or prediction fields are
    read. The lossless endpoint can satisfy a budget but is not interpolated.
    """
    if target_bytes <= 0:
        raise ValueError('Target bytes must be positive.')
    pool = [r for r in rows if r['backend'] == backend
            and r['control'] in (control, 'lossless') and r['numerical_valid']]
    unique = {}
    for row in pool:
        epsilon = float(row['epsilon'])
        old = unique.get(epsilon)
        if old is not None and int(old['full_bytes']) != int(row['full_bytes']):
            raise ValueError('Same epsilon has conflicting measured file sizes.')
        if old is None or row['name'] < old['name']:
            unique[epsilon] = row
    ordered = sorted(unique.values(), key=lambda r: (r['epsilon'], r['name']))
    feasible = [r for r in ordered if r['full_bytes'] <= target_bytes]
    selected = min(feasible, key=lambda r: (r['epsilon'], r['full_bytes'], r['name'])) if feasible else None
    decision = dict(target_bytes=int(target_bytes), backend=backend, control=control,
                    selected_condition=selected['name'] if selected else None,
                    selected_epsilon=float(selected['epsilon']) if selected else None,
                    selected_full_bytes=int(selected['full_bytes']) if selected else None,
                    relative_unused_budget=(target_bytes-selected['full_bytes'])/target_bytes if selected else None,
                    epsilon=None, bracket=None)
    if selected is not None and (target_bytes-selected['full_bytes'])/target_bytes <= .01:
        return dict(decision, reason='matched_within_1pct')
    if selected is not None and selected['control'] == 'lossless':
        return dict(decision, reason='exact_endpoint_fits_budget')
    positive = [r for r in ordered if r['epsilon'] > 0 and r['control'] == control]
    pairs = []
    plateaus = []
    for left, right in zip(positive[:-1], positive[1:]):
        a, b = float(left['epsilon']), float(right['epsilon'])
        ba, bb = int(left['full_bytes']), int(right['full_bytes'])
        if not min(ba, bb) <= target_bytes < max(ba, bb):
            continue
        rank = (max(abs(ba-target_bytes), abs(bb-target_bytes))/target_bytes,
                math.log(b/a), a)
        midpoint = math.exp((math.log(a)+math.log(b))/2.)
        if not a < midpoint < b or midpoint in unique:
            continue
        pair = dict(lower_condition=left['name'], upper_condition=right['name'],
                    lower_epsilon=a, upper_epsilon=b, lower_bytes=ba, upper_bytes=bb,
                    ranking=list(rank), epsilon=midpoint)
        if backend == 'zfp' and control == 'native_E':
            # With adjacent effective exponents, every interior request maps
            # to an already measured native reconstruction. Header-size noise
            # is not a new compression-quality operating point.
            if math.floor(math.log2(b)) - math.floor(math.log2(a)) <= 1:
                plateaus.append(pair)
                continue
        pairs.append((rank, pair))
    if pairs:
        _, pair = min(pairs, key=lambda item: item[0])
        decision.update(epsilon=pair['epsilon'], bracket=pair)
        return dict(decision, reason='probe_geometric_midpoint')
    if plateaus:
        decision['bracket'] = min(plateaus, key=lambda pair: pair['ranking'])
        return dict(decision, reason='native_zfp_effective_plateau')
    return dict(decision, reason='no_straddling_interval')


def refinement_spec(dataset, backend, control, epsilon):
    hexadecimal = float(epsilon).hex()
    suffix = hashlib.sha256(hexadecimal.encode()).hexdigest()[:16]
    return dict(name=f'{dataset}_{backend}_{control}_r{suffix}',
                dataset=dataset, backend=backend, control=control,
                grid_index=None, epsilon=float(epsilon), tau=-1.,
                rho=.99 if control == 'framework_ER' else -1.,
                framework=control != 'native_E', max_lag=16,
                reuse_arm=None, target_arm=None, origin='byte_refinement')


def refinement_decisions(rows):
    decisions, proposals = [], {}
    for dataset in DATASETS:
        for backend in BACKENDS:
            group = [r for r in rows if r['dataset'] == dataset and r['backend'] == backend]
            for control in CONTROLS:
                for target_arm in ('ER', 'ERA_tau005', 'ERA_tau001'):
                    targets = [r for r in group if r['target_arm'] == target_arm]
                    assert len(targets) == 1
                    target = targets[0]
                    decision = next_refinement(group, target['full_bytes'], backend, control)
                    decision.update(dataset=dataset, target_arm=target_arm,
                                    target_condition=target['name'],
                                    target_stream_sha256=target['stream_sha256'])
                    if decision['epsilon'] is not None:
                        spec = refinement_spec(dataset, backend, control, decision['epsilon'])
                        decision['proposed_condition'] = spec['name']
                        proposals[spec['name']] = spec
                    else:
                        decision['proposed_condition'] = None
                    decisions.append(decision)
    assert len(decisions) == 36
    return decisions, [proposals[name] for name in sorted(proposals)]


def refine(run, work, workers):
    verify(run)
    if (run / 'ASSEMBLY_COMPLETE.json').exists():
        prior = json.loads((run / 'ASSEMBLY_COMPLETE.json').read_text())
        assert prior['complete'] and prior['protocol_sha256'] == sha(run / 'PROTOCOL.json')
        assert prior['refinement_complete_sha256'] == sha(run / 'REFINEMENT_COMPLETE.json')
        keys = list(condition_specs()[0])
        verified = assemble_specs(run, work, [{key: row[key] for key in keys} for row in prior['conditions']])
        assert verified == prior['conditions']
        save_conditions(run, verified)
        return verified
    base = json.loads((run / 'BASE_ASSEMBLY_COMPLETE.json').read_text())
    protocol_sha = sha(run / 'PROTOCOL.json')
    assert base['complete'] and base['protocol_sha256'] == protocol_sha
    # Revalidate persisted base receipts before any adaptive decisions.
    rows = assemble_specs(run, work, condition_specs())
    assert len(rows) == 120
    round_receipts = []
    for round_index in range(4):
        decisions, proposals = refinement_decisions(rows)
        binding = [dict(name=r['name'], dataset=r['dataset'], backend=r['backend'],
                        control=r['control'], epsilon=r['epsilon'], full_bytes=r['full_bytes'],
                        numerical_valid=r['numerical_valid'], stream_sha256=r['stream_sha256'])
                   for r in sorted(rows, key=lambda r: r['name'])]
        plan = dict(round_index=round_index, protocol_sha256=protocol_sha,
                    input_points=binding, decisions=decisions, proposals=proposals,
                    selection_used_labels_or_model_scores=False)
        round_folder = run / 'refinement' / f'round_{round_index:02d}'
        plan_path = round_folder / 'PLAN.json'
        if plan_path.exists():
            if json.loads(plan_path.read_text()) != plan:
                raise RuntimeError('Refinement plan differs on resume: ' + str(plan_path))
        else:
            write(plan_path, plan)
        if proposals:
            compress_specs(run, work, workers, proposals, f'byte_refinement_round_{round_index+1}')
            added = assemble_specs(run, work, proposals)
            assert len(added) == len(proposals)
            rows.extend(added)
        receipt = dict(complete=True, round_index=round_index, protocol_sha256=protocol_sha,
                       plan_sha256=sha(plan_path), added_conditions=[s['name'] for s in proposals],
                       condition_count=len(rows))
        complete_path = round_folder / 'COMPLETE.json'
        if complete_path.exists():
            assert json.loads(complete_path.read_text()) == receipt
        else:
            write(complete_path, receipt)
        round_receipts.append(dict(path=str(complete_path.relative_to(ROOT)), sha256=sha(complete_path)))
        write(run / 'REFINEMENT_PROGRESS.json', dict(conditions=rows, rounds=round_receipts,
                                                   updated_utc=now()))
        if not proposals:
            break
    final_decisions, unused_proposals = refinement_decisions(rows)
    for decision in final_decisions:
        if decision['epsilon'] is not None:
            decision['reason'] = 'four_round_limit_reached'
            decision['unexecuted_next_epsilon'] = decision['epsilon']
            decision['epsilon'] = None
            decision['proposed_condition'] = None
    assert 120 <= len(rows) <= 264 and len({r['name'] for r in rows}) == len(rows)
    save_conditions(run, rows)
    write(run / 'REFINEMENT_COMPLETE.json', dict(complete=True, protocol_sha256=protocol_sha,
          base_condition_count=120, added_condition_count=len(rows)-120,
          condition_count=len(rows), condition_names=[r['name'] for r in rows],
          stream_sha256={r['name']: r['stream_sha256'] for r in rows},
          rounds=round_receipts, final_decisions=final_decisions,
          selection_used_labels_or_model_scores=False, completed_utc=now()))
    write(run / 'ASSEMBLY_COMPLETE.json', dict(complete=True, conditions=rows,
          base_condition_count=120, condition_count=len(rows),
          protocol_sha256=protocol_sha, completed_utc=now(),
          refinement_complete_sha256=sha(run / 'REFINEMENT_COMPLETE.json'),
          downstream_scoring_started=False, valid_conditions=sum(r['numerical_valid'] for r in rows)))
    write(run / 'STATUS.json', dict(phase='ready_for_downstream_analysis', updated_utc=now()))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--work', type=Path, default=DEFAULT_WORK)
    parser.add_argument('--workers', type=int, default=4)
    actions = parser.add_mutually_exclusive_group(required=True)
    for action in ('smoke', 'prepare', 'compress', 'assemble', 'refine', 'all'):
        actions.add_argument('--' + action, action='store_true')
    args = parser.parse_args()
    if args.workers < 1 or args.workers > 4:
        raise ValueError('Workers must be between 1 and 4.')
    protected_runs = (OLD, ROOT / 'experiments/results/vldb_rate_quality_ford_20261104_v1')
    protected_work = ((Path.home() / '.cache/vldb_acf_forda_fordb_20261028_v1'),
                      (Path.home() / '.cache/vldb_rate_quality_ford_20261104_v1'))
    if args.run.resolve() in tuple(p.resolve() for p in protected_runs) or args.work in protected_work:
        raise ValueError('A new run and work directory are required.')
    args.run.mkdir(parents=True, exist_ok=True)
    args.work.mkdir(parents=True, exist_ok=True)
    import fcntl
    with (args.work / 'RUN.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        setup_runtime()
        driver = dict(pid=os.getpid(), parent_pid=os.getppid(), active=True,
                      started_utc=now(), workers=args.workers, run=str(args.run), work=str(args.work))
        write(args.run / 'DRIVER.json', driver)
        try:
            check_free(args.run)
            if args.smoke:
                smoke(args.run, args.work)
            elif args.prepare:
                prepare(args.run)
            else:
                if args.compress or args.all:
                    compress(args.run, args.work, args.workers)
                if args.assemble or args.all:
                    assemble(args.run, args.work)
                if args.refine or args.all:
                    refine(args.run, args.work, args.workers)
        except Exception:
            failure = dict(error=traceback.format_exc(), updated_utc=now())
            write(args.run / 'failures' / (str(time.time_ns()) + '.json'), failure)
            write(args.run / 'FAILED.json', failure)
            raise
        finally:
            write(args.run / 'DRIVER.json', dict(driver, active=False, finished_utc=now()))


if __name__ == '__main__':
    main()
