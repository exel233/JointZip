"""Explicit, separately bound CapnoBase MAT-v7.3 compatibility amendment.

The original protocol/producer files and all scientific decisions stay frozen.
This entry point checks both the original freeze and the supplemental manifest,
then injects only the local MAT reader used by the frozen data consumer module.
"""
from __future__ import annotations
import os
from pathlib import Path
import sys
import traceback

from .. import runtime as rt

REPAIR = rt.RUN / 'runtime/compatibility'
MANIFEST = REPAIR / 'COMPATIBILITY_V2.json'
DEPENDENCIES = rt.ROOT / 'experiments/storage/era_joint_search_20261117/compat_python_deps'


def verify_files(files):
    for path, expected in files.items():
        if rt.sha(Path(path)) != expected:
            raise RuntimeError('Compatibility amendment checksum mismatch: ' + path)


def verify_amendment():
    from .. import protocol
    original = protocol.verify()  # Never replace, suppress, or weaken this check.
    if rt.sha(MANIFEST) != rt.read(REPAIR / 'COMPATIBILITY_V2.sha256.json')['sha256']:
        raise RuntimeError('Compatibility amendment manifest changed')
    amendment = rt.read(MANIFEST)
    if amendment['protocol_sha256'] != rt.sha(rt.RUN / 'PROTOCOL.json'):
        raise RuntimeError('Compatibility amendment is for a different protocol')
    verify_files(amendment['implementation_sha256'])
    verify_files(amendment['dependency_sha256'])
    verify_files(amendment['preserved_science_sha256'])
    verify_files(amendment['capno_source_sha256'])
    verify_files(amendment['review_sha256'])
    if not all(rt.read(p).get('passed') for p in amendment['review_sha256']):
        raise RuntimeError('Compatibility amendment has an unpassed review')
    if len(original['base_conditions']) != 2890:
        raise RuntimeError('Unexpected original condition roster')
    return amendment


def bind_materialization(amendment):
    from .. import pipeline
    value = dict(schema='jointzip.compatibility-test-binding.v1',
                 protocol_sha256=amendment['protocol_sha256'],
                 compatibility_manifest_sha256=rt.sha(MANIFEST),
                 test_binding_sha256=rt.sha(rt.DATA / 'TEST_BINDING.json'),
                 val_selection_plan_sha256=rt.sha(rt.RUN / 'VAL_SELECTION_PLAN.json'),
                 reader_scope='MATLAB v7.3 format decoding of the three predeclared CapnoBase fields only',
                 source_files_unchanged=True, test_quality_used_for_repair=False)
    pipeline.commit(REPAIR / 'TEST_COMPATIBILITY_BINDING.json', value)


def install_adapter(amendment):
    from .. import data_consumers as dc
    from .. import protocol
    sys.path.insert(0, str(DEPENDENCIES))
    import h5py
    if h5py.__version__ != '3.11.0' or not Path(h5py.__file__).resolve().is_relative_to(DEPENDENCIES.resolve()):
        raise RuntimeError('Unexpected isolated HDF5 reader dependency')
    from . import capno_mat73
    original_prepare = dc.prepare
    original_evaluate = dc.evaluate
    dc.loadmat = capno_mat73.loadmat  # Local alias only; scipy.io is unchanged.

    def prepare(*args, **kwargs):
        include_test = kwargs.get('include_test', args[1] if len(args) > 1 else False)
        if include_test:
            verify_amendment()
        result = original_prepare(*args, **kwargs)
        if include_test:
            bind_materialization(amendment)
            rt.write(REPAIR / 'MATERIALIZATION_VERIFIED.json', dict(
                passed=True, compatibility_manifest_sha256=rt.sha(MANIFEST),
                test_binding_sha256=rt.sha(rt.DATA / 'TEST_BINDING.json'),
                dataset_test_counts={d: m['n_test'] for d, m in result['datasets'].items()},
                utc=rt.now(), test_scores_computed=False))
        return result

    def evaluate(*args, **kwargs):
        split = kwargs.get('split', args[2] if len(args) > 2 else None)
        if split == 'test':
            link = rt.read(REPAIR / 'TEST_COMPATIBILITY_BINDING.json')
            if link['test_binding_sha256'] != rt.sha(rt.DATA / 'TEST_BINDING.json') or link['compatibility_manifest_sha256'] != rt.sha(MANIFEST):
                raise RuntimeError('TEST input compatibility binding changed before scoring')
        return original_evaluate(*args, **kwargs)  # Frozen scoring gate still required.

    dc.prepare = prepare
    dc.evaluate = evaluate
    protocol.verify()  # Original numerical environment and frozen source identity still match.


def main():
    from .. import pipeline
    rt.setup()
    amendment = verify_amendment()
    install_adapter(amendment)
    if sys.argv[1:] == ['--verify-only']:
        print('COMPATIBILITY_V2 verified; original protocol and VAL decisions unchanged', flush=True)
        return
    launch = rt.read(rt.RUN / 'runtime/ACTIVE_LAUNCH.json')
    attempt = os.environ.get('JOINTZIP_COMPAT_ATTEMPT')
    if not attempt or launch['attempt'] != attempt or launch.get('python_module') != __spec__.name:
        raise RuntimeError('Compatibility resume must use its registered hidden launcher')
    recovery = dict(schema='jointzip.compatibility-recovery.v1', attempt=attempt,
                    prior_failure_sha256=amendment['prior_failure_sha256'],
                    compatibility_manifest_sha256=rt.sha(MANIFEST), pid=os.getpid(),
                    state='running', started_utc=rt.now())
    rt.write(REPAIR / 'RECOVERY.json', recovery)
    print('Explicit CapnoBase MAT-v7.3 compatibility amendment: ' + rt.sha(MANIFEST), flush=True)
    try:
        pipeline.main()  # Original lock, checkpoint reuse, selection, gates and completion checks.
        verify_amendment()
        link = rt.read(REPAIR / 'TEST_COMPATIBILITY_BINDING.json')
        if link['test_binding_sha256'] != rt.sha(rt.DATA / 'TEST_BINDING.json'):
            raise RuntimeError('Final TEST compatibility input binding mismatch')
        rt.write(REPAIR / 'COMPATIBILITY_CLOSEOUT.json', dict(
            passed=True, errors=[], compatibility_manifest_sha256=rt.sha(MANIFEST),
            test_compatibility_binding_sha256=rt.sha(REPAIR / 'TEST_COMPATIBILITY_BINDING.json'),
            original_complete_sha256=rt.sha(rt.RUN / 'COMPLETE.json'), utc=rt.now()))
        recovery.update(state='complete', finished_utc=rt.now())
    except BaseException:
        recovery.update(state='failed', finished_utc=rt.now(), traceback=traceback.format_exc())
        raise
    finally:
        rt.write(REPAIR / 'RECOVERY.json', recovery)


if __name__ == '__main__':
    main()
