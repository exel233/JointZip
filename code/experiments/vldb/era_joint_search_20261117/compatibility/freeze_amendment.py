"""Bind this user-authorized format repair without rewriting the original freeze."""
from pathlib import Path
import json
from .. import protocol, runtime as rt


def main():
    rt.setup()
    p = protocol.verify()
    repair = rt.RUN / 'runtime/compatibility'
    path = repair / 'COMPATIBILITY_V2.json'
    if path.exists():
        raise RuntimeError('An amendment already exists; never overwrite it')
    if (rt.RUN / 'TEST_SCORING_GATE.json').exists() or (rt.DATA / 'TEST_BINDING.json').exists():
        raise RuntimeError('This pre-TEST format amendment must precede TEST binding/scoring')
    reviews = [repair / name for name in (
        'CAPNO_MAT73_FIELD_AUDIT_20261118.json',
        'CAPNO_MAT73_FIXTURE_TESTS_20261118.json',
        'RESUME_IMPLEMENTATION_REVIEW_V2.json')]
    if not all(rt.read(f).get('passed') for f in reviews):
        raise RuntimeError('All format and independent implementation reviews must pass')
    field_review = rt.read(reviews[0])
    assert field_review['files_checked'] == 42 and field_review['fields_checked'] == 126
    assert field_review['all_source_hashes_unchanged'] and field_review['all_fields_bitwise_equal']
    source_root = Path(__file__).resolve().parent
    assert rt.sha(source_root / 'capno_mat73.py') == field_review['reader_sha256']
    dependencies = rt.ROOT / 'experiments/storage/era_joint_search_20261117/compat_python_deps'
    preserved = [rt.RESULTS / name for name in ('VAL_COSTS.json', 'VAL_EVALUATIONS.json', 'PREPROCESSING_VAL.json')]
    preserved += [rt.RUN / 'VAL_SELECTION_PLAN.json', rt.DATA / 'PREPARATION.json']
    preserved += sorted((rt.DATA / 'prepared').glob('*_test_*'))
    preserved += [repair / 'BEFORE_FAILED.json', repair / 'BEFORE_ACTIVE_LAUNCH.json']
    value = dict(
        schema='jointzip.explicit-compatibility-amendment.v1', created_utc=rt.now(),
        amendment_version=2, supersedes_prelaunch_amendment_sha256=rt.sha(repair / 'COMPATIBILITY_V1.json'),
        prelaunch_revision='V1 hidden launcher exited before starting science because Get-FileHash was unavailable; V2 uses built-in .NET SHA256. V1 code and failed boot log are preserved.',
        authorization='2026-11-18 user explicitly requested fixing the failure and continuing the same experiment',
        scope='Read the three predeclared CapnoBase fields from their original MATLAB v7.3 HDF5 representation; legacy MAT still uses SciPy',
        protocol_sha256=rt.sha(rt.RUN / 'PROTOCOL.json'),
        prior_failure_sha256=rt.sha(rt.RUN / 'FAILED.json'),
        scientific_policy_unchanged=True, original_producer_sources_unchanged=True,
        selection_unchanged=True, repair_used_test_quality=False,
        original_conditions=len(p['base_conditions']),
        implementation_sha256={str(f): rt.sha(f) for f in sorted(source_root.iterdir()) if f.is_file() and f.suffix in ('.py', '.ps1')},
        dependency_sha256={str(f): rt.sha(f) for f in sorted(dependencies.rglob('*')) if f.is_file() and f.suffix != '.pyc'},
        dependency_install='h5py==3.11.0 binary wheel, --no-deps --no-cache-dir; isolated on D; original NumPy/SciPy unchanged',
        preserved_science_sha256={str(f): rt.sha(f) for f in preserved if f.is_file()},
        capno_source_sha256={str(rt.DATA / 'raw/CapnoBase' / rec['name']): rec['source_sha256'] for rec in field_review['records']},
        review_sha256={str(f): rt.sha(f) for f in reviews},
        resume_behavior='Original driver verifies/reuses completed chunks, complete files and VAL consumers; deterministic Raw VAL/preprocessing checks may be repeated; committed VAL plan must match exactly',
        disclosure_required='Report must disclose this compatibility amendment. Original protocol alone is not the full execution provenance. Require COMPATIBILITY_CLOSEOUT.passed and bind amendment plus TEST compatibility link in final delivery manifest.',
        failure_policy='Keep original FAILED.json and failures; distinguish resolved history only with exact prior-failure SHA and current recovery attempt/PID')
    rt.write(path, value)
    rt.write(repair / 'COMPATIBILITY_V2.sha256.json', dict(sha256=rt.sha(path), created_utc=value['created_utc']))
    print(json.dumps(dict(passed=True, amendment_sha256=rt.sha(path),
                         original_protocol_sha256=value['protocol_sha256'],
                         implementation_files=len(value['implementation_sha256']),
                         dependency_files=len(value['dependency_sha256']),
                         preserved_files=len(value['preserved_science_sha256']))))


if __name__ == '__main__':
    main()
