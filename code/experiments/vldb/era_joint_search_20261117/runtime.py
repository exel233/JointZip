"""Independent paths, durable receipts, runtime identities and bounded cache."""
from __future__ import annotations
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / 'experiments/results/vldb_era_joint_search_20261117_v1'
EXTERNAL = Path(os.environ.get('JOINTZIP_ARCHIVE_DIR', ROOT / 'local-data' / 'joint-search')).expanduser().resolve()
DATA = EXTERNAL / 'data'
RESULTS = EXTERNAL / 'results'
WORK = EXTERNAL / 'work'
PYTHON_DEPS = EXTERNAL / 'python_deps'
CHUNK = 16
SCRATCH = Path('/dev/shm/jointzip_era_joint_20261117')
MIN_WORK_FREE_BYTES = 8 * 1024**3
MIN_PROJECT_FREE_BYTES = 2 * 1024**3

# Set these before any caller imports numerical libraries or forks workers.
os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                  MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')

def now():
    return datetime.now(timezone.utc).isoformat()

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()

def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temp.open('w', encoding='utf-8') as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def write_bytes(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temp.open('wb') as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)

def save_npy(path, array):
    import numpy as np
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temp.open('wb') as f:
        np.save(f, array, allow_pickle=False)
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)

def setup():
    # Read only the old frozen environment; never invoke its driver or cache.
    if os.name == 'nt':
        raise RuntimeError('Scientific encoding runs inside Ubuntu WSL, not Windows Python.')
    from experiments.vldb.rate_quality_structured_20261104 import scan
    scan.setup_runtime()
    # Only wfdb is installed here (--no-deps); NumPy/SciPy stay those already
    # imported by the frozen historical numerical environment above.
    if str(PYTHON_DEPS) not in sys.path:
        sys.path.insert(0,str(PYTHON_DEPS))
    os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
    return scan.codec, scan.container

def space_check():
    # All large artifacts and independent snapshots live on C. Permit this
    # read-only check before the new run directory itself has been created.
    working_volume = EXTERNAL
    while not working_volume.exists():
        if working_volume == working_volume.parent:
            raise RuntimeError('Cannot locate the independent working volume.')
        working_volume = working_volume.parent
    if shutil.disk_usage(working_volume).free < MIN_WORK_FREE_BYTES:
        raise RuntimeError('C working volume below 8GiB; retain all checkpoints and stop.')
    if shutil.disk_usage(ROOT).free < MIN_PROJECT_FREE_BYTES:
        raise RuntimeError('Project volume below 2GiB metadata reserve; retain checkpoints and stop.')

@contextmanager
def temporary_codec_folder():
    # /dev/shm prevents expansion of the old D-hosted WSL VHD. All content is
    # disposable files of this exact codec call, never results or old caches.
    parent = SCRATCH
    parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(parent).free < 256 * 1024**2:
        raise RuntimeError('Insufficient temporary RAM filesystem space.')
    with tempfile.TemporaryDirectory(prefix='codec_', dir=parent) as name:
        yield Path(name)

def native_cache(snapshot):
    """Same native binding and bytes, with one owner and durable chunk backup.

    A memory SQLite database amortizes drvfs syncs; backing up in finally saves
    partial native probes. Scientific chunk receipts remain independently atomic.
    """
    import fcntl
    from experiments.vldb.framework_ablation_20261017.native_cache import NativeCandidateCache

    class ChunkCache(NativeCandidateCache):
        def __init__(self, path):
            self.snapshot = Path(path)
            self.snapshot.parent.mkdir(parents=True, exist_ok=True)
            self.guard = self.snapshot.with_suffix('.lock').open('a+b')
            self._db = None
            self._pid = os.getpid()
            try:
                fcntl.flock(self.guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self._db = sqlite3.connect(':memory:')
                if self.snapshot.exists():
                    saved = sqlite3.connect(f'file:{self.snapshot}?mode=ro', uri=True)
                    try:
                        if saved.execute('PRAGMA quick_check').fetchone()[0] != 'ok':
                            raise RuntimeError('Native snapshot quick_check failed: ' + str(self.snapshot))
                        saved.backup(self._db)
                    finally:
                        saved.close()
                self._db.execute('CREATE TABLE IF NOT EXISTS candidates '
                                 '(key TEXT PRIMARY KEY,binding TEXT NOT NULL,payload BLOB NOT NULL,'
                                 'rebuilt BLOB NOT NULL,provenance TEXT NOT NULL)')
                if [r[1] for r in self._db.execute('PRAGMA table_info(candidates)')] != ['key','binding','payload','rebuilt','provenance']:
                    raise RuntimeError('Native snapshot schema mismatch')
                self._db.commit()
            except BaseException:
                if self._db is not None:
                    self._db.close()
                    self._db = None
                self.guard.close()  # Also releases any acquired flock.
                raise

        def _connection(self):
            if self._pid != os.getpid() or self._db is None:
                raise RuntimeError('Native cache used after fork/close')
            return self._db

        @contextmanager
        def _lock(self, key):
            # Whole snapshot guard already covers all keys in this input chunk.
            yield

        def close(self):
            if self._db is None:
                return
            partial = self.snapshot.with_name(self.snapshot.name + f'.{os.getpid()}.partial')
            try:
                dest = sqlite3.connect(partial)
                try:
                    self._db.backup(dest)
                    if dest.execute('PRAGMA quick_check').fetchone()[0] != 'ok':
                        raise RuntimeError('Native backup quick_check failed')
                finally:
                    dest.close()
                with partial.open('rb') as f:
                    os.fsync(f.fileno())
                partial.replace(self.snapshot)
            finally:
                self._db.close()
                self._db = None
                fcntl.flock(self.guard, fcntl.LOCK_UN)
                self.guard.close()

    return ChunkCache(snapshot)

def producer_files():
    files = list(Path(__file__).parent.glob('*.py'))
    files += list(Path(__file__).parent.glob('*.ps1'))
    files += [ROOT / p for p in (
        
        'experiments/vldb/rate_quality_structured_20261104/scan.py',
        'experiments/vldb/framework_ablation_20261017/codec.py',
        'experiments/vldb/framework_ablation_20261017/container.py',
        'experiments/vldb/framework_ablation_20261017/native_cache.py',
        'experiments/vldb/main_benchmark/modern_codecs.py')]
    digests = {str(p.relative_to(ROOT)).replace('\\','/'): sha(p) for p in sorted(files)}
    key = 'experiments/results/vldb_acf_forda_fordb_20261028_v1/PROTOCOL.json'
    digests[key] = sha(Path(os.environ.get('JOINTZIP_RUNTIME_CONFIG', ROOT / key)))
    return digests

def environment():
    codec, _ = setup()
    import numpy, scipy, pandas, zstandard, wfdb
    from experiments.vldb.framework_ablation_20261017.native_cache import backend_fingerprint
    binaries = {str(p): sha(p) for p in (codec.REPAIR, codec.ANCHORS)}
    lib_root = Path(os.environ['JOINTZIP_PILOT_NATIVE_LIBS'])
    libraries = {str(p): sha(p) for p in sorted(lib_root.iterdir()) if p.is_file()}
    manifests = {str(p): sha(p) for p in (codec.BRIDGE_MANIFEST,
                 Path(os.environ['MODERN_CODECS_PREFIX'])/'manifest.json') if p.exists()}
    identity = {name: backend_fingerprint(codec.identity(name)) for name in ('sz3','zfp')}
    for value in identity.values():
        # ASLR addresses in ldd are not scientific identity. Linked binary
        # digests and dependency versions remain included.
        value.pop('ldd', None)
    wfdb_sources={str(p):sha(p) for p in sorted((PYTHON_DEPS/'wfdb').rglob('*.py'))}
    if not wfdb_sources or not Path(wfdb.__file__).resolve().is_relative_to(PYTHON_DEPS.resolve()):
        raise RuntimeError('WFDB must come from the isolated C-volume dependency directory')
    return dict(python=sys.version, numpy=numpy.__version__, scipy=scipy.__version__,
                pandas=pandas.__version__, zstandard=zstandard.__version__,
                wfdb=wfdb.__version__,wfdb_source_sha256=wfdb_sources,
                binaries=binaries, libraries=libraries, manifests=manifests, backends=identity, threads=1)
