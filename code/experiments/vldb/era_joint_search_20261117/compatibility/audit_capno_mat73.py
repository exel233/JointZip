"""Read-only comparison of adapter fields against all frozen CapnoBase sources.

Produces schema/hash evidence only.  Never computes a downstream score or
materializes/resamples scientific TEST arrays.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from .capno_mat73 import FIELDS, loadmat


def file_hash(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def audit(data_root):
    data_root = Path(data_root)
    policy_path = data_root / "preparation/CAPNOBASE_EXTERNAL_TEST_POLICY.json"
    policy_hash = file_hash(policy_path)
    policy = json.loads(policy_path.read_text())
    records = []
    assert len(policy["case_files"]) == 42, "Frozen CapnoBase case count differs"
    for source in policy["case_files"]:
        path = data_root / "raw/CapnoBase" / source["name"]
        before = file_hash(path)
        checksum = source["checksum"]
        assert file_hash(path, checksum["type"].lower()) == checksum["value"].lower(), path.name
        actual = loadmat(path, simplify_cells=True)
        fields = {}
        with h5py.File(path, "r") as handle:
            for dotted in FIELDS:
                # Independent direct path read of the actual dataset, with no
                # adapter traversal or transpose.  The frozen fields are vectors
                # or scalars, so original flat byte order is unambiguous.
                source_array = handle[dotted.replace(".", "/")]
                assert isinstance(source_array, h5py.Dataset), dotted
                expected = np.asarray(source_array[()])
                assert sum(int(n > 1) for n in expected.shape) <= 1, dotted
                result = actual
                for key in dotted.split("."):
                    result = result[key]
                result = np.asarray(result)
                assert expected.dtype == result.dtype, dotted
                assert expected.size == result.size, dotted
                assert expected.reshape(-1).tobytes() == result.reshape(-1).tobytes(), dotted
                fields[dotted] = {
                    "hdf5_shape": list(expected.shape), "adapter_shape": list(result.shape),
                    "dtype": str(expected.dtype), "elements": int(expected.size),
                    "flat_bytes_sha256": hashlib.sha256(expected.reshape(-1).tobytes()).hexdigest(),
                    "bitwise_equal": True,
                }
        after = file_hash(path)
        assert before == after, "Source changed during read-only audit: " + path.name
        records.append({"name": path.name, "bytes": path.stat().st_size,
                        "source_sha256": before, "source_unchanged": True,
                        "download_checksum_verified": True, "fields": fields})
    assert file_hash(policy_path) == policy_hash
    return {
        "schema": "jointzip.capno-mat73-format-audit.v1", "passed": True, "errors": [],
        "checked_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Only three frozen raw fields; no preprocessing, selection, or downstream scoring",
        "reader_path": str(Path(__file__).with_name("capno_mat73.py")),
        "reader_sha256": file_hash(Path(__file__).with_name("capno_mat73.py")),
        "h5py_version": h5py.__version__, "hdf5_version": h5py.version.hdf5_version,
        "h5py_file": h5py.__file__, "numpy_version": np.__version__,
        "policy_path": str(policy_path), "policy_sha256": policy_hash,
        "files_checked": len(records), "fields_checked": len(records) * len(FIELDS),
        "all_source_hashes_unchanged": True, "all_fields_bitwise_equal": True,
        "records": records,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    # Keep this repair evidence on D and never overwrite existing evidence.
    output = args.output.resolve()
    run = Path(__file__).resolve().parents[3] / "results/vldb_era_joint_search_20261117_v1/runtime/compatibility"
    if output.parent != run.resolve():
        raise ValueError("Audit output must be in this run's D runtime/compatibility directory")
    result = audit(args.data_root)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps({k: result[k] for k in ("passed", "files_checked", "fields_checked",
                     "all_source_hashes_unchanged", "all_fields_bitwise_equal")}))


if __name__ == "__main__":
    main()
