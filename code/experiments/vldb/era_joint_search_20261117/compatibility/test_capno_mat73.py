"""Format-only regression tests; never invoke scientific consumers or scores."""
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np
from scipy.io import savemat

from . import capno_mat73 as reader


def fixture(path, values, references=False):
    with h5py.File(path, "w", userblock_size=512) as handle:
        refs = handle.create_group("#refs#")
        for dotted, value in values.items():
            parts = dotted.split(".")
            parent = handle
            for key in parts[:-1]:
                if key in parent:
                    child = parent[key]
                    if isinstance(child, h5py.Dataset):
                        child = handle[child[0, 0]]
                elif references:
                    child = refs.create_group("struct_" + str(len(refs)))
                    ref = parent.create_dataset(key, (1, 1), dtype=h5py.ref_dtype)
                    ref[0, 0] = child.ref
                else:
                    child = parent.create_group(key)
                parent = child
            stored = np.atleast_2d(value).T
            if references:
                target = refs.create_dataset("array_" + str(len(refs)), data=stored)
                ref = parent.create_dataset(parts[-1], (1, 1), dtype=h5py.ref_dtype)
                ref[0, 0] = target.ref
            else:
                target = parent.create_dataset(parts[-1], data=stored)
            target.attrs["MATLAB_class"] = np.bytes_("double")
    with path.open("r+b") as stream:
        stream.write(b"MATLAB 7.3 MAT-file, fixture only".ljust(116, b" "))
        stream.write(b"\x00" * 8 + b"\x00\x02IM")


def get(result, dotted):
    for key in dotted.split("."):
        result = result[key]
    return result


class CapnoMat73Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="capno_mat73_fixture_", dir="/dev/shm")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.values = {
            "signal.co2.y": np.asarray([1., -0., .1, -3., 9.], dtype=np.float64),
            "param.samplingrate.co2": np.asarray([[300.]], dtype=np.float64),
            # Deliberately non-sorted and duplicate indices: adapter must retain them.
            "labels.co2.startinsp.x": np.asarray([[5.], [1.], [5.], [3.]], dtype=np.float64),
        }

    def assert_values(self, actual):
        for dotted, expected in self.values.items():
            value = np.asarray(get(actual, dotted))
            self.assertEqual(value.dtype, expected.dtype)
            self.assertEqual(value.reshape(-1).tobytes(), expected.reshape(-1).tobytes())

    def test_direct_groups_bitwise_equal_legacy_mat(self):
        mat73, legacy = self.root / "v73.mat", self.root / "v5.mat"
        fixture(mat73, self.values)
        nested = {}
        for dotted, value in self.values.items():
            parent = nested
            keys = dotted.split(".")
            for key in keys[:-1]:
                parent = parent.setdefault(key, {})
            parent[keys[-1]] = value
        savemat(legacy, nested)
        old = reader.loadmat(legacy, simplify_cells=True)
        new = reader.loadmat(mat73, simplify_cells=True)
        self.assert_values(old)
        self.assert_values(new)
        for dotted in self.values:
            self.assertEqual(np.asarray(get(old, dotted)).shape,
                             np.asarray(get(new, dotted)).shape)

    def test_scalar_struct_and_array_references(self):
        path = self.root / "refs.mat"
        fixture(path, self.values, references=True)
        self.assert_values(reader.loadmat(path, simplify_cells=True))

    def test_v73_options_fail_explicitly(self):
        path = self.root / "opts.mat"
        fixture(path, self.values)
        with self.assertRaises(TypeError):
            reader.loadmat(path)
        with self.assertRaises(TypeError):
            reader.loadmat(path, simplify_cells=True, squeeze_me=True)

    def test_missing_field_fails(self):
        path = self.root / "missing.mat"
        fixture(path, {k: v for k, v in self.values.items() if k != reader.FIELDS[2]})
        with self.assertRaises(KeyError):
            reader.loadmat(path, simplify_cells=True)

    def test_matrix_signal_is_rejected(self):
        path = self.root / "matrix.mat"
        fixture(path, {**self.values, "signal.co2.y": np.ones((2, 3))})
        with self.assertRaises(ValueError):
            reader.loadmat(path, simplify_cells=True)

    def test_nonscalar_sampling_rate_is_rejected(self):
        path = self.root / "sampling.mat"
        fixture(path, {**self.values, "param.samplingrate.co2": np.asarray([100., 300.])})
        with self.assertRaises(ValueError):
            reader.loadmat(path, simplify_cells=True)

    def test_null_reference_is_rejected(self):
        path = self.root / "null.mat"
        fixture(path, self.values, references=True)
        with h5py.File(path, "r+") as handle:
            handle["signal"][0, 0] = h5py.Reference()
        with self.assertRaises(ValueError):
            reader.loadmat(path, simplify_cells=True)

    def test_unrelated_fields_are_not_read(self):
        path = self.root / "unrelated.mat"
        fixture(path, self.values)
        with h5py.File(path, "r+") as handle:
            handle["unrelated"] = h5py.ExternalLink("missing.mat", "/data")
        self.assert_values(reader.loadmat(path, simplify_cells=True))


if __name__ == "__main__":
    unittest.main()
