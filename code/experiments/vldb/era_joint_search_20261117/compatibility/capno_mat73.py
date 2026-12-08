"""Read only the three CapnoBase fields used by the frozen consumer.

This module performs no resampling, normalization, label conversion, selection,
or scoring.  Legacy MAT files retain scipy.io.loadmat's original behavior.
MATLAB v7.3 files are HDF5; nested scalar structs may use groups or scalar object
references.  Returned numeric values retain their stored dtype and order.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.io import loadmat as _scipy_loadmat


FIELDS = (
    "signal.co2.y",
    "param.samplingrate.co2",
    "labels.co2.startinsp.x",
)


def _is_mat73(file_name):
    # Restrict the adapter to an explicit MATLAB v7.3 signature.  Other formats
    # (including malformed or arbitrary HDF5 files) stay on SciPy's path.
    if not isinstance(file_name, (str, bytes, Path)):
        return False
    with open(file_name, "rb") as stream:
        return stream.read(32).startswith(b"MATLAB 7.3 MAT-file")


def _dereference(handle, obj, h5py):
    seen = set()
    while isinstance(obj, h5py.Dataset) and h5py.check_dtype(ref=obj.dtype) is not None:
        if obj.name in seen or len(seen) >= 32:
            raise ValueError("Cyclic or excessive MATLAB object references")
        seen.add(obj.name)
        if obj.size != 1:
            raise ValueError("Expected a scalar MATLAB struct reference: " + obj.name)
        ref = np.asarray(obj[()]).reshape(-1)[0]
        if not ref or isinstance(ref, h5py.RegionReference):
            raise ValueError("Expected a non-null MATLAB object reference: " + obj.name)
        obj = handle[ref]
    return obj


def _read_field(handle, dotted_path, h5py):
    obj = handle
    for key in dotted_path.split("."):
        obj = _dereference(handle, obj, h5py)
        if not isinstance(obj, h5py.Group):
            raise ValueError("Expected a scalar MATLAB struct at " + dotted_path)
        link = obj.get(key, getlink=True)
        if link is None:
            raise KeyError("Missing CapnoBase field: " + dotted_path)
        if not isinstance(link, h5py.HardLink):
            raise ValueError("External/soft HDF5 links are unsupported: " + dotted_path)
        obj = obj[key]
    obj = _dereference(handle, obj, h5py)
    if not isinstance(obj, h5py.Dataset) or obj.dtype.kind not in "biuf":
        raise ValueError("Expected a real numeric CapnoBase field: " + dotted_path)
    if obj.attrs.get("MATLAB_empty", 0):
        raise ValueError("Empty MATLAB numeric fields are unsupported: " + dotted_path)
    # MATLAB stores dimensions in reverse HDF5 order.  All consumed fields are
    # scalar/vector; squeeze matches the existing simplify_cells=True call.
    value = np.asarray(obj[()]).T.squeeze()
    if value.ndim > 1 or value.size == 0:
        raise ValueError("Expected a nonempty scalar/vector: " + dotted_path)
    if dotted_path == "param.samplingrate.co2" and value.size != 1:
        raise ValueError("Expected scalar CO2 sampling rate")
    return value


def loadmat(file_name, *args, **kwargs):
    """Narrow drop-in for data_consumers.loadmat(path, simplify_cells=True).

    For legacy formats all arguments are forwarded unchanged to SciPy.  The
    v7.3 branch intentionally rejects unused API options rather than silently
    claiming general scipy.io.loadmat compatibility.
    """
    if not _is_mat73(file_name):
        return _scipy_loadmat(file_name, *args, **kwargs)
    if args or kwargs != {"simplify_cells": True}:
        raise TypeError("CapnoBase v7.3 adapter requires only simplify_cells=True")
    import h5py

    result = {}
    with h5py.File(file_name, "r") as handle:
        for field in FIELDS:
            value = _read_field(handle, field, h5py)
            out = result
            keys = field.split(".")
            for key in keys[:-1]:
                out = out.setdefault(key, {})
            out[keys[-1]] = value
    return result
