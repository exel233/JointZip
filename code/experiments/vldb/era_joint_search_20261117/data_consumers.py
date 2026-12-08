"""Pre-registered inputs/consumers for the 2026-11-17 joint E/R/A search.

TRAIN/VAL preparation never reads new TEST waveforms or labels.  The returned
manifest is portable between Windows and WSL.  All large files are under the
caller-supplied data_root.  Historical inputs are read-only provenance sources.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import urllib.request

import numpy as np
from scipy.io import loadmat
from scipy.signal import find_peaks, periodogram, resample_poly, savgol_filter

SEED = 20261117
SYNTHETICS = ("WeakShape", "WeakPeriod", "IIDNegative")
SYNTH_COUNTS = {"train": 256, "val": 128, "test": 512}
MIT_URL = "https://physionet.org/files/mitdb/1.0.0/"
CAPNO_META_URL = "https://borealisdata.ca/api/datasets/:persistentId/?persistentId=doi:10.5683/SP2/NLB8IT"
CAPNO_FILE_URL = "https://borealisdata.ca/api/access/datafile/"
PACED_EXCLUDED = ["102", "104", "107", "217"]
AAMI_MAP = {**{x: 0 for x in "NLR ej".replace(" ", "")},
            **{x: 1 for x in ("A", "a", "J", "S")},
            **{x: 2 for x in ("V", "E")}, "F": 3}
MIT_CAPS = {"train": 64, "val": 16, "test": 64}
SYNTH_POLICY = {
    "seed": SEED, "rng": "PCG64 SeedSequence([20261117, family_id, split_id])",
    "counts": SYNTH_COUNTS,
    "WeakShape": {"length": 256, "L": 16, "classes": 2,
                  "wave": "sign*(sin(2*pi*3*t)+0.35*sin(2*pi*7*t+0.3))",
                  "gain_log_uniform": [0.01, 0.30], "offset_uniform": [-1., 1.],
                  "noise_sd_relative_gain": .02, "phase_jitter_sd_radians": .03,
                  "storage_normalization": "none; heterogeneous amplitudes retained"},
    "WeakPeriod": {"length": 128, "L": 16, "fs": 2.5, "periods_samples": [4, 8],
                   "gain_log_uniform": [.005, .020], "transient_index": 0,
                   "transient_value": 1., "noise_sd_relative_gain": .05,
                   "phase_uniform": [0., 2*math.pi],
                   "consumer_mask": "primary omits only known startup sample0; auxiliary uses entire window"},
    "IIDNegative": {"length": 256, "L": 16, "classes": 2,
                    "class_means": [-.2, .2], "noise_sd": 1.},
}


def sha(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value, immutable=True):
    path = Path(path)
    payload = (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+"\n").encode("utf-8")
    if path.exists() and immutable:
        if path.read_bytes() != payload:
            raise RuntimeError(f"Immutable artifact differs: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+".tmp")
    temp.write_bytes(payload)
    temp.replace(path)


def artifact(path, root):
    path, root = Path(path), Path(root)
    return {"path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size,
            "sha256": sha(path)}


def download(url, path, expected=None, algorithm="sha256"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        for attempt in range(4):
            try:
                request = urllib.request.Request(url, headers={"User-Agent": "JointZip reproducible research"})
                with urllib.request.urlopen(request, timeout=90) as response:
                    content = response.read()
                if not content or b"<html" in content[:100].lower():
                    raise RuntimeError(f"Non-data response for {url}")
                temp = path.with_suffix(path.suffix+".download")
                temp.write_bytes(content)
                if expected and sha(temp, algorithm) != expected:
                    raise RuntimeError(f"Official {algorithm} mismatch for {url}")
                temp.replace(path)
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(attempt+1)
    if expected and sha(path, algorithm) != expected:
        raise RuntimeError(f"Existing download checksum mismatch: {path}")
    return path


def _save_npy(path, array):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        existing = np.load(path, allow_pickle=False)
        if not np.array_equal(existing, array, equal_nan=True):
            raise RuntimeError(f"Immutable array differs: {path}")
        return
    temp = path.with_suffix(path.suffix+".tmp")
    with temp.open("wb") as stream:
        np.save(stream, array, allow_pickle=False)
    temp.replace(path)


def _save_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with np.load(path, allow_pickle=False) as existing:
            if set(existing.files) != set(arrays):
                raise RuntimeError(f"Immutable archive keys differ: {path}")
            for key, value in arrays.items():
                a = existing[key]
                same = np.array_equal(a, value, equal_nan=True) if a.dtype.kind in "fc" else np.array_equal(a, value)
                if not same:
                    raise RuntimeError(f"Immutable archive differs: {path}/{key}")
        return
    temp = path.with_suffix(path.suffix+".tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temp.replace(path)


def _persist(root, dataset, split, values, ids, groups, normalization_context=None,
             raw_original=None, raw_fs=None, **targets):
    root = Path(root)
    values = np.asarray(values, np.float32)
    ids, groups = np.asarray(ids, dtype="U80"), np.asarray(groups, dtype="U80")
    if values.ndim != 2 or not np.isfinite(values).all() or len(ids) != len(values) or len(groups) != len(values):
        raise RuntimeError(f"Invalid prepared values for {dataset}/{split}")
    vp = root/f"prepared/{dataset}_{split}_values.npy"
    tp = root/f"prepared/{dataset}_{split}_targets.npz"
    _save_npy(vp, values)
    _save_npz(tp, record_ids=ids, group_ids=groups, **targets)
    result = {"values_path": vp.relative_to(root).as_posix(),
              "targets_path": tp.relative_to(root).as_posix(), "n": len(values),
              "n_groups": len(np.unique(groups)), "length": values.shape[1],
              "artifacts": [artifact(vp, root), artifact(tp, root)]}
    if normalization_context is not None:
        result["normalization_context"] = normalization_context
    if raw_original is not None:
        rp = root/f"prepared/{dataset}_{split}_raw_original.npy"
        _save_npy(rp, np.asarray(raw_original, np.float32))
        result.update(raw_original_path=rp.relative_to(root).as_posix(), raw_fs=float(raw_fs))
        result["artifacts"].append(artifact(rp, root))
    return result


def _placeholder(dataset, n, length):
    return {"values_path": f"prepared/{dataset}_test_values.npy",
            "targets_path": f"prepared/{dataset}_test_targets.npz", "n": int(n),
            "length": length, "materialized": False}


def synthetic(dataset, split):
    family_id = SYNTHETICS.index(dataset)+1
    split_id = {"train": 1, "val": 2, "test": 3}[split]
    rng = np.random.default_rng(np.random.SeedSequence([SEED, family_id, split_id]))
    n = SYNTH_COUNTS[split]
    p = SYNTH_POLICY[dataset]
    length = p["length"]
    labels = np.tile(np.arange(2, dtype=np.int64), n//2)
    rng.shuffle(labels)
    if dataset == "WeakShape":
        t = np.arange(length)/length
        phase = rng.normal(0, p["phase_jitter_sd_radians"], (n, 1))
        signal = np.sin(2*np.pi*3*t+phase)+.35*np.sin(2*np.pi*7*t+.3+phase)
        signal *= (2*labels-1)[:, None]
        lo, hi = p["gain_log_uniform"]
        gain = np.exp(rng.uniform(np.log(lo), np.log(hi), (n, 1)))
        x = rng.uniform(-1., 1., (n, 1))+gain*(signal+.02*rng.normal(size=(n, length)))
        extra = {"labels": labels}
    elif dataset == "WeakPeriod":
        periods = np.asarray(p["periods_samples"])[labels]
        phase = rng.uniform(0., 2*np.pi, (n, 1))
        lo, hi = p["gain_log_uniform"]
        gain = np.exp(rng.uniform(np.log(lo), np.log(hi), (n, 1)))
        x = gain*(np.sin(2*np.pi*np.arange(length)/periods[:, None]+phase)+.05*rng.normal(size=(n, length)))
        x[:, 0] = p["transient_value"]
        extra = {"targets": p["fs"]*60/periods, "labels": labels,
                 "target_valid": np.ones(n, dtype=bool)}
    else:
        x = (2*labels-1)[:, None]*.2+rng.normal(size=(n, length))
        extra = {"labels": labels}
    ids = np.asarray([f"{dataset}_{split}_{i:05d}" for i in range(n)])
    return np.asarray(x, np.float32), ids, ids.copy(), extra


def _wfdb(root):
    dependency = Path(root).parent/"python_deps"
    if dependency.is_dir() and str(dependency) not in sys.path:
        sys.path.insert(0, str(dependency))
    import wfdb
    return wfdb


def _mit_checksums(root):
    p = download(MIT_URL+"SHA256SUMS.txt", Path(root)/"raw/MITBIH/SHA256SUMS.txt")
    return {line.split(maxsplit=1)[1].lstrip(" *"): line.split()[0]
            for line in p.read_text().splitlines() if line.strip()}


def _mit_download(root, record, suffix, checksums):
    name = f"{record}.{suffix}"
    if name not in checksums:
        raise RuntimeError(f"Official MIT-BIH roster omits {name}")
    return download(MIT_URL+name, Path(root)/"raw/MITBIH"/name, checksums[name])


def _mit_split(root):
    root = Path(root)
    checksums = _mit_checksums(root)
    roster = download(MIT_URL+"RECORDS", root/"raw/MITBIH/RECORDS", checksums.get("RECORDS"))
    records = roster.read_text().split()
    if len(records) != 48:
        raise RuntimeError(f"Unexpected MIT-BIH recording count: {len(records)}")
    included = sorted(set(records)-set(PACED_EXCLUDED))
    with ThreadPoolExecutor(max_workers=4) as pool:
        headers = list(pool.map(lambda r: _mit_download(root, r, "hea", checksums), included))
    wfdb = _wfdb(root)
    leads = {}
    for record in included:
        hdr = wfdb.rdheader(str(root/"raw/MITBIH"/record))
        if hdr.fs != 360 or "MLII" not in hdr.sig_name:
            raise RuntimeError(f"Unregistered missing MLII/sampling rate: {record}/{hdr.sig_name}/{hdr.fs}")
        leads[record] = hdr.sig_name.index("MLII")
    groups = [[record] for record in included if record not in ("201", "202")]+[["201", "202"]]
    groups = sorted(groups, key=lambda v: v[0])
    order = np.random.default_rng(SEED).permutation(len(groups))
    groups = [groups[i] for i in order]
    split = {"train": groups[:24], "val": groups[24:32], "test": groups[32:]}
    result = {"seed": SEED, "all_records": records, "excluded_paced": PACED_EXCLUDED,
              "record_groups": split, "lead_indices": leads, "beat_caps": MIT_CAPS,
              "annotation_map": AAMI_MAP, "crop_samples": [-96, 160],
              "sampling": "uniform linspace of time-ordered eligible beat indices within each patient; no label stratification or task-score selection",
              "train_val_test_groups": {k: len(v) for k, v in split.items()},
              "patient_201_202_grouped": True, "headers_only_before_split": True,
              "header_artifacts": [artifact(p, root) for p in headers]}
    write_json(root/"preparation/MITBIH_PATIENT_SPLIT.json", result)
    return result, checksums


def _mit_arrays(root, split, policy, checksums):
    root = Path(root)
    wfdb = _wfdb(root)
    records = [r for g in policy["record_groups"][split] for r in g]
    jobs = [(r, suffix) for r in records for suffix in ("dat", "atr")]
    with ThreadPoolExecutor(max_workers=4) as pool:
        paths = list(pool.map(lambda z: _mit_download(root, z[0], z[1], checksums), jobs))
    rows, labels, ids, group_ids, codes = [], [], [], [], []
    for group in policy["record_groups"][split]:
        eligible = []
        waves = {}
        for record in group:
            prefix = str(root/"raw/MITBIH"/record)
            values, fields = wfdb.rdsamp(prefix, channels=[policy["lead_indices"][record]])
            if fields["fs"] != 360 or not np.isfinite(values).all():
                raise RuntimeError(f"Invalid MIT-BIH source: {record}")
            waves[record] = values[:, 0]
            annotations = wfdb.rdann(prefix, "atr")
            for sample, symbol in zip(annotations.sample, annotations.symbol):
                if symbol in AAMI_MAP and sample >= 96 and sample+160 <= len(values):
                    eligible.append((record, int(sample), symbol))
        if not eligible:
            raise RuntimeError(f"Patient has no eligible beats: {group}")
        chosen = np.linspace(0, len(eligible)-1, min(MIT_CAPS[split], len(eligible)), dtype=int)
        patient = "MITBIH_"+"_".join(group)
        for i in chosen:
            record, sample, symbol = eligible[i]
            rows.append(waves[record][sample-96:sample+160])
            labels.append(AAMI_MAP[symbol]); codes.append(symbol)
            ids.append(f"MITBIH_{record}_{sample:07d}"); group_ids.append(patient)
    return np.asarray(rows, np.float32), ids, group_ids, {
        "labels": np.asarray(labels, np.int64), "annotation_codes": np.asarray(codes, dtype="U8")
    }, [artifact(p, root) for p in paths]


def _historical_data():
    return Path(os.environ.get("JOINTZIP_BIDMC_DATA", Path(__file__).resolve().parents[3] / "local-data/bidmc"))


def _resp_normalize(values, ids, groups, raw_original):
    x = np.asarray(values, np.float64)
    original = np.asarray(raw_original, np.float64)
    record_ids = np.asarray([str(i).rsplit("_w", 1)[0] for i in ids])
    entries = []
    for record in np.unique(record_ids):
        mask = record_ids == record
        mean, std = float(x[mask].mean()), float(x[mask].std())
        if not std > 0:
            raise RuntimeError(f"Constant full respiratory recording: {record}")
        x[mask] = (x[mask]-mean)/std
        original[mask] = (original[mask]-mean)/std
        entries.append({"id": str(record), "mean": mean, "std": std})
    context = {"kind": "per_record_zscore", "records": entries,
               "window_record_ids": record_ids.tolist(), "fit_interval_seconds": [0, 448],
               "fit_source": "common 5Hz signal; no labels", "inverse": "physical5 = decoded*std+mean"}
    return x.astype(np.float32), original.astype(np.float32), context


def _resp_development(root):
    old = _historical_data()
    splits, sources, train_targets = {}, [], None
    for split in ("train", "val"):
        prepared = old/f"prepared/BIDMC_{split}.npz"
        rawpath = old/f"prepared/BIDMC_{split}_raw125.npy"
        with np.load(prepared, allow_pickle=False) as archive:
            a = {k: archive[k] for k in archive.files}
        raw = np.load(rawpath, allow_pickle=False)
        values, original, context = _resp_normalize(a["physical5"], a["record_ids"], a["group_ids"], raw)
        splits[split] = _persist(root, "RespirationExternal", split, values,
                                a["record_ids"], a["group_ids"], context, original, 125.,
                                targets=a["targets"], target_valid=a["target_valid"],
                                annotator_rates=a["annotator_rates"])
        sources.extend([{"historical_read_only_path": str(p), "sha256": sha(p), "bytes": p.stat().st_size}
                        for p in (prepared, rawpath)])
        if split == "train":
            train_targets = a["targets"][a["target_valid"]]
    if train_targets is None or not len(train_targets):
        raise RuntimeError("No valid TRAIN respiratory references")
    return splits, sources, float(np.median(train_targets))


def _capno_metadata(root):
    root = Path(root)
    path = download(CAPNO_META_URL, root/"raw/CapnoBase/DATASET_METADATA.json")
    metadata = read_json(path)
    if metadata.get("status") != "OK":
        raise RuntimeError("CapnoBase metadata API failed")
    roster = metadata["data"]["latestVersion"]["files"]
    files = sorted([f for f in roster if f["label"].endswith("_8min.mat")], key=lambda f: f["label"])
    if len(files) != 42 or any(f.get("restricted", False) for f in files):
        raise RuntimeError("CapnoBase public 42-case roster changed")
    readme_info = next(f for f in roster if f["label"].lower() == "readme.txt")
    d = readme_info["dataFile"]
    readme = download(CAPNO_FILE_URL+str(d["id"]), root/"raw/CapnoBase/README.txt",
                      d["checksum"]["value"], d["checksum"]["type"].lower())
    if "free to use for research" not in readme.read_text(errors="replace").lower():
        raise RuntimeError("CapnoBase research-use declaration changed")
    policy = {"doi": "10.5683/SP2/NLB8IT", "case_count": 42, "use": "external TEST only",
              "research_use_verified": True, "no_training_or_tuning": True,
              "signal": "CO2 capnogram, not PPG; different modality from BIDMC impedance respiration",
              "format_source": "https://raw.githubusercontent.com/peterhcharlton/info/master/collating_datasets/collate_capnobase_dataset.m",
              "signal_field": "signal.co2.y", "sampling_field": "param.samplingrate.co2",
              "breaths_field": "labels.co2.startinsp.x / param.samplingrate.co2 (author reader convention)",
              "case_files": [{"name": f["label"], "id": f["dataFile"]["id"],
                              "checksum": f["dataFile"]["checksum"], "bytes": f["dataFile"]["filesize"]}
                             for f in files],
              "metadata": artifact(path, root), "readme": artifact(readme, root),
              "test_waveforms_or_labels_parsed": False}
    write_json(root/"preparation/CAPNOBASE_EXTERNAL_TEST_POLICY.json", policy)
    return policy


def _field(obj, path):
    for key in path.split("."):
        obj = obj[key] if isinstance(obj, dict) else getattr(obj, key)
    return obj


def _capno_arrays(root, policy):
    root = Path(root)
    def get(f):
        return download(CAPNO_FILE_URL+str(f["id"]), root/"raw/CapnoBase"/f["name"],
                        f["checksum"]["value"], f["checksum"]["type"].lower())
    with ThreadPoolExecutor(max_workers=4) as pool:
        paths = list(pool.map(get, policy["case_files"]))
    rows, originals, ids, groups, targets, valid, audits, sample_rates = [], [], [], [], [], [], [], []
    for path in paths:
        a = loadmat(path, simplify_cells=True)
        signal = np.asarray(_field(a, "signal.co2.y"), float).reshape(-1)
        fs = float(np.asarray(_field(a, "param.samplingrate.co2")).item())
        if not fs > 0 or not np.isfinite(signal).all() or len(signal) < int(448*fs):
            raise RuntimeError(f"Invalid CapnoBase input: {path.name}")
        ratio = Fraction(5./fs).limit_denominator(10000)
        if abs(float(ratio)*fs-5.) > 1e-9:
            raise RuntimeError("Cannot reproduce rational 5Hz resampling")
        down = resample_poly(signal, ratio.numerator, ratio.denominator,
                             window=("kaiser", 5.), padtype="line").astype(np.float32)
        indices = np.asarray(_field(a, "labels.co2.startinsp.x"), float).reshape(-1)
        if not np.isfinite(indices).all():
            raise RuntimeError(f"Nonfinite expert breath annotations: {path.name}")
        breaths = np.unique(indices)/fs
        record = "CapnoBase_"+path.name.split("_")[0]
        audits.append({"record": record, "annotation_count": len(indices),
                       "unique_annotation_count": len(breaths), "raw_fs": fs,
                       "source_samples": len(signal), "source": artifact(path, root)})
        sample_rates.append(fs)
        for window in range(7):
            lo, hi = window*64., (window+1)*64.
            inside = breaths[(breaths >= lo) & (breaths < hi)]
            target = 60./np.mean(np.diff(inside)) if len(inside) >= 2 else float("nan")
            rows.append(down[window*320:(window+1)*320])
            originals.append(signal[int(lo*fs):int(hi*fs)])
            ids.append(f"{record}_w{window:02d}"); groups.append(record)
            targets.append(target); valid.append(bool(np.isfinite(target)))
    if len(set(sample_rates)) != 1:
        raise RuntimeError("CapnoBase raw sampling rates differ; preserve evidence before extending raw comparison")
    values, raw, context = _resp_normalize(rows, ids, groups, originals)
    return values, ids, groups, {"targets": np.asarray(targets), "target_valid": np.asarray(valid)}, raw, sample_rates[0], context, audits


def _base_metadata(task, length, lag, primary, secondary):
    return {"task": task, "length": length, "L": lag, "L_values": [lag], "mean": 0., "std": 1.,
            "primary": primary, "secondary": secondary,
            "noninferiority_margins": {primary: .5 if task == "rate" else .01,
                                      secondary: .5 if task == "rate" else .01}}


def _verify_artifacts(root, metadata):
    for dataset in metadata["datasets"].values():
        for split in dataset["splits"].values():
            for entry in split.get("artifacts", []):
                path = Path(root)/entry["path"]
                if not path.exists() or path.stat().st_size != entry["bytes"] or sha(path) != entry["sha256"]:
                    raise RuntimeError(f"Prepared input binding failed: {path}")


def _shared_context(root, metadata):
    root = Path(root)
    shared = [{"name": "fixed consumer algorithm", "path": str(Path(__file__).resolve()),
               "bytes": 0, "role": "fixed software shared by all methods; not per-file decoder side information"}]
    dataset = Path(metadata["splits"]["train"]["values_path"]).stem.removesuffix("_train_values")
    config = {"schema": "jointzip.fixed-consumer-config.20261117.v1", "dataset": dataset,
              "parameters": {k: metadata[k] for k in ("task", "primary", "secondary", "fs", "class_names",
                             "class_mean_centroids", "period_threshold", "fallback_bpm", "search_bpm",
                             "peak_parameters") if k in metadata},
              "normalization": "shape consumers center/unit-normalize; spectral consumers detrend and Hann-window",
              "algorithm_version": "20261117-v1"}
    config_path = root/f"preparation/{dataset}_consumer_config.json"
    write_json(config_path, config)
    shared.append({"name": "fixed consumer configuration and fitted TRAIN parameters",
                   "role": "shared downstream consumer/model parameters", **artifact(config_path, root),
                   "accounting": "shared downstream context, reported separately; not part of compressed-file decoding"})
    if metadata["task"] == "shape":
        for role, key in (("fixed uncompressed TRAIN retrieval dictionary", "values_path"),
                          ("fixed TRAIN class labels and dictionary ids", "targets_path")):
            path = root/metadata["splits"]["train"][key]
            shared.append({"name": role, "role": role, **artifact(path, root),
                           "accounting": "shared downstream context, reported separately, excluded from CR numerator and compressed file size"})
    for split in ("train", "val"):
        entry = metadata["splits"][split]
        for key, role in (("targets_path", "evaluation ground truth and unit identifiers"),
                          ("raw_original_path", "preprocessing audit input at original sampling rate")):
            if key in entry:
                path = root/entry[key]
                shared.append({"name": f"{split} {role}", "role": role, **artifact(path, root),
                               "accounting": "evaluation-only context; not required by compressed-file decoding"})
    if metadata["task"] == "rate" and metadata.get("external_test"):
        shared.append({"name": "per-record mean/std decoder context", "bytes": 0,
                       "role": "NOT free external side information: complete records/window mapping is serialized into every actual JZF1 header and charged there",
                       "accounting": "actual per-condition serialized bytes, not this descriptive zero"})
    return shared


def finalize_development_metadata(data_root, protocol_path):
    """Explicit pre-freeze metadata finalization; scientific arrays never change.

    This handles a preparation process started before optional reporting fields
    were added.  The original manifest and a before/after receipt are retained.
    Calling after protocol freeze or TEST materialization is prohibited.
    """
    root = Path(data_root)
    if Path(protocol_path).exists() or (root/"TEST_BINDING.json").exists():
        raise RuntimeError("Development metadata finalization is forbidden after freeze")
    path = root/"PREPARATION.json"
    before = read_json(path)
    _verify_artifacts(root, before)
    after = json.loads(json.dumps(before))
    for metadata in after["datasets"].values():
        metadata["shared_context"] = _shared_context(root, metadata)
    after["consumer_source_sha256"] = sha(__file__)
    if before != after:
        before_hash = sha(path)
        backup = root/f"preparation/PREPARATION_BEFORE_METADATA_FINALIZATION_{before_hash[:12]}.json"
        write_json(backup, before)
        write_json(path, after, immutable=False)
        receipt = {"before_sha256": before_hash, "after_sha256": sha(path),
                   "before_manifest": artifact(backup, root),
                   "fields_updated": ["datasets.*.shared_context", "consumer_source_sha256"],
                   "scientific_arrays_unchanged": True, "test_not_materialized": True,
                   "protocol_absent_at_finalization": str(protocol_path)}
        write_json(root/f"preparation/METADATA_FINALIZATION_{before_hash[:12]}.json", receipt)
    _verify_artifacts(root, after)
    return after


def prepare(data_root, include_test=False, freeze_token=None):
    root = Path(data_root)
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root/"PREPARATION.json"
    if manifest_path.exists():
        result = read_json(manifest_path)
        _verify_artifacts(root, result)
    else:
        datasets = {}
        mit_policy, checksums = _mit_split(root)
        mit = _base_metadata("shape", 256, 16, "shape_map10", "shape_1nn_ba")
        mit.update(source="MIT-BIH 1.0.0 MLII expert-annotated beats", fs=360.,
                   class_names=["N", "S", "V", "F"], split_counts=mit_policy["train_val_test_groups"],
                   aggregation="patient macro of within-patient observed-class macro",
                   dictionary="all uncompressed TRAIN selected beats; fixed across methods",
                   normalization="none; physical mV float32; shape consumer centers and scales independently",
                   scientific_scope="subject-independent morphology retrieval/classification; not clinical prevalence",
                   patient_split=artifact(root/"preparation/MITBIH_PATIENT_SPLIT.json", root), sources=[], splits={})
        for split in ("train", "val"):
            x, ids, groups, targets, sources = _mit_arrays(root, split, mit_policy, checksums)
            mit["splits"][split] = _persist(root, "MITBIH", split, x, ids, groups, **targets)
            mit["sources"].extend(sources)
        mit["splits"]["test"] = _placeholder("MITBIH", MIT_CAPS["test"]*len(mit_policy["record_groups"]["test"]), 256)
        datasets["MITBIH"] = mit
        for name in SYNTHETICS:
            p = SYNTH_POLICY[name]
            task = {"WeakShape": "shape", "WeakPeriod": "rate", "IIDNegative": "iid"}[name]
            primary, secondary = {"shape": ("shape_map10", "shape_1nn_ba"),
                                  "rate": ("rate_tail_spectral_mae", "rate_full_spectral_mae"),
                                  "iid": ("iid_accuracy", "iid_false_period_rate")}[task]
            meta = _base_metadata(task, p["length"], p["L"], primary, secondary)
            meta.update(source="new independent procedural records", policy=p, splits={},
                        seed=SEED, confirmatory_scope="predefined constructed mechanism only; not real-data generality")
            if task == "rate":
                meta.update(fs=p["fs"], fallback_bpm=28.125, search_bpm=[4.,65.])
            for split in ("train", "val"):
                x, ids, groups, targets = synthetic(name, split)
                meta["splits"][split] = _persist(root, name, split, x, ids, groups, **targets)
            meta["splits"]["test"] = _placeholder(name, SYNTH_COUNTS["test"], p["length"])
            if task == "iid":
                x, ids, groups, targets = synthetic(name, "train")
                means = x.astype(float).mean(axis=1)
                meta["class_mean_centroids"] = [float(means[targets["labels"] == c].mean()) for c in (0,1)]
                meta["period_threshold"] = float(np.quantile([_concentration(row) for row in x], .95))
            datasets[name] = meta
        resp = _base_metadata("rate", 320, 80, "rate_spectral_mae", "rate_peak_mae")
        splits, sources, fallback = _resp_development(root)
        capno = _capno_metadata(root)
        splits["test"] = _placeholder("RespirationExternal", 42*7, 320)
        resp.update(fs=5., fallback_bpm=fallback, search_bpm=[4.,65.],
                    peak_parameters={"smooth_seconds": .6, "prominence_sd": .25},
                    source="historical BIDMC TRAIN/VAL -> all42 CapnoBase external TEST",
                    external_test=True, modality_shift="impedance respiration -> CO2 capnogram",
                    normalization="each recording's common 5Hz first448s mean/std, no labels; serialize complete context in each stored file",
                    preprocessing="whole-record scipy resample_poly to5Hz(Kaiser5,padtype=line), first7 nonoverlapping64s windows, final32s unused uniformly",
                    aggregation="patient macro", splits=splits, sources=sources,
                    external_policy=artifact(root/"preparation/CAPNOBASE_EXTERNAL_TEST_POLICY.json", root),
                    raw_original_comparison_required=True,
                    caveat="BIDMC is development already examined in prior study; external CO2 is a modality/domain-shift test, not same-distribution validation")
        datasets["RespirationExternal"] = resp
        for metadata in datasets.values():
            for split in ("train", "val", "test"):
                metadata[f"n_{split}"] = metadata["splits"][split]["n"]
            metadata.setdefault("split_counts", {k: metadata[f"n_{k}"] for k in ("train", "val", "test")})
            metadata["shared_context"] = _shared_context(root, metadata)
        result = {"schema": "jointzip.era-joint.data.v1", "seed": SEED,
                  "datasets": datasets, "synthetic_policy": SYNTH_POLICY,
                  "test_materialized": False, "test_scoring_requires_gate": True,
                  "common_storage": "TRAIN retrieval dictionary and classifier centroids are common task context; disclose separately, do not inflate CR denominator; decoding normalization context is charged in files",
                  "sources_not_modified": True, "consumer_source_sha256": sha(__file__)}
        write_json(manifest_path, result)
    if include_test:
        return materialize_test(root, freeze_token)
    return result


def materialize_test(data_root, freeze_token):
    root = Path(data_root)
    if not isinstance(freeze_token, str) or len(freeze_token) != 64 or any(c not in "0123456789abcdef" for c in freeze_token):
        raise RuntimeError("TEST materialization requires SHA256 of frozen protocol")
    base = read_json(root/"PREPARATION.json")
    binding_path = root/"TEST_BINDING.json"
    if binding_path.exists():
        binding = read_json(binding_path)
        if binding["freeze_token"] != freeze_token or binding["preparation_sha256"] != sha(root/"PREPARATION.json"):
            raise RuntimeError("TEST binding does not match protocol/preparation")
    else:
        entries = {}
        policy = read_json(root/"preparation/MITBIH_PATIENT_SPLIT.json")
        x, ids, groups, targets, sources = _mit_arrays(root, "test", policy, _mit_checksums(root))
        entries["MITBIH"] = _persist(root, "MITBIH", "test", x, ids, groups, **targets)
        entries["MITBIH"]["sources"] = sources
        for name in SYNTHETICS:
            x, ids, groups, targets = synthetic(name, "test")
            entries[name] = _persist(root, name, "test", x, ids, groups, **targets)
        capno = read_json(root/"preparation/CAPNOBASE_EXTERNAL_TEST_POLICY.json")
        x, ids, groups, targets, original, fs, context, audits = _capno_arrays(root, capno)
        entries["RespirationExternal"] = _persist(root, "RespirationExternal", "test", x, ids, groups,
                                                   context, original, fs, **targets)
        entries["RespirationExternal"]["annotation_format_audits"] = audits
        binding = {"schema": "jointzip.era-joint.test-binding.v1", "freeze_token": freeze_token,
                   "preparation_sha256": sha(root/"PREPARATION.json"), "datasets": entries,
                   "targets_scored": False, "all_cases_retained": True}
        write_json(binding_path, binding)
    for name, entry in binding["datasets"].items():
        base["datasets"][name]["splits"]["test"] = entry
        base["datasets"][name]["n_test"] = entry["n"]
    base.update(test_materialized=True, freeze_token=freeze_token, test_binding=artifact(binding_path, root))
    _verify_artifacts(root, base)
    return base


def manifest(data_root):
    root = Path(data_root)
    base = read_json(root/"PREPARATION.json")
    if (root/"TEST_BINDING.json").exists():
        binding = read_json(root/"TEST_BINDING.json")
        if binding["preparation_sha256"] != sha(root/"PREPARATION.json"):
            raise RuntimeError("Preparation/TEST binding mismatch")
        for name, entry in binding["datasets"].items():
            base["datasets"][name]["splits"]["test"] = entry
            base["datasets"][name]["n_test"] = entry["n"]
        base.update(freeze_token=binding["freeze_token"], test_materialized=True)
    return base


def _gate(root, scoring_gate):
    if scoring_gate is None:
        raise RuntimeError("TEST targets require an explicit frozen scoring gate")
    path = Path(scoring_gate)
    gate = read_json(path)
    binding = read_json(Path(root)/"TEST_BINDING.json")
    if gate.get("selection_frozen") is not True or gate.get("freeze_token") != binding["freeze_token"]:
        raise RuntimeError("TEST scoring gate/protocol mismatch")
    plan = Path(gate.get("selection_plan_path", path.parent/"SELECTION_PLAN.json"))
    if not plan.is_absolute():
        plan = path.parent/plan
    if not plan.exists() or gate.get("selection_plan_sha256") != sha(plan):
        raise RuntimeError("TEST scoring gate selection hash mismatch")
    return gate


def load(data_root, dataset, split, allow_test=False):
    root = Path(data_root)
    meta = manifest(root)
    if split == "test" and (not allow_test or not meta.get("test_materialized")):
        raise RuntimeError("TEST inputs have not been authorized/materialized")
    entry = meta["datasets"][dataset]["splits"][split]
    result = {"values": np.load(root/entry["values_path"], allow_pickle=False)}
    with np.load(root/entry["targets_path"], allow_pickle=False) as archive:
        keys = ("record_ids", "group_ids") if split == "test" else archive.files
        result.update({k: archive[k] for k in keys})
    result.update(ids=result["record_ids"], groups=result["group_ids"])
    return result


def _normalize(x):
    x = np.asarray(x, float)
    centered = x-x.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(centered, axis=1, keepdims=True)
    return np.divide(centered, norm, out=np.zeros_like(centered), where=norm > 0)


def _concentration(row):
    _, power = periodogram(np.asarray(row, float), window="hann", detrend="constant")
    power = power[1:]
    return float(power.max()/power.sum()) if power.sum() > 0 else 0.


def _spectral(row, fs, fallback):
    row = np.asarray(row, float)
    if len(row) < 4 or not np.isfinite(row).all() or np.std(row) == 0:
        return fallback, True
    frequencies, power = periodogram(row, fs=fs, window="hann", detrend="constant",
                                     nfft=8*len(row), scaling="density")
    selected = np.flatnonzero((frequencies >= 4/60) & (frequencies <= 65/60))
    if not len(selected) or power[selected].max() <= 0:
        return fallback, True
    winner = selected[np.argmax(power[selected])]
    return float(frequencies[winner]*60), False


def _peak(row, fs, fallback):
    row = np.asarray(row, float)
    if len(row) < 5 or np.std(row) == 0:
        return fallback, True
    width = max(3, int(round(.6*fs)) | 1)
    width = min(width, len(row)-(1-len(row)%2))
    smoothed = savgol_filter(row, width, min(2, width-1))
    peaks, _ = find_peaks(smoothed, distance=max(1, int(math.floor(fs*60/65))),
                          prominence=.25*np.std(smoothed))
    if len(peaks) < 2:
        return fallback, True
    value = float(60*fs/np.mean(np.diff(peaks)))
    return (value, False) if 4 <= value <= 65 else (fallback, True)


def _aggregate(values, groups, labels=None):
    ids, utilities = [], []
    for group in np.unique(groups):
        mask = groups == group
        if labels is None:
            result = float(np.mean(values[mask]))
        else:
            result = float(np.mean([np.mean(values[mask & (labels == c)]) for c in np.unique(labels[mask])]))
        ids.append(str(group)); utilities.append(result)
    return ids, utilities


def evaluate(data_root, dataset, split, reconstruction, allow_test=False,
             scoring_gate=None, indices=None, raw_original=False):
    root = Path(data_root)
    all_meta = manifest(root)
    meta = all_meta["datasets"][dataset]
    if split == "test":
        _gate(root, scoring_gate)
    entry = meta["splits"][split]
    with np.load(root/entry["targets_path"], allow_pickle=False) as archive:
        truth = {k: archive[k] for k in archive.files}
    if indices is not None:
        indices = np.asarray(indices, int)
        truth = {k: v[indices] for k, v in truth.items()}
    x = np.asarray(reconstruction, np.float32)
    if x.ndim == 3 and x.shape[1] == 1:
        x = x[:, 0]
    expected_length = round(entry["raw_fs"]*64) if raw_original else meta["length"]
    if x.shape != (len(truth["record_ids"]), expected_length) or not np.isfinite(x).all():
        raise ValueError(f"Consumer shape/nonfinite mismatch: {dataset}/{split}: {x.shape}")
    metrics, predictions = [], {}
    groups = truth["group_ids"]

    def add(consumer, per_record_utility, higher=True, labels=None, mask=None):
        selected = np.ones(len(x), dtype=bool) if mask is None else mask
        if not selected.any():
            raise RuntimeError(f"No evaluable units: {dataset}/{split}/{consumer}")
        uid, utility = _aggregate(np.asarray(per_record_utility)[selected], groups[selected],
                                  None if labels is None else labels[selected])
        score = float(np.mean(utility))*(1 if higher else -1)
        delta = meta["noninferiority_margins"][consumer]
        metrics.append({"consumer": consumer, "name": consumer,
                        "primary": consumer == meta["primary"], "higher_is_better": higher,
                        "score": score, "unit_ids": uid, "utility": utility, "unit_values": utility,
                        "noninferiority_margin": delta, "n_units": len(uid),
                        "n_records_evaluable": int(selected.sum()), "n_records_total": len(x),
                        "aggregation": "independent-unit macro; within-unit observed-class macro" if labels is not None else "independent-unit macro"})

    if meta["task"] == "shape":
        reference = load(root, dataset, "train")
        q, bank = _normalize(x), _normalize(reference["values"])
        distances = 2-2*q@bank.T
        labels = truth["labels"]
        ap, correct, top, nearest = [], [], [], []
        for i, row in enumerate(distances):
            excluded = reference["record_ids"] == truth["record_ids"][i]
            row[excluded] = np.inf
            ranking = np.argsort(row, kind="stable")
            ranking = ranking[np.isfinite(row[ranking])]
            if not len(ranking):
                raise RuntimeError("Empty fixed TRAIN dictionary")
            rel = reference["labels"][ranking[:10]] == labels[i]
            total_rel = np.sum((reference["labels"] == labels[i]) & ~excluded)
            ap.append(float(np.sum(np.cumsum(rel)/(np.arange(len(rel))+1)*rel)/min(10, total_rel)) if total_rel else 0.)
            prediction = int(reference["labels"][ranking[0]])
            correct.append(float(prediction == labels[i])); nearest.append(prediction)
            top.append(ranking[:10].tolist())
        add("shape_map10", ap, labels=labels)
        add("shape_1nn_ba", correct, labels=labels)
        predictions = {"query_ids": truth["record_ids"].tolist(), "reference_ids": reference["record_ids"].tolist(),
                       "labels": labels.tolist(), "top10_indices": top, "nearest_labels": nearest,
                       "ap": ap, "correct": correct, "dictionary_stored_separately": True}
    elif meta["task"] == "rate":
        fs = entry["raw_fs"] if raw_original else meta["fs"]
        fallback = meta["fallback_bpm"]
        consumers = [("rate_tail_spectral_mae", 1, "spectral"), ("rate_full_spectral_mae", 0, "spectral")] if dataset == "WeakPeriod" else [("rate_spectral_mae", 0, "spectral"), ("rate_peak_mae", 0, "peak")]
        valid = truth["target_valid"] & np.isfinite(truth["targets"])
        predictions = {"record_ids": truth["record_ids"].tolist(), "targets": [float(t) if np.isfinite(t) else None for t in truth["targets"]],
                       "target_valid": valid.tolist(), "predictions": {}, "failures": {}}
        for consumer, skip, method in consumers:
            result = [(_spectral(row[skip:], fs, fallback) if method == "spectral" else _peak(row[skip:], fs, fallback)) for row in x]
            predicted = np.asarray([r[0] for r in result])
            failed = np.asarray([r[1] for r in result])
            error = np.abs(predicted-truth["targets"])
            add(consumer, -error, higher=False, mask=valid)
            metrics[-1].update(failure_count=int(failed.sum()), failure_rate=float(failed.mean()),
                               invalid_reference_count=int((~valid).sum()), fallback_bpm=fallback)
            predictions["predictions"][consumer] = predicted.tolist()
            predictions["failures"][consumer] = failed.tolist()
    elif meta["task"] == "iid":
        means = x.astype(float).mean(axis=1)
        center = np.asarray(meta["class_mean_centroids"])
        prediction = np.argmin(np.abs(means[:, None]-center[None, :]), axis=1)
        correct = (prediction == truth["labels"]).astype(float)
        false_period = np.asarray([_concentration(row) > meta["period_threshold"] for row in x], float)
        add("iid_accuracy", correct)
        add("iid_false_period_rate", -false_period, higher=False)
        predictions = {"record_ids": truth["record_ids"].tolist(), "labels": prediction.tolist(),
                       "correct": correct.tolist(), "false_period": false_period.tolist()}
    else:
        raise ValueError(meta["task"])
    return {"dataset": dataset, "split": split, "metrics": metrics, "predictions": predictions,
            "raw_original": raw_original, "indices": None if indices is None else indices.tolist()}


def evaluate_preprocessing(data_root, split, scoring_gate=None):
    """Raw-original-rate versus common Raw5Hz, with identical target/fallback policy."""
    root = Path(data_root)
    if split == "test":
        _gate(root, scoring_gate)
    meta = manifest(root)
    dataset = "RespirationExternal"
    entry = meta["datasets"][dataset]["splits"][split]
    rows = []
    for representation, key, raw_original in (("raw_nativefs", "raw_original_path", True),
                                               ("raw5Hz", "values_path", False)):
        values = np.load(root/entry[key], allow_pickle=False)
        evaluation = evaluate(root, dataset, split, values, scoring_gate=scoring_gate,
                              raw_original=raw_original)
        for metric in evaluation["metrics"]:
            rows.append({"dataset": dataset, "split": split, "representation": representation,
                         "sampling_rate": entry["raw_fs"] if raw_original else 5.,
                         "compressed": False, "downsampling_counted_as_CR": False,
                         **metric})
    return rows


def self_test():
    for name in SYNTHETICS:
        a = synthetic(name, "train")
        b = synthetic(name, "train")
        assert np.array_equal(a[0], b[0]) and a[0].shape[0] == 256
        assert not np.array_equal(a[0][:128], synthetic(name, "val")[0])
        assert np.bincount(a[3]["labels"]).tolist() == [128, 128]
    assert AAMI_MAP["N"] == 0 and AAMI_MAP["A"] == 1 and AAMI_MAP["V"] == 2 and AAMI_MAP["F"] == 3
    row = np.sin(2*np.pi*np.arange(320)*.2/5.)
    prediction, failed = _spectral(row, 5., 20.)
    assert not failed and abs(prediction-12.) < .2
    assert _spectral(np.ones(128), 5., 20.) == (20., True)
    uid, u = _aggregate(np.asarray([0.,1.,1.,1.]), np.asarray(["p1","p1","p2","p2"]), np.asarray([0,0,0,1]))
    assert uid == ["p1","p2"] and u == [.5,1.]
    return {"passed": True, "synthetic_disjoint_seed_checks": 3,
            "test_scientific_data_read": False}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "materialize-test", "self-test"])
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--freeze-token")
    args = parser.parse_args()
    if args.command == "self-test":
        result = self_test()
    elif args.command == "prepare":
        result = prepare(args.data_root)
        result = {"datasets": {k: {n: v[n] for n in ("n_train","n_val","n_test","length")} for k,v in result["datasets"].items()}, "test_materialized": False}
    else:
        result = materialize_test(args.data_root, args.freeze_token)
        result = {"test_materialized": result["test_materialized"], "freeze_token": result["freeze_token"]}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
