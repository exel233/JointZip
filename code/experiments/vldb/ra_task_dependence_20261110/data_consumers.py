"""Frozen data preparation and transparent consumers for the R/A task study.

Only TRAIN/VAL are scored by ``prepare_training``.  TEST compression inputs
are separate .npy files; labels/targets remain in a separate sealed .npz until
``evaluate(..., scoring_gate=...)`` is explicitly called after selection.
All persisted paths below are relative to data_root, so Windows and WSL share
the same files.  No historical experiment modules or artifacts are modified.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import re
import struct
import time
import urllib.request
import zipfile

import numpy as np
import scipy
from scipy.signal import find_peaks, periodogram, resample_poly, savgol_filter

SEED = 20261110
DATASETS = ("ECG5000", "BIDMC", "SynthShape", "SynthFrequency", "SynthIID")
BIDMC_URL = "https://physionet.org/files/bidmc/1.0.0/"
ECG_URL = "https://www.timeseriesclassification.com/aeon-toolkit/ECG5000.zip"
MODULE_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
SPLIT_COUNTS = {"train": 256, "val": 128, "test": 256}
SYNTHETIC_POLICY = {
    "length": 512, "split_counts": SPLIT_COUNTS,
    "seed": SEED, "rng": "numpy.random.PCG64 with SeedSequence([seed,family_id,split_id])",
    "shape": {"classes": 2, "fourier_bins": [3, 7, 13, 21],
              "amplitudes": [1., .7, .4, .25],
              "phases": [[0., 0., 0., 0.], [0., math.pi/2, math.pi, 3*math.pi/2]],
              "template_rms": 1., "gain_uniform": [.2, 1.2],
              "offset_uniform": [-1., 1.], "noise_sd_relative_to_gain": .05},
    "frequency": {"fs": 5., "bpm_levels": [6., 12., 24., 48.],
                  "phase_uniform": [0., 2*math.pi], "gain_uniform": [.5, 1.5],
                  "offset_uniform": [-1., 1.], "noise_sd_relative_to_gain": .1},
    "iid": {"classes": 2, "means": [-.5, .5], "noise_sd": 1.,
            "classifier": "nearest TRAIN class mean of per-record arithmetic mean",
            "period_false_alarm_threshold": "95th percentile of Raw TRAIN Hann band peak concentration"},
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value, immutable=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+"\n").encode()
    if immutable and path.exists():
        if path.read_bytes() != data:
            raise RuntimeError(f"Immutable preparation differs: {path}")
        return
    temp = path.with_suffix(path.suffix+".tmp")
    temp.write_bytes(data)
    temp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+".tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temp.replace(path)


def array_dict(path):
    with np.load(path, allow_pickle=False) as value:
        return {k: value[k] for k in value.files}


def artifact(path, root):
    path, root = Path(path), Path(root)
    return {"path": path.relative_to(root).as_posix(), "sha256": sha(path),
            "bytes": path.stat().st_size}


def download(url, path, expected=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        last = None
        for attempt in range(4):
            try:
                request = urllib.request.Request(url, headers={"User-Agent": "JointZip reproducible research data preparation"})
                with urllib.request.urlopen(request, timeout=90) as response:
                    body = response.read()
                if not body or body[:100].lower().find(b"<html") >= 0:
                    raise RuntimeError(f"Unexpected HTML/empty data from {url}")
                temp = path.with_suffix(path.suffix+".download")
                temp.write_bytes(body)
                if expected and sha(temp) != expected:
                    raise RuntimeError(f"Official checksum mismatch: {url}")
                temp.replace(path)
                break
            except Exception as exc:
                last = exc
                if attempt == 3:
                    raise
                time.sleep(1+attempt)
        if not path.exists():
            raise RuntimeError(str(last))
    if expected and sha(path) != expected:
        raise RuntimeError(f"Existing official file checksum mismatch: {path}")
    return path


def official_bidmc_checksums(root):
    path = download(BIDMC_URL+"SHA256SUMS.txt", Path(root)/"raw/BIDMC/SHA256SUMS.txt")
    result = {}
    for line in path.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        result[name.lstrip(" *")] = digest
    return result


def bidmc_file(root, index, suffix, checksums):
    rel = f"bidmc_csv/bidmc_{index:02d}_{suffix}"
    if rel not in checksums:
        raise RuntimeError(f"Official checksum roster missing {rel}")
    return download(BIDMC_URL+rel, Path(root)/"raw/BIDMC"/rel, checksums[rel])


def prepare_patient_manifest(root):
    """Only Fix metadata is parsed before the patient split is persisted."""
    root = Path(root)
    checksums = official_bidmc_checksums(root)
    with ThreadPoolExecutor(max_workers=6) as pool:
        paths = list(pool.map(lambda i: bidmc_file(root, i, "Fix.txt", checksums), range(1, 54)))
    rows = []
    for i, path in enumerate(paths, 1):
        text = path.read_text()
        patient = re.search(r"MIMIC II matched wdb ID:\s*(\S+)", text)
        recording = re.search(r"MIMIC II data segment:\s*(.+)", text)
        if not patient or not recording:
            raise RuntimeError(f"Cannot identify real patient/recording: {path}")
        rows.append({"record": i, "patient_id": patient.group(1),
                     "recording_id": recording.group(1).strip(), "fix": artifact(path, root)})
    known = {r["patient_id"] for r in rows if r["record"] <= 5}
    remaining = {}
    excluded = []
    for row in rows:
        if row["record"] <= 5 or row["patient_id"] in known:
            excluded.append(row["record"])
        else:
            remaining.setdefault(row["patient_id"], []).append(row["record"])
    groups = sorted(remaining, key=lambda p: min(remaining[p]))
    if len(groups) <= 32:
        raise RuntimeError(f"Only {len(groups)} independent eligible patients; design requires >32 before TEST")
    by_split = {"train": groups[:24], "val": groups[24:32], "test": groups[32:]}
    records = {s: sorted(i for p in patients for i in remaining[p]) for s, patients in by_split.items()}
    result = {"schema": "jointzip.ra.patient-split.v1", "records": rows,
              "known_development_records": list(range(1,6)), "excluded_records": excluded,
              "known_patient_ids": sorted(known), "patients": by_split, "split_records": records,
              "eligible_patients": len(groups), "all_53_fix_parsed": True,
              "new_waveforms_or_reference_scores_used_for_split": False,
              "format_probe": "Before complete Fix audit, record06 Breaths header and first two annotation rows were inspected only to identify file columns; no rate or score was computed. This record was provisionally TRAIN. All full waveform/annotation parsing starts after this manifest."}
    write_json(root/"preparation/BIDMC_PATIENT_SPLIT.json", result, immutable=True)
    return result, checksums


def _ecg_array(archive, split):
    """Read precisely the requested member, never inspect TEST to split TRAIN."""
    with zipfile.ZipFile(archive) as source:
        names = source.namelist()
        member = next((n for ext in (".txt", ".tsv", ".ts") for n in names
                       if n.lower().endswith(f"ecg5000_{split}{ext}".lower())), None)
        if member is None:
            raise RuntimeError("Official ECG5000 archive has no supported member")
        content = source.read(member).decode("utf-8-sig")
    if member.lower().endswith(".ts"):
        data = content[content.lower().index("@data")+len("@data"):]
        lines = [r.strip() for r in data.splitlines() if r.strip() and not r.startswith("#")]
        values = np.asarray([[float(v) for v in row.rsplit(":",1)[0].split(",")] for row in lines], np.float32)
        labels = np.asarray([int(float(row.rsplit(":",1)[1])) for row in lines], np.int64)
    else:
        data = np.loadtxt(io.StringIO(content))
        labels, values = data[:,0].astype(np.int64), data[:,1:].astype(np.float32)
    expected = 500 if split.upper() == "TRAIN" else 4500
    if values.shape != (expected,140) or not np.isfinite(values).all():
        raise RuntimeError("Official ECG5000 input shape or finite-value check failed")
    return values, labels


def _pack(values, ids, groups, **extra):
    return {"values": np.asarray(values, np.float32), "record_ids": np.asarray(ids, dtype="U64"),
            "group_ids": np.asarray(groups, dtype="U64"), **extra}


def prepare_ecg(root):
    root = Path(root)
    archive = download(ECG_URL, root/"raw/ECG5000/ECG5000.zip")
    values, labels = _ecg_array(archive, "TRAIN")
    rng = np.random.default_rng(SEED)
    fit, val = [], []
    for label in np.unique(labels):
        ids = np.flatnonzero(labels == label)
        ids = rng.permutation(ids)
        nval = min(len(ids)-1, max(1, int(math.ceil(.2*len(ids))))) if len(ids)>1 else 0
        val.extend(ids[:nval].tolist()); fit.extend(ids[nval:].tolist())
    fit, val = np.sort(fit), np.sort(val)
    ids = np.asarray([f"ECG5000_official_train_{i:04d}" for i in range(500)])
    for split, chosen in (("train",fit),("val",val)):
        save_npz(root/f"prepared/ECG5000_{split}.npz", **_pack(values[chosen], ids[chosen],
                 ["ECG5000_single_patient"]*len(chosen), labels=labels[chosen]))
    save_npz(root/"prepared/ECG5000_reference_full_train.npz", **_pack(values, ids,
             ["ECG5000_single_patient"]*500, labels=labels))
    return {"task": "shape", "length":140, "L_values":[16], "mean":0., "std":1.,
            "n_train":len(fit), "n_val":len(val), "n_test":4500, "official_train":500,
            "classes":np.unique(labels).tolist(), "train_class_counts":counts(labels[fit]),
            "val_class_counts":counts(labels[val]), "source":artifact(archive,root),
            "source_url":ECG_URL, "encoding_input":"official values converted to float32; no per-record encoding normalization",
            "validation_indices":val.tolist(), "fit_indices":fit.tolist(),
            "test_reference":"all 500 official Raw TRAIN records", "fs":None}


def counts(values):
    labels, n = np.unique(values, return_counts=True)
    return {str(k):int(v) for k,v in zip(labels,n)}


def _breath_arrays(path,return_audit=False):
    columns = [[],[]]
    with Path(path).open(newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        if len(header)!=2 or "ann1" not in header[0] or "ann2" not in header[1]:
            raise RuntimeError("Unexpected manual breath columns")
        for row in reader:
            for j in range(2):
                value = row[j].strip() if j<len(row) else ""
                if value and value.lower()!="nan":
                    columns[j].append(float(value))
    result = [np.asarray(col,np.float64) for col in columns]
    if any(not np.isfinite(x).all() or (x<1).any() or (x>60001).any() or (x!=np.floor(x)).any() for x in result):
        raise RuntimeError(f"Invalid manual breath sample indices: {path}")
    audit={"source":Path(path).name,"source_sha256":sha(path),"annotators":[]}
    normalized=[]
    for original in result:
        events=np.unique(original)
        audit["annotators"].append({"original_sample_sequence":original.astype(int).tolist(),
            "original_event_count":len(original),"normalized_event_count":len(events),
            "duplicate_events_removed":len(original)-len(events),
            "negative_adjacent_steps":int((np.diff(original)<0).sum()),
            "zero_adjacent_steps":int((np.diff(original)==0).sum()),
            "normalized_samples_int64_le_sha256":hashlib.sha256(events.astype("<i8").tobytes()).hexdigest()})
        normalized.append(events)
    # Official CSV contains MATLAB/one-based signal sample numbers. Convert
    # sample one to t=0, while differences (and thus rates) are unaffected.
    seconds=[(x-1.)/125. for x in normalized]
    return (seconds,audit) if return_audit else seconds


def _bidmc_arrays(root, records, patient_lookup, checksums, read_targets=True):
    rows, raw125, ids, groups, targets, annotators, valid = [],[],[],[],[],[],[]
    for index in records:
        signal_path = bidmc_file(root,index,"Signals.csv",checksums)
        with signal_path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            header = {k.strip():k for k in reader.fieldnames}
            if "RESP" not in header or "Time [s]" not in header:
                raise RuntimeError("BIDMC signal columns missing")
            data = np.asarray([[float(row[header["Time [s]"]]),float(row[header["RESP"]])] for row in reader])
        # Official CSV time values lose decimals at larger times. The source
        # declares a uniform 125 Hz grid; check rounded timestamps against row
        # index rather than treating rounded duplicate timestamps as samples.
        if data.shape!=(60001,2) or not np.isfinite(data).all() or not np.allclose(data[:,0],np.arange(60001)/125.,rtol=0,atol=.0050001):
            raise RuntimeError(f"Unexpected BIDMC sampling: record {index}")
        # Whole-record anti-alias filtering is shared by all methods. Only
        # 0..448 seconds are evaluated; no adjacent-window duplication.
        down = resample_poly(data[:,1],up=1,down=25,window=("kaiser",5.0),padtype="line")
        breath=None
        if read_targets:
            breath,audit=_breath_arrays(bidmc_file(root,index,"Breaths.csv",checksums),return_audit=True)
            write_json(Path(root)/f"annotation_audit/bidmc_{index:02d}.json",audit,immutable=True)
        for w in range(7):
            rows.append(down[w*320:(w+1)*320]); raw125.append(data[w*8000:(w+1)*8000,1])
            ids.append(f"BIDMC_{index:02d}_w{w:02d}"); groups.append(patient_lookup[index])
            if breath is not None:
                rr=[]
                for times in breath:
                    inside=times[(times>=w*64)&(times<(w+1)*64)]
                    rr.append(float(60./np.mean(np.diff(inside))) if len(inside)>=2 else np.nan)
                annotators.append(rr); valid.append(bool(np.isfinite(rr).all()))
                targets.append(float(np.mean(rr)) if valid[-1] else np.nan)
    pack=_pack(rows,ids,groups)
    if read_targets:
        pack.update(targets=np.asarray(targets),target_valid=np.asarray(valid),
                    annotator_rates=np.asarray(annotators))
    return pack,np.asarray(raw125,np.float32)


def prepare_bidmc(root, manifest, checksums):
    root=Path(root)
    lookup={r["record"]:r["patient_id"] for r in manifest["records"]}
    # Download TEST bytes without parsing waveform columns or breath labels.
    indices=sorted(i for s in manifest["split_records"].values() for i in s)
    jobs=[(i,suffix) for i in indices for suffix in ("Signals.csv","Breaths.csv")]
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(lambda z:bidmc_file(root,z[0],z[1],checksums),jobs))
    arrays={}; raw={}
    for split in ("train","val"):
        arrays[split],raw[split]=_bidmc_arrays(root,manifest["split_records"][split],lookup,checksums)
    mean=float(arrays["train"]["values"].astype(np.float64).mean())
    std=float(arrays["train"]["values"].astype(np.float64).std(ddof=0))
    if not std>0:
        raise RuntimeError("BIDMC TRAIN global standard deviation is zero")
    for split,value in arrays.items():
        # Canonical physical5 is float32 after common filtering, followed by
        # TRAIN standardization and a second explicit float32 rounding.
        value["physical5"]=value["values"].copy()
        value["values"]=((value["values"].astype(np.float64)-mean)/std).astype(np.float32)
        save_npz(root/f"prepared/BIDMC_{split}.npz",**value)
        np.save(root/f"prepared/BIDMC_{split}_raw125.npy",raw[split],allow_pickle=False)
    if not arrays["train"]["target_valid"].any():
        raise RuntimeError("No valid TRAIN manual respiratory reference; cannot freeze failure fallback")
    fallback=float(np.median(arrays["train"]["targets"][arrays["train"]["target_valid"]]))
    meta={"task":"rate", "length":320, "L_values":[80,16], "mean":mean,"std":std,
          "fs":5.,"raw_fs":125.,"n_train":len(arrays["train"]["values"]),
          "n_val":len(arrays["val"]["values"]),"n_test":7*len(manifest["split_records"]["test"]),
          "fallback_bpm":fallback,"search_bpm":[4.,65.],"window_seconds":64,
          "patient_split":artifact(root/"preparation/BIDMC_PATIENT_SPLIT.json",root),
          "preprocessing":{"function":"scipy.signal.resample_poly", "up":1,"down":25,
             "window":["kaiser",5.0],"padtype":"line","axis":-1,
             "filter_scope":"complete record", "rounding":"resampled physical signal float32, then TRAIN-only standardization to float32",
             "time_grid":"official 125 Hz row index; CSV timestamp rendering checked within 0.0050001 seconds",
             "annotation_normalization":"each annotator: validate finite integer indices 1..60001, sort independently, remove exact duplicate sample indices, then convert (index-1)/125; preserve original sequence/counts/hash in annotation_audit",
             "discarded_tail_seconds":32,"cr_denominator":"5Hz standardized float32 values only",
             "inverse":"float64(reconstruction)*std+mean", "serialized_parameters":"mean/std serialized as actual JSON numbers in JZF1 metadata; count the complete serialized container, not an assumed 16-byte payload"}}
    peak_grid=[]
    for smooth in (.2,.6,1.0):
        for prominence in (.1,.25,.5):
            spec={"smooth_seconds":smooth,"prominence_sd":prominence}
            pred,failed=rate_predictions(arrays["val"]["physical5"],5.,"peak",fallback,spec)
            error=np.abs(pred-arrays["val"]["targets"])
            score=group_mean(error[arrays["val"]["target_valid"]], arrays["val"]["group_ids"][arrays["val"]["target_valid"]])
            peak_grid.append({**spec,"val_patient_macro_mae":score,"failures":int(failed.sum())})
    if not arrays["val"]["target_valid"].any():
        raise RuntimeError("No valid VAL manual respiratory reference; cannot choose peak settings")
    chosen=min(peak_grid,key=lambda r:(r["val_patient_macro_mae"],r["smooth_seconds"],r["prominence_sd"]))
    meta["peak_parameters"]={k:chosen[k] for k in ("smooth_seconds","prominence_sd")}
    meta["peak_raw_val_grid"]=peak_grid
    return meta


def synthetic(family, split):
    family_id={"SynthShape":1,"SynthFrequency":2,"SynthIID":3}[family]
    split_id={"train":1,"val":2,"test":3}[split]
    rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED,family_id,split_id])))
    n=SPLIT_COUNTS[split]; length=512
    if family=="SynthShape":
        labels=np.arange(n)%2; rng.shuffle(labels)
        t=np.arange(length)/length
        policy=SYNTHETIC_POLICY["shape"]
        templates=np.asarray([sum(a*np.cos(2*np.pi*k*t+p) for a,k,p in zip(policy["amplitudes"],policy["fourier_bins"],phases)) for phases in policy["phases"]])
        templates/=np.sqrt(np.mean(templates**2,axis=1,keepdims=True))
        gain=rng.uniform(.2,1.2,n);offset=rng.uniform(-1,1,n)
        values=gain[:,None]*(templates[labels]+.05*rng.normal(size=(n,length)))+offset[:,None]
        extra={"labels":labels.astype(np.int64)}
    elif family=="SynthFrequency":
        labels=np.arange(n)%4;rng.shuffle(labels)
        target=np.asarray([6.,12.,24.,48.])[labels]
        phase=rng.uniform(0,2*np.pi,n);gain=rng.uniform(.5,1.5,n);offset=rng.uniform(-1,1,n)
        t=np.arange(length)/5.
        values=gain[:,None]*(np.sqrt(2)*np.sin(2*np.pi*(target/60.)[:,None]*t+phase[:,None])+.1*rng.normal(size=(n,length)))+offset[:,None]
        extra={"targets":target,"target_valid":np.ones(n,bool),"frequency_class":labels.astype(np.int64)}
    else:
        labels=np.arange(n)%2;rng.shuffle(labels)
        values=np.where(labels[:,None]==0,-.5,.5)+rng.normal(size=(n,length))
        extra={"labels":labels.astype(np.int64)}
    ids=[f"{family}_{split}_{i:04d}" for i in range(n)]
    return _pack(values,ids,ids,**extra)


def prepare_synthetic(root):
    result={}
    for family in ("SynthShape","SynthFrequency","SynthIID"):
        arrays={s:synthetic(family,s) for s in ("train","val")}
        for split,array in arrays.items():
            save_npz(Path(root)/f"prepared/{family}_{split}.npz",**array)
        meta={"task":{"SynthShape":"shape","SynthFrequency":"rate","SynthIID":"iid"}[family],
              "mean":0.,"std":1.,"length":512,"L_values":[80,16] if family=="SynthFrequency" else [16],
              "fs":5.,"n_train":256,"n_val":128,"n_test":256}
        if family=="SynthFrequency":
            meta.update(fallback_bpm=18.,search_bpm=[4.,65.],
                        peak_parameters={"smooth_seconds":.6,"prominence_sd":.25})
        if family=="SynthIID":
            train=arrays["train"]
            meta["class_mean_centers"]=[float(train["values"][train["labels"]==c].mean(axis=1).mean()) for c in (0,1)]
            concentrations=np.asarray([spectral_prediction(row,5.)[2] for row in train["values"]])
            meta["period_concentration_threshold"]=float(np.quantile(concentrations,.95))
        result[family]=meta
    return result


def normalize_shape(values):
    x=np.asarray(values,np.float64)
    if x.ndim!=2 or not np.isfinite(x).all():
        raise ValueError("Shape consumer expects finite records×time")
    centered=x-x.mean(axis=1,keepdims=True)
    std=np.sqrt(np.mean(centered*centered,axis=1,keepdims=True))
    return np.divide(centered,std,out=np.zeros_like(centered),where=std>0), (std[:,0]==0)


def group_mean(values,groups):
    values=np.asarray(values,np.float64);groups=np.asarray(groups)
    if len(values)==0:
        return None
    return float(np.mean([values[groups==g].mean() for g in np.unique(groups)]))


def shape_scores(reference, archive):
    q,qconstant=normalize_shape(reference["values"])
    a,aconstant=normalize_shape(archive["values"])
    # Exact computed distance ties retain original stable archive/reference ID
    # order. IDs are assigned in input order and never sorted by class.
    distance=np.maximum(0.,np.sum(q*q,axis=1)[:,None]+np.sum(a*a,axis=1)[None,:]-2*q@a.T)
    self_pair=reference["record_ids"][:,None]==archive["record_ids"][None,:]
    distance[self_pair]=np.inf
    ranks=np.argsort(distance,axis=1,kind="stable")
    ap=[];missing=0;random_ap=[]
    for i,row in enumerate(ranks):
        legal=row[np.isfinite(distance[i,row])]
        relevant=(archive["labels"]==reference["labels"][i])&~self_pair[i]
        denominator=min(10,int(relevant.sum()))
        total=len(legal); good=int(relevant.sum())
        if denominator==0:
            ap.append(0.);random_ap.append(0.);missing+=1
        else:
            top=relevant[legal[:10]]
            ap.append(float(np.sum(np.cumsum(top)/(np.arange(len(top))+1)*top)/denominator))
            # Analytic expectation for a uniformly random ranking, without
            # random search or model selection. Relevance count includes all
            # legal archive items, not only the top ten.
            expectation=0.
            for rank in range(1,min(10,total)+1):
                pair=good*(good-1)/(total*(total-1)) if total>1 else 0.
                expectation+=(good/total+(rank-1)*pair)/rank
            random_ap.append(expectation/denominator)
    nearest=np.argmin(distance,axis=0)
    if not np.isfinite(distance[nearest,np.arange(len(a))]).all():
        raise RuntimeError("No legal classification dictionary reference")
    predictions=reference["labels"][nearest]
    return {"ap":np.asarray(ap),"random_ranking_expected_ap":np.asarray(random_ap),
            "predicted_labels":predictions,"correct":(predictions==archive["labels"]).astype(float),
            "retrieval_top10":ranks[:,:10],"classification_nearest":nearest,
            "reference_constant_rows":int(qconstant.sum()),"archive_constant_rows":int(aconstant.sum()),
            "queries_without_relevant_archive":missing}


def spectral_prediction(row,fs):
    row=np.asarray(row,np.float64)
    if not np.isfinite(row).all() or np.ptp(row)==0:
        return np.nan,True,0.
    f,p=periodogram(row,fs=fs,window="hann",detrend="constant",nfft=8*len(row),scaling="density")
    mask=(f>=4./60)&(f<=65./60)
    indices=np.flatnonzero(mask)
    if not len(indices) or not np.isfinite(p[mask]).all() or np.sum(p[mask])<=0:
        return np.nan,True,0.
    winner=indices[np.argmax(p[mask])]
    # One native Fourier bin on either side, accounting for 8x zero padding.
    near=indices[np.abs(indices-winner)<=8]
    concentration=float(p[near].sum()/p[indices].sum())
    return float(f[winner]*60.),False,concentration


def peak_prediction(row,fs,parameters):
    row=np.asarray(row,np.float64)
    if not np.isfinite(row).all() or np.ptp(row)==0:
        return np.nan,True
    width=max(1,int(round(parameters["smooth_seconds"]*fs)))
    width=width+1 if width%2==0 else width
    y=savgol_filter(row,width,polyorder=min(2,width-1),mode="interp") if width>=3 else row.copy()
    y=y-y.mean()
    peaks,_=find_peaks(y,distance=max(1,int(math.floor(fs*60/65))),
                       prominence=float(parameters["prominence_sd"])*float(y.std(ddof=0)))
    if len(peaks)<2:
        return np.nan,True
    rate=float(60.*fs/np.mean(np.diff(peaks)))
    return (rate,False) if 4.<=rate<=65. else (np.nan,True)


def rate_predictions(values,fs,consumer,fallback,parameters=None):
    out=[];failed=[]
    for row in values:
        result=spectral_prediction(row,fs) if consumer=="spectral" else peak_prediction(row,fs,parameters)
        value,bad=result[:2]
        out.append(float(fallback) if bad else value);failed.append(bool(bad))
    return np.asarray(out),np.asarray(failed)


def _reference(root,dataset,split):
    name="ECG5000_reference_full_train" if dataset=="ECG5000" and split=="test" else f"{dataset}_train"
    return array_dict(Path(root)/f"prepared/{name}.npz")


def _scoring_allowed(split,preparation,scoring_gate):
    if split!="test":
        return
    if not isinstance(scoring_gate,dict) or not scoring_gate.get("complete") or not scoring_gate.get("test_scoring_authorized"):
        raise RuntimeError("TEST scoring requires completed byte/VAL selection gate")
    digest=hashlib.sha256(json.dumps(preparation,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
    if scoring_gate.get("preparation_sha256")!=digest:
        raise RuntimeError("TEST scoring gate does not bind this preparation")


def load_split(root,dataset,split,preparation,scoring_gate=None):
    _scoring_allowed(split,preparation,scoring_gate)
    root=Path(root)
    if split=="test":
        value=array_dict(root/f"sealed/{dataset}_test_targets.npz")
        value["values"]=np.load(root/f"prepared/{dataset}_test_values.npy",allow_pickle=False)
        return value
    return array_dict(root/f"prepared/{dataset}_{split}.npz")


def _utility(consumer,metric,unit_ids,utility,groups,strata,**details):
    utility=np.asarray(utility,np.float64)
    if not np.isfinite(utility).all():
        raise RuntimeError("Nonfinite scored utility")
    return {"consumer":consumer,"metric":metric,"direction":"higher" if details["higher_is_better"] else "lower",
            "unit_ids":np.asarray(unit_ids).tolist(),"utility":utility.tolist(),
            "group_ids":np.asarray(groups).tolist(),"strata":np.asarray(strata).tolist(),**details}


def evaluate(dataset,reconstructed_values,split,preparation,data_root,scoring_gate=None,raw125=False):
    """Return fixed-order unit utility, all predictions, and score diagnostics.

    Utility is AP/correct for shape tasks and negative absolute bpm error for
    rate tasks.  The caller computes class/patient-macro means and paired CIs.
    ``scoring_gate`` must bind ``preparation_digest(preparation)`` for TEST.
    """
    source=load_split(data_root,dataset,split,preparation,scoring_gate)
    meta=preparation["datasets"][dataset]
    x=np.asarray(reconstructed_values,np.float64)
    if x.ndim==3 and x.shape[1]==1:
        x=x[:,0,:]
    expected_length=8000 if raw125 else meta["length"]
    if x.shape!=(len(source["record_ids"]),expected_length) or not np.isfinite(x).all():
        raise ValueError("Consumer reconstruction shape/finite check failed")
    result={"dataset":dataset,"split":split,"metrics":[],"all_record_ids":source["record_ids"].tolist()}
    if meta["task"]=="shape":
        archive={**source,"values":x}
        reference=_reference(data_root,dataset,split)
        scores=shape_scores(reference,archive)
        result["metrics"]=[
            _utility("shape_map10","mAP@10",reference["record_ids"],scores["ap"],reference["group_ids"],reference["labels"],aggregation="class_macro",higher_is_better=True,
                queries_without_relevant_archive=scores["queries_without_relevant_archive"],
                query_class_counts=counts(reference["labels"]),archive_class_counts=counts(source["labels"]),
                query_classes_without_relevant_archive=sorted(set(reference["labels"].tolist())-set(source["labels"].tolist()))),
            _utility("shape_1nn_ba","balanced_accuracy",source["record_ids"],scores["correct"],source["group_ids"],source["labels"],aggregation="class_macro",higher_is_better=True,
                dictionary_class_counts=counts(reference["labels"]),target_class_counts=counts(source["labels"]))]
        result["predictions"]={k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in scores.items()}
    elif meta["task"]=="rate":
        physical=x if raw125 else x*meta["std"]+meta["mean"]
        fs=125. if raw125 else meta["fs"]
        valid=source["target_valid"]
        suffix="rr" if dataset=="BIDMC" else "frequency"
        predictions={}
        for consumer in ("spectral","peak"):
            pred,failed=rate_predictions(physical,fs,consumer,meta["fallback_bpm"],meta["peak_parameters"])
            error=np.abs(pred[valid]-source["targets"][valid])
            unit=_utility(f"{consumer}_{suffix}_mae","MAE_bpm",source["record_ids"][valid],-error,
                source["group_ids"][valid],np.zeros(valid.sum(),int),
                aggregation="group_macro" if dataset=="BIDMC" else "unit_mean",higher_is_better=False,
                within_2_bpm=(error<=2).tolist(),failed=failed[valid].tolist(),
                total_windows=len(valid),unscorable_windows=int((~valid).sum()),
                all_window_failure_count=int(failed.sum()))
            if "annotator_rates" in source:
                disagreement=np.abs(source["annotator_rates"][:,0]-source["annotator_rates"][:,1])
                unit["annotation_agreement_le2_bpm"]=(disagreement[valid]<=2).tolist()
            result["metrics"].append(unit)
            predictions[consumer]={"values":pred.tolist(),"failed":failed.tolist()}
        result["predictions"]=predictions
    else:
        centers=np.asarray(meta["class_mean_centers"])
        pred=np.argmin(np.abs(x.mean(axis=1)[:,None]-centers[None,:]),axis=1)
        false=np.asarray([spectral_prediction(row,meta["fs"])[2]>meta["period_concentration_threshold"] for row in x])
        result["metrics"]=[
            _utility("amplitude_ba","balanced_accuracy",source["record_ids"],(pred==source["labels"]).astype(float),source["group_ids"],source["labels"],aggregation="class_macro",higher_is_better=True),
            _utility("false_period_rate","false_period_rate",source["record_ids"],-false.astype(float),source["group_ids"],np.zeros(len(x),int),aggregation="unit_mean",higher_is_better=False)]
        result["predictions"]={"labels":pred.tolist(),"false_period":false.tolist()}
    return result


def preparation_digest(preparation):
    return hashlib.sha256(json.dumps(preparation,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def metric_summary(evaluation):
    rows=[]
    for m in evaluation["metrics"]:
        utility=np.asarray(m["utility"])
        groups=m["strata"] if m["aggregation"]=="class_macro" else m["group_ids"]
        value=group_mean(utility,groups)
        score=None if value is None else (value if m["higher_is_better"] else -value)
        rows.append({"consumer":m["consumer"],"metric":m["metric"],"score":score,"units":len(utility),
                     "aggregation":m["aggregation"],"groups":len(set(groups)),
                     **{k:m[k] for k in ("total_windows","unscorable_windows","all_window_failure_count") if k in m}})
    return rows


def materialize_test(preparation,data_root,freeze_token):
    """Create compression-only values and separately sealed labels, no scores.

    Root first freezes preparation/code/protocol and passes that SHA256 as a
    nonempty freeze_token. Reading labels during parsing never selects points.
    The scoring API will not open sealed labels without a separate gate.
    """
    if not re.fullmatch("[0-9a-f]{64}",str(freeze_token)):
        raise RuntimeError("materialize_test needs the actual frozen protocol SHA256")
    root=Path(data_root)
    receipt_path=root/"preparation/TEST_MATERIALIZED.json"
    if receipt_path.exists():
        receipt=read_json(receipt_path)
        if receipt["freeze_token"]!=freeze_token or receipt["preparation_digest"]!=preparation_digest(preparation):
            raise RuntimeError("Existing TEST materialization binding differs")
        for entries in receipt["datasets"].values():
            for art in entries.values():
                if sha(root/art["path"])!=art["sha256"]:
                    raise RuntimeError("TEST materialized artifact changed")
        return receipt
    manifest=read_json(root/"preparation/BIDMC_PATIENT_SPLIT.json")
    checksums=official_bidmc_checksums(root)
    entries={}
    for dataset in DATASETS:
        meta=preparation["datasets"][dataset]
        if dataset=="ECG5000":
            values,labels=_ecg_array(root/meta["source"]["path"],"TEST")
            ids=[f"ECG5000_official_test_{i:04d}" for i in range(len(values))]
            pack=_pack(values,ids,["ECG5000_single_patient"]*len(values),labels=labels)
        elif dataset=="BIDMC":
            lookup={r["record"]:r["patient_id"] for r in manifest["records"]}
            pack,raw125=_bidmc_arrays(root,manifest["split_records"]["test"],lookup,checksums)
            np.save(root/"prepared/BIDMC_test_raw125.npy",raw125,allow_pickle=False)
            pack["values"]=((pack["values"].astype(np.float64)-meta["mean"])/meta["std"]).astype(np.float32)
        else:
            pack=synthetic(dataset,"test")
        values=pack.pop("values")
        valuepath=root/f"prepared/{dataset}_test_values.npy"
        labelpath=root/f"sealed/{dataset}_test_targets.npz"
        np.save(valuepath,values,allow_pickle=False)
        save_npz(labelpath,**pack)
        entries[dataset]={"values":artifact(valuepath,root),"sealed_targets":artifact(labelpath,root)}
        if dataset=="BIDMC":
            entries[dataset]["raw125"]=artifact(root/"prepared/BIDMC_test_raw125.npy",root)
    receipt={"complete":True,"freeze_token":freeze_token,"preparation_digest":preparation_digest(preparation),
             "datasets":entries,"test_task_scores_computed":False}
    write_json(receipt_path,receipt,immutable=True)
    return receipt


def structure_diagnostics(values,fs,max_lag):
    x=np.asarray(values,np.float64)
    conventional=[];sliced=[];period=[];concentration=[]
    for row in x:
        centered=row-row.mean();energy=float(centered@centered)
        conventional.append([float(centered[:-k]@centered[k:]/energy) if energy>0 else 0. for k in range(1,max_lag+1)])
        corr=[]
        for k in range(1,max_lag+1):
            left,right=row[:-k],row[k:]
            left=left-left.mean();right=right-right.mean()
            denom=np.linalg.norm(left)*np.linalg.norm(right)
            corr.append(float(left@right/denom) if denom>1e-15 else 0.)
        sliced.append(corr)
        f,p=periodogram(row,fs=fs or 1.,window="hann",detrend="constant")
        p=p[1:];f=f[1:]
        if p.sum()>0:
            winner=int(np.argmax(p)); strength=float(p[max(0,winner-1):winner+2].sum()/p.sum())
            period.append(float(1./f[winner]))
        else:
            strength=0.;period.append(np.nan)
        concentration.append(strength)
    c=np.asarray(concentration)
    return {"std":x.std(axis=1,ddof=0),"traditional_acf":np.asarray(conventional),
            "slice_pearson":np.asarray(sliced),"spectral_period_seconds":np.asarray(period),
            "spectral_concentration":c}, {"constant_rows":int(np.sum(x.std(axis=1)==0)),
            "std_quantiles":np.quantile(x.std(axis=1),[0,.1,.5,.9,1]).tolist(),
            "std_train_tertiles":np.quantile(x.std(axis=1),[1/3,2/3]).tolist(),
            "spectral_concentration_train_tertiles":np.quantile(c,[1/3,2/3]).tolist(),
            "acf_absolute_max_train_tertiles":np.quantile(np.max(np.abs(conventional),axis=1),[1/3,2/3]).tolist(),
            "period_diagnostic_fs":fs or 1.,"period_units_note":"seconds for declared sampling rate; ECG period is in samples, not physical seconds"}


def shape_train_margins(source):
    x,_=normalize_shape(source["values"])
    d=np.maximum(0.,np.sum(x*x,axis=1)[:,None]+np.sum(x*x,axis=1)[None,:]-2*x@x.T)
    np.fill_diagonal(d,np.inf)
    sorted_d=np.sort(d,axis=1)
    same=source["labels"][:,None]==source["labels"][None,:]
    intra=np.min(np.where(same,d,np.inf),axis=1)
    other=np.min(np.where(~same,d,np.inf),axis=1)
    margin=other-intra
    valid=np.isfinite(margin)
    return {"nearest_second_distance_gap":sorted_d[:,1]-sorted_d[:,0],
            "nearest_other_minus_same_distance":margin,"class_margin_defined":valid}, {
            "class_margin_defined_records":int(valid.sum()),"class_margin_undefined_records":int((~valid).sum()),
            "nearest_second_margin_train_tertiles":np.quantile(sorted_d[:,1]-sorted_d[:,0],[1/3,2/3]).tolist(),
            "class_margin_train_tertiles":np.quantile(margin[valid],[1/3,2/3]).tolist() if valid.any() else None}


def train_perturbations(source,seed):
    x=source["values"].astype(np.float64)
    rng=np.random.default_rng(seed)
    gain=rng.uniform(.5,1.5,len(x));scale=float(x.std(ddof=0))
    offset=rng.uniform(-.5,.5,len(x))*scale
    affine=(x*gain[:,None]+offset[:,None]).astype(np.float32)
    shuffled=np.asarray([row[rng.permutation(x.shape[1])] for row in x],np.float32)
    centered=x-x.mean(axis=1,keepdims=True)
    spectrum=np.fft.rfft(centered,axis=1)
    phase=rng.uniform(-np.pi,np.pi,spectrum.shape)
    replaced=np.abs(spectrum)*np.exp(1j*phase)
    replaced[:,0]=spectrum[:,0].real
    if x.shape[1]%2==0:
        replaced[:,-1]=np.abs(spectrum[:,-1])*rng.choice([-1,1],len(x))
    phase_rows=(np.fft.irfft(replaced,n=x.shape[1],axis=1)+x.mean(axis=1,keepdims=True)).astype(np.float32)
    return {"positive_affine":affine,"phase_replacement":phase_rows,"time_shuffle":shuffled}


def structure_groups(dataset,split,consumer,preparation,data_root,scoring_gate=None):
    """Raw-only descriptors aligned to consumer units, never select samples.

    Query retrieval is grouped by Raw TRAIN query structure, not by the
    compressed gallery.  Thresholds were fixed on development TRAIN inputs.
    Whole-file CR must not be relabelled as the compression ratio of a group.
    """
    _scoring_allowed(split,preparation,scoring_gate)
    meta=preparation["datasets"][dataset]
    if consumer=="shape_map10":
        source=_reference(data_root,dataset,split)
        population="Raw_TRAIN_queries"
        mask=np.ones(len(source["values"]),bool)
    else:
        source=load_split(data_root,dataset,split,preparation,scoring_gate)
        population=f"{split.upper()}_records"
        # Preserve structurally grouped but unscorable reference windows.
        # Reporting aligns the scored utility subset separately.
        mask=np.ones(len(source["values"]),bool)
    physical=source["values"].astype(np.float64)*meta["std"]+meta["mean"]
    arrays,_=structure_diagnostics(physical,meta["fs"],max(meta["L_values"]))
    features={"std":arrays["std"],"spectral_concentration":arrays["spectral_concentration"],
              "acf_absolute_max":np.max(np.abs(arrays["traditional_acf"]),axis=1)}
    if meta["task"]=="shape":
        dictionary=_reference(data_root,dataset,split)
        q,_=normalize_shape(source["values"]); ref,_=normalize_shape(dictionary["values"])
        distance=np.maximum(0.,np.sum(q*q,axis=1)[:,None]+np.sum(ref*ref,axis=1)[None,:]-2*q@ref.T)
        distance[source["record_ids"][:,None]==dictionary["record_ids"][None,:]]=np.inf
        ordered=np.sort(distance,axis=1)
        margin=ordered[:,1]-ordered[:,0]
        features["nearest_second_margin"]=margin
    names={"std":"std_train_tertiles","spectral_concentration":"spectral_concentration_train_tertiles",
           "acf_absolute_max":"acf_absolute_max_train_tertiles","nearest_second_margin":"nearest_second_margin_train_tertiles"}
    receipt=preparation["artifacts"][f"{dataset}_train_structure"]
    descriptors=[]
    for name,values in features.items():
        selected=np.asarray(values)[mask]
        descriptors.append({"dataset":dataset,"consumer":consumer,"feature":name,
            "unit_ids":source["record_ids"][mask].tolist(),
            "values":[float(v) if np.isfinite(v) else None for v in selected],
            "thresholds":meta["train_structure"][names[name]],"threshold_source":"Raw_TRAIN",
            "threshold_artifact_sha256":receipt["sha256"],"population":population,
            "diagnostic_lag_max":max(meta["L_values"]),
            "acf_definition":"traditional globally centered ACF with full-window energy denominator; grouping diagnostic only",
            "interpretation":"conditional task score with unchanged complete-file CR; no subgroup compression or adaptive selection"})
    return descriptors


def prepare_training(data_root,out_dir):
    generator_start=sha(__file__)
    if generator_start!=MODULE_SOURCE_SHA256:
        raise RuntimeError("Data producer file changed after module import; restart preparation")
    root=Path(data_root);out=Path(out_dir)
    root.mkdir(parents=True,exist_ok=True);(root/"prepared").mkdir(exist_ok=True)
    manifest,checksums=prepare_patient_manifest(root)
    datasets={"ECG5000":prepare_ecg(root),"BIDMC":prepare_bidmc(root,manifest,checksums)}
    datasets.update(prepare_synthetic(root))
    for dataset,meta in datasets.items():
        meta["splits"]={}
        for split in ("train","val","test"):
            valuepath=root/f"prepared/{dataset}_{split}_values.npy"
            labelpath=root/f"sealed/{dataset}_test_targets.npz" if split=="test" else root/f"prepared/{dataset}_{split}_targets.npz"
            entry={"values_path":valuepath.relative_to(root).as_posix(),
                   "labels_path":labelpath.relative_to(root).as_posix(),
                   "n_windows":meta["n_"+split],"length":meta["length"],
                   "sealed":split=="test"}
            if split!="test":
                packed=array_dict(root/f"prepared/{dataset}_{split}.npz")
                np.save(valuepath,packed.pop("values"),allow_pickle=False)
                # physical5 is not a label; keep it only in combined Raw input.
                packed.pop("physical5",None)
                save_npz(labelpath,**packed)
                entry.update(values_sha256=sha(valuepath),labels_sha256=sha(labelpath))
            meta["splits"][split]=entry
    preparation={"schema":"jointzip.ra.data-consumers.v1","datasets":datasets,
        "generator_sha256":generator_start,"generator_start_sha256":generator_start,
        "generator_file":"experiments/vldb/ra_task_dependence_20261110/data_consumers.py",
        "synthetic_policy":SYNTHETIC_POLICY,"seed":SEED,
        "runtime":{"python":platform.python_version(),"numpy":np.__version__,"scipy":scipy.__version__},
        "official_sources":{"ecg_description":"https://www.timeseriesclassification.com/description.php?Dataset=ECG5000",
            "bidmc_description":"https://physionet.org/content/bidmc/1.0.0/",
            "bidmc_sha256":artifact(root/"raw/BIDMC/SHA256SUMS.txt",root)},
        "test_task_scores_computed":False,"test_waveforms_parsed":False,
        "test_raw_files_downloaded_without_scoring":True,
        "data_root_note":"all paths relative to caller data_root; absolute location not scientific identity"}
    prechecks={};artifacts={}
    for dataset,meta in datasets.items():
        prechecks[dataset]={}
        for split in ("train","val"):
            source=array_dict(root/f"prepared/{dataset}_{split}.npz")
            evaluation=evaluate(dataset,source["values"],split,preparation,root)
            scorepath=root/f"preparation/{dataset}_{split}_raw_consumers.json"
            write_json(scorepath,evaluation)
            prechecks[dataset][split]=metric_summary(evaluation)
            artifacts[f"{dataset}_{split}"]=artifact(root/f"prepared/{dataset}_{split}.npz",root)
            artifacts[f"{dataset}_{split}_raw_scores"]=artifact(scorepath,root)
            if dataset=="BIDMC":
                raw125=np.load(root/f"prepared/BIDMC_{split}_raw125.npy",allow_pickle=False)
                baseline=evaluate(dataset,raw125,split,preparation,root,raw125=True)
                write_json(root/f"preparation/BIDMC_{split}_raw125_consumers.json",baseline)
                prechecks[dataset][split+"_raw125"]=metric_summary(baseline)
        train=array_dict(root/f"prepared/{dataset}_train.npz")
        values=train["values"].astype(np.float64)*meta["std"]+meta["mean"]
        diagnostic,small=structure_diagnostics(values,meta["fs"],max(meta["L_values"]))
        if meta["task"]=="shape":
            margin,margin_summary=shape_train_margins(train)
            diagnostic.update(margin);small.update(margin_summary)
        save_npz(root/f"preparation/{dataset}_train_structure.npz",**diagnostic)
        artifacts[f"{dataset}_train_structure"]=artifact(root/f"preparation/{dataset}_train_structure.npz",root)
        meta["train_structure"]=small
        meta["inverse_metadata_hex"]=struct.pack("<dd",meta["mean"],meta["std"]).hex()
        meta["inverse_metadata_hex_note"]="audit encoding only; actual JZF1 mean/std JSON bytes are counted by the compressor"
        if dataset=="BIDMC":
            source=array_dict(root/"prepared/BIDMC_val.npz");valid=source["target_valid"]
            constant=group_mean(np.abs(meta["fallback_bpm"]-source["targets"][valid]),source["group_ids"][valid])
            meta["val_constant_median_mae"]=constant
            meta["weak_consumers"]={r["consumer"]:r["score"]>=constant for r in prechecks[dataset]["val"]}
        elif meta["task"]=="shape":
            source=array_dict(root/f"prepared/{dataset}_val.npz")
            classes=np.unique(source["labels"])
            meta["val_majority_accuracy"]=max(counts(source["labels"]).values())/len(source["labels"])
            meta["val_balanced_accuracy_chance"]=1/len(classes)
            raw_eval=read_json(root/f"preparation/{dataset}_val_raw_consumers.json")
            query=_reference(root,dataset,"val")
            random_map=group_mean(raw_eval["predictions"]["random_ranking_expected_ap"],query["labels"])
            meta["val_random_ranking_expected_map10"]=random_map
            meta["weak_consumers"]={"shape_1nn_ba":prechecks[dataset]["val"][1]["score"]<=1/len(classes),
                                    "shape_map10":prechecks[dataset]["val"][0]["score"]<=random_map}
        elif meta["task"]=="rate":
            source=array_dict(root/f"prepared/{dataset}_val.npz")
            constant=float(np.abs(meta["fallback_bpm"]-source["targets"]).mean())
            meta["val_constant_median_mae"]=constant
            meta["weak_consumers"]={r["consumer"]:r["score"]>=constant for r in prechecks[dataset]["val"]}
        else:
            meta["val_balanced_accuracy_chance"]=.5
            meta["weak_consumers"]={"amplitude_ba":prechecks[dataset]["val"][0]["score"]<=.5}
        perturb={}
        for name,perturbed in train_perturbations(train,SEED+DATASETS.index(dataset)).items():
            perturb[name]=metric_summary(evaluate(dataset,perturbed,"train",preparation,root))
        meta["train_consumer_sensitivity"]=perturb
    # Bind Raw reference dictionaries, all canonical prepared arrays and source
    # files. Source manifests include unopened TEST bytes by hash, not scores.
    artifacts["ECG5000_reference_full_train"]=artifact(root/"prepared/ECG5000_reference_full_train.npz",root)
    for path in sorted((root/"annotation_audit").glob("*.json")):
        audit=read_json(path)
        # At preparation time only TRAIN/VAL annotations may have been parsed.
        record=int(path.stem.split("_")[1])
        if record in manifest["split_records"]["test"]:
            raise RuntimeError("TEST annotations had already been parsed before preparation freeze")
        artifacts["annotation_audit_"+path.stem]=artifact(path,root)
    preparation["annotation_normalization_summary"]={}
    for split in ("train","val"):
        records=[]
        for record in manifest["split_records"][split]:
            audit=read_json(root/f"annotation_audit/bidmc_{record:02d}.json")
            if any(a["duplicate_events_removed"] or a["negative_adjacent_steps"] for a in audit["annotators"]):
                records.append({"record":record,"annotators":[{k:a[k] for k in ("original_event_count","normalized_event_count","duplicate_events_removed","negative_adjacent_steps","zero_adjacent_steps","normalized_samples_int64_le_sha256")} for a in audit["annotators"]]})
        preparation["annotation_normalization_summary"][split]=records
    preparation["artifacts"]=artifacts
    preparation["raw_train_val_prechecks"]=prechecks
    source_files=[artifact(p,root) for p in sorted((root/"raw").rglob("*")) if p.is_file()]
    preparation["raw_source_files"]=source_files
    generator_end=sha(__file__)
    if generator_end!=generator_start:
        raise RuntimeError("Data producer changed during preparation; outputs are not freezeable")
    preparation["generator_end_sha256"]=generator_end
    preparation["generator_unchanged_during_preparation"]=True
    write_json(root/"preparation/PREPARATION.json",preparation)
    write_json(root/"PREPARATION.json",preparation)
    write_json(out/"PREPARATION.json",preparation)
    return preparation


def self_test():
    """Small deterministic consumer fixtures, not real TEST evaluations."""
    row=np.sin(2*np.pi*np.arange(320)/5*.25)
    pred,bad,_=spectral_prediction(row,5.)
    assert not bad and abs(pred-15)<.1
    p,b=peak_prediction(row,5.,{"smooth_seconds":.6,"prominence_sd":.25})
    assert not b and abs(p-15)<.1
    z,c=normalize_shape(np.array([[1.,1.,1.],[1.,2.,3.]]))
    assert c.tolist()==[True,False] and np.all(z[0]==0) and abs(np.mean(z[1]**2)-1)<1e-12
    a=_pack([[1,2,3],[3,2,1]],["a","b"],["g","g"],labels=np.array([0,1]))
    q=_pack([[2,4,6],[6,4,2]],["c","d"],["g","g"],labels=np.array([0,1]))
    scores=shape_scores(q,a)
    assert np.all(scores["correct"]==1) and np.all(scores["ap"]==1)
    for family in ("SynthShape","SynthFrequency","SynthIID"):
        train=synthetic(family,"train"); val=synthetic(family,"val")
        assert train["values"].shape==(256,512) and val["values"].shape==(128,512)
        assert not set(train["record_ids"])&set(val["record_ids"])
    try:
        _scoring_allowed("test",{},None)
        raise AssertionError("Missing gate accepted")
    except RuntimeError:
        pass
    return {"passed":True,"synthetic_only":True,"test_task_scores_computed":False}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data-root",required=True)
    p.add_argument("--out-dir",required=True)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--prepare",action="store_true")
    args=p.parse_args()
    if args.self_test:
        result=self_test();write_json(Path(args.out_dir)/"CONSUMER_SELF_TEST.json",result);print(json.dumps(result),flush=True)
    if args.prepare:
        result=prepare_training(args.data_root,args.out_dir)
        print(json.dumps({"prepared":True,"datasets":{k:{f:v[f] for f in ("n_train","n_val","n_test","length","L_values")} for k,v in result["datasets"].items()},"test_scores":False}),flush=True)


if __name__=="__main__":
    main()
