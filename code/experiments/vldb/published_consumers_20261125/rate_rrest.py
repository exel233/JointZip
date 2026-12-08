"""Reproduce the published RRest EF7 (Welch) rate readout on BIDMC archives.

The paper and pinned author code are recorded in rate_protocol.json. The
input is the archived respiratory waveform. The ECG/PPG extraction and fusion
stages from Charlton et al. are outside this experiment. Run from any path.
"""

import csv
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy import signal


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments/vldb/structured_consumers_20261124"))
import compare_results
from temporal import DATA, INDEX, group_weights, stored_path


TASK = "rrest_ef7_welch"
DATASET = "RespirationExternal"
OUT = ROOT / "docs/vldb/published_consumers_20261125"
OLD = ROOT / "docs/vldb/structured_consumers_20261124"
AUTHOR = ("https://github.com/peterhcharlton/RRest/blob/"
          "f5022e7029c5b6d6b8159b665dccc2c8f267976e/RRest_v2.0/Algorithms/")


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_verified(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Hash mismatch: {path}")
    return data


def estimate(windows, fallback, fs):
    if fs != 5:
        raise ValueError("This reproduction uses respiratory input already sampled at 5 Hz")
    values = np.asarray(windows, dtype=np.float64).reshape(-1, 320)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite respiratory waveform")
    rows = signal.detrend(values, type="linear", axis=1)
    length = 2 ** int(np.ceil(np.log2(12 * fs)))
    taper = np.hamming(length)
    bins, power = signal.welch(rows, fs, window=taper, nperseg=length,
                               noverlap=length // 2, nfft=256, detrend=False)
    # MATLAB's pwelch uses half-overlapping Hamming windows and at least
    # 256 FFT points. Independently compute the same Welch spectrum and
    # compare all bins to catch a window, FFT size or normalization change.
    frames = np.lib.stride_tricks.sliding_window_view(rows, length, axis=1)[:, ::length//2]
    reference = np.mean(abs(np.fft.rfft(frames*taper, n=256, axis=2))**2, axis=1)
    reference /= fs * np.sum(taper**2)
    reference[:, 1:-1] *= 2
    if not np.allclose(reference, power, rtol=2e-12, atol=1e-22):
        raise ValueError("Independent Welch spectrum disagrees")
    peaks = np.zeros_like(power, dtype=bool)
    peaks[:, 1:-1] = (power[:, 1:-1] > power[:, :-2]) & (power[:, 1:-1] > power[:, 2:])
    peaks &= (bins * 60 > 4) & (bins * 60 < 60)
    missing = (np.ptp(values, axis=1) == 0) | ~peaks.any(axis=1)
    estimates = 60 * bins[np.argmax(np.where(peaks, power, -np.inf), axis=1)]
    estimates[missing] = fallback
    return estimates, missing


def entries():
    rows = []
    for r in compare_results.read_csv(INDEX):
        if r["dataset"] == DATASET and r["primary"] == r["expanded_pool_member"] == "True":
            rows.append((r, stored_path(r["reconstruction_path"]), r["reconstruction_sha256"],
                         stored_path(r["stream_path"]), "frontier"))
    for dirname, filename in [("no_e_temporal", "no_e_temporal_scores.csv"), ("ra_pilot", "scores.csv")]:
        for r in compare_results.read_csv(OLD/dirname/filename):
            if r["dataset"] == DATASET:
                rows.append((r, OLD/dirname/r["decoded_relpath"], r["decoded_sha256"],
                             OLD/dirname/r["stream_relpath"], "ablation"))
    return rows


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    meta = json.loads((DATA/"PREPARATION.json").read_text(encoding="utf-8"))["datasets"][DATASET]
    val = meta["splits"]["val"]
    raw = np.load(DATA/val["values_path"], allow_pickle=False)
    with np.load(DATA/val["targets_path"], allow_pickle=False) as archive:
        record_ids, group_ids, targets, valid = [archive[k] for k in (
            "record_ids", "group_ids", "targets", "target_valid")]
    assert raw.shape == (63, 320) and valid.all() and len(np.unique(group_ids)) == 8
    weights = group_weights(group_ids, valid)
    protocol = dict(task=TASK, original_paper="https://doi.org/10.1088/0967-3334/37/4/610",
                    estimator_table="Table 2, EF7", source=[AUTHOR+"estimate_rr/WCH.m",
                    AUTHOR+"estimate_rr/find_spectral_peak.m", AUTHOR+"setup_universal_params.m"],
                    implementation="Python/SciPy reimplementation of the published spectral readout.",
                    scope="Direct BIDMC impedance respiration at the author's target 5 Hz. "
                    "No resampling or ECG/PPG surrogate extraction. One original study file "
                    "window (64 s) per estimate; the article's comparison used 32 s. WeakPeriod "
                    "is 2.5 Hz and excluded. One prespecified estimator, no score-based tuning.",
                    parameters="Single linear detrend, symmetric Hamming length 64, overlap 32, "
                    "256 point FFT, one-sided Welch power. Maximum-power strict local peak "
                    "strictly inside (4,60) breaths/min, ties at lowest frequency.",
                    missing_output="Constant window or no spectral peak is flagged. For whole-panel "
                    "MAE use the evaluation manifest's fixed fallback rate. Also give valid-only "
                    "MAE, valid coverage and raw agreement without credit for two abstentions.",
                    units="breaths/min", fs_hz=meta["fs"], length=meta["length"],
                    fallback_bpm=meta["fallback_bpm"], scipy=scipy.__version__, numpy=np.__version__,
                    index_sha256=hashlib.sha256(INDEX.read_bytes()).hexdigest(),
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (OUT/"rate_protocol.json").write_text(json.dumps(protocol, indent=2)+"\n", encoding="utf-8")
    original, raw_missing = estimate(raw, meta["fallback_bpm"], meta["fs"])
    raw_mae = float(weights @ abs(original-targets))
    cache, results, predictions, abstentions = {}, [], [], []
    for r, decoded_path, digest, stream_path, panel in entries():
        stored = read_verified(stream_path, r["stream_sha256"])
        if len(stored) != int(r["full_bytes"]):
            raise ValueError("Complete file size differs")
        decoded = read_verified(decoded_path, digest)
        if digest not in cache:
            array = np.load(io.BytesIO(decoded), allow_pickle=False)
            if array.shape not in ((63, 320), (63, 1, 320)):
                raise ValueError(f"Unexpected BIDMC archive shape {array.shape}")
            cache[digest] = estimate(array, meta["fallback_bpm"], meta["fs"])
        prediction, missing = cache[digest]
        agree = (prediction == original) & ~missing & ~raw_missing
        if r["family"] == "lossless" and not np.array_equal(prediction, original):
            raise ValueError("Lossless rate mismatch")
        errors = abs(prediction - targets)
        # Conditional MAE uses the same group-first convention on remaining valid windows.
        valid_mae = float(group_weights(group_ids, ~missing) @ errors) if not missing.all() else None
        result = {k:r[k] for k in ("dataset","backend","condition_id","family","epsilon","rho","tau",
                                   "full_bytes","stream_sha256")}
        result.update(panel=panel, reconstruction_sha256=digest, task=TASK, metric="mae_bpm",
                      higher_is_better=False, score=float(weights @ errors), raw_score=raw_mae,
                      raw_agreement_count=int(agree.sum()), raw_agreement_weighted=float(weights @ agree),
                      n_records=len(targets), no_estimate_count=int(missing.sum()),
                      valid_only_mae=valid_mae, raw_no_estimate_count=int(raw_missing.sum()))
        results.append(result)
        predictions.append(prediction)
        abstentions.append(missing)
    for tag in ("frontier", "ablation"):
        write_rows(OUT/("rate_scores.csv" if tag == "frontier" else "rate_ablation.csv"),
                   [r for r in results if r["panel"] == tag])
    np.savez_compressed(OUT/"rate_predictions.npz", ids=[r["condition_id"] for r in results],
                        record_ids=record_ids, group_ids=group_ids, targets=targets, group_weights=weights,
                        prediction=predictions, no_estimate=abstentions, raw_prediction=original,
                        raw_no_estimate=raw_missing)
    metadata, pools = compare_results.load_metadata()
    panels = compare_results.load_panels([OUT/"rate_scores.csv"], metadata, pools)
    assert len(panels)==2 and len(results)==578
    tables = compare_results.analyze(panels)
    for name in ("panel_summary", "quality_targets", "budget_pairs"):
        write_rows(OUT/("rate_"+name+".csv"), [r for r in tables[name] if r["pool"]=="expanded"])
    print(f"Raw MAE {raw_mae:.8f}, abstentions {raw_missing.sum()}; verified {len(results)} archives")


if __name__ == "__main__":
    main()
