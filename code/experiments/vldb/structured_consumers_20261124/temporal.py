"""Score the fixed multiscale rhythm-rate consumer on existing complete files.

The same consumer and weights apply to BIDMC and WeakPeriod. Parameters were
recorded before scoring the compressed candidates. No training or calibration
uses a reconstructed window. The numerical references come from the frozen
evaluation manifest, which also supplies the previously fixed fallback rate.
"""

import argparse
import csv
import hashlib
import io
import json
import re
from pathlib import Path
from experiments.vldb.era_joint_search_20261117.paths import ARCHIVE_ROOT

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
INDEX = ROOT / "docs/vldb/era_same_file_reanalysis_20261119_v2_artifacts/main_existing_files_candidates_5828.csv"
OUTPUT = ROOT / "docs/vldb/structured_consumers_20261124"
DATA = ARCHIVE_ROOT / "data"
DATASETS = ("RespirationExternal", "WeakPeriod")
BACKENDS = ("sz3", "zfp")
TASK = "multiscale_rhythm_rate"
RATES = np.arange(4.0, 65.0 + 0.125, 0.25)
WEIGHTS = (0.40, 0.35, 0.25)


def stored_path(location):
    if location.startswith("./results/"):
        return ARCHIVE_ROOT / location
    p = Path(location)
    if p.is_file():
        return p
    windows = re.match(r"^/mnt/([a-z])/(.*)$", location)
    if windows:
        p = Path(windows[1].upper() + ":/") / windows[2]
    return p


def unit_power(rows, fs):
    """Relative Hann power on the fixed rate grid, independently per window."""
    centered = rows - rows.mean(axis=-1, keepdims=True)
    taper = np.hanning(rows.shape[-1] + 1)[:-1]
    nfft = int(round(60 * fs / 0.25))
    bins = np.rint(RATES * nfft / (60 * fs)).astype(int)
    if not np.allclose(bins * fs * 60 / nfft, RATES):
        raise ValueError("Sampling rate does not represent every requested rate bin")
    power = np.abs(np.fft.rfft(centered * taper, n=nfft, axis=-1)[..., bins]) ** 2
    maximum = power.max(axis=-1, keepdims=True)
    return np.divide(power, maximum, out=np.zeros_like(power), where=maximum > 0)


def repetition_strength(rows, fs):
    """Cumulative-mean-normalized mean square difference at a candidate period."""
    n = rows.shape[-1]
    periods = 60 * fs / RATES
    last_lag = int(np.ceil(periods.max()))
    if last_lag >= n or periods.min() < 1:
        raise ValueError("Candidate periods are outside the observation window")
    lags = np.arange(1, last_lag + 1)
    nfft = 1 << (2 * n - 2).bit_length()
    spectrum = np.fft.rfft(rows, n=nfft, axis=-1)
    products = np.fft.irfft(spectrum * spectrum.conj(), n=nfft, axis=-1)[:, lags]
    squares = np.pad(np.cumsum(rows**2, axis=-1), ((0, 0), (1, 0)))
    sum_diff_sq = squares[:, n - lags] + squares[:, -1:] - squares[:, lags] - 2 * products
    differences = np.maximum(sum_diff_sq, 0) / (n - lags)
    cumulative = np.cumsum(differences, axis=-1)
    relative = np.divide(lags * differences, cumulative, out=np.ones_like(differences),
                         where=cumulative > 0)
    strength = 1 - np.clip(relative, 0, 1)
    # Index zero stores lag 1. Adding a final zero-weight neighbor at an
    # integer maximum period would index past the last estimated lag.
    left = np.floor(periods).astype(int) - 1
    right = np.minimum(left + 1, last_lag - 1)
    fraction = periods - np.floor(periods)
    return strength[:, left] * (1 - fraction) + strength[:, right] * fraction


def estimate(windows, fs, fallback):
    rows = np.asarray(windows, dtype=np.float64)
    if rows.ndim == 3 and rows.shape[1] == 1:
        rows = rows[:, 0]
    if rows.ndim != 2 or not np.isfinite(rows).all():
        raise ValueError("The rate consumer requires finite scalar windows")
    lower, upper = np.quantile(rows, (0.02, 0.98), axis=1, keepdims=True)
    clipped = np.clip(rows, lower, upper)
    clipped -= clipped.mean(axis=1, keepdims=True)
    scale = np.max(np.abs(clipped), axis=1, keepdims=True)
    active = (upper[:, 0] > lower[:, 0]) & (scale[:, 0] > 0)
    stable = np.divide(clipped, scale, out=np.zeros_like(clipped), where=scale > 0)
    whole = unit_power(stable, fs)
    length = rows.shape[1] // 2
    segments = [stable[:, s:s+length] for s in (0, length // 2, rows.shape[1] - length)]
    local = np.median(unit_power(np.stack(segments, axis=1), fs), axis=1)
    score = WEIGHTS[0]*whole + WEIGHTS[1]*local + WEIGHTS[2]*repetition_strength(stable, fs)
    prediction = RATES[np.argmax(score, axis=1)]
    prediction[~active] = fallback
    return prediction, ~active


def group_weights(groups, valid):
    unique = np.unique(groups[valid])
    if not len(unique):
        raise ValueError("No valid independent group")
    weights = np.zeros(len(groups))
    for group in unique:
        members = valid & (groups == group)
        weights[members] = 1.0 / (len(unique) * members.sum())
    return weights


def score_dataset(dataset, meta, index, config, scores):
    split = meta["splits"]["val"]
    fs, fallback = meta["fs"], meta["fallback_bpm"]
    raw = np.load(config.data / split["values_path"], allow_pickle=False)
    with np.load(config.data / split["targets_path"], allow_pickle=False) as archive:
        targets = archive["targets"].copy()
        groups = archive["group_ids"].copy()
        ids = archive["record_ids"].copy()
        valid = archive["target_valid"].copy() & np.isfinite(targets)
    if raw.shape != (len(ids), meta["length"]):
        raise ValueError(f"{dataset} input/target mismatch")
    raw_predictions, raw_fallback = estimate(raw, fs, fallback)
    weights = group_weights(groups, valid)
    valid_weights = weights[valid]
    raw_errors = np.abs(raw_predictions[valid] - targets[valid])
    raw_mae = float(valid_weights @ raw_errors)
    raw_within_two = float(valid_weights @ (raw_errors <= 2))
    summary = dict(n_records=len(ids), n_valid=int(valid.sum()), n_groups=len(np.unique(groups[valid])),
                   fallback_bpm=fallback, raw_fallback_count=int(raw_fallback[valid].sum()),
                   raw_mae=raw_mae, raw_within_two_bpm=raw_within_two, backends={})
    cache = {}
    names, all_predictions, all_fallbacks = [], [], []
    for backend in BACKENDS:
        panel = [r for r in index if r["dataset"] == dataset and r["backend"] == backend]
        if len(panel) != 280 or len({r["condition_id"] for r in panel}) != 280:
            raise ValueError(f"Expected 280 unique candidates for {dataset}/{backend}")
        if sum(r["e_pool_member"] == "True" for r in panel) != 145:
            raise ValueError(f"Incomplete E sweep in {dataset}/{backend}")
        for r in panel:
            content = stored_path(r["reconstruction_path"]).read_bytes()
            digest = hashlib.sha256(content).hexdigest()
            if digest != r["reconstruction_sha256"]:
                raise ValueError(f"Decoded content differs for {r['condition_id']}")
            if digest not in cache:
                decoded = np.load(io.BytesIO(content), allow_pickle=False)
                if decoded.reshape(-1, raw.shape[1]).shape != raw.shape:
                    raise ValueError(f"Unexpected reconstruction shape: {decoded.shape}")
                cache[digest] = estimate(decoded, fs, fallback)
            predicted, failed = cache[digest]
            if r["family"] == "lossless" and not np.array_equal(predicted, raw_predictions):
                raise ValueError("Lossless input does not reproduce raw task outputs")
            errors = np.abs(predicted[valid] - targets[valid])
            agreement = float(valid_weights @ (predicted[valid] == raw_predictions[valid]))
            output_change = float(valid_weights @ np.abs(predicted[valid] - raw_predictions[valid]))
            scores.append(dict(dataset=dataset, backend=backend, condition_id=r["condition_id"],
                               task=TASK, metric="mae_bpm", higher_is_better=False,
                               score=float(valid_weights @ errors), raw_score=raw_mae,
                               within_two_bpm=float(valid_weights @ (errors <= 2)),
                               raw_within_two_bpm=raw_within_two, agreement=agreement,
                               output_mae_bpm=output_change, n_evaluable=int(valid.sum()),
                               fallback_windows=int(failed[valid].sum())))
            names.append(r["condition_id"])
            all_predictions.append(predicted)
            all_fallbacks.append(failed)
        summary["backends"][backend] = len(panel)
    artifact = config.output / ("temporal_predictions_" + dataset + ".npz")
    np.savez_compressed(artifact, condition_ids=np.array(names), record_ids=ids, group_ids=groups,
                        target=targets, target_valid=valid, group_weight=weights,
                        raw_prediction=raw_predictions, prediction=np.array(all_predictions),
                        raw_fallback=raw_fallback, fallback=np.array(all_fallbacks))
    summary["unique_decoded_content"] = len(cache)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--index", type=Path, default=INDEX)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    config = parser.parse_args()
    meta = json.loads((config.data / "PREPARATION.json").read_text(encoding="utf-8"))
    with config.index.open(encoding="utf-8-sig", newline="") as stream:
        index = [r for r in csv.DictReader(stream)
                 if r["primary"] == "True" and r["expanded_pool_member"] == "True"]
    config.output.mkdir(parents=True, exist_ok=True)
    scores, summaries = [], {}
    for dataset in DATASETS:
        summaries[dataset] = score_dataset(dataset, meta["datasets"][dataset], index, config, scores)
    with (config.output / "temporal_scores.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=scores[0].keys())
        writer.writeheader()
        writer.writerows(scores)
    report = dict(task=TASK, samples=summaries, rate_range=[4, 65], step_bpm=.25,
                  weights=WEIGHTS, winsor_percentiles=[2, 98],
                  normalization="each spectrum divided by its maximum inside the rate range",
                  aggregation="valid records averaged within each group, then groups equally weighted",
                  comparison="one candidate per actual complete archive; rate estimates use fixed reference targets",
                  index_sha256=hashlib.sha256(config.index.read_bytes()).hexdigest(),
                  consumer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (config.output / "temporal_summary.json").write_text(json.dumps(report, indent=2) + "\n",
                                                          encoding="utf-8")
    print(json.dumps(summaries))


if __name__ == "__main__":
    main()
