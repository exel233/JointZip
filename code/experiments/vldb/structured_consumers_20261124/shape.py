"""Score the fixed multiscale convolution classifier on archived shape queries.

Run with python -m experiments.vldb.structured_consumers_20261124.shape.
All filters, projection biases, scaling and classifier weights are set before
the first stored candidate is scored. Each dataset has its own RAW TRAIN model.
"""
import argparse
import csv
import hashlib
import io
import json
import platform
from pathlib import Path
from experiments.vldb.era_joint_search_20261117.paths import ARCHIVE_ROOT

import numpy as np
import sklearn
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from experiments.vldb.era_joint_search_20261117.data_consumers import _aggregate


ROOT = Path(__file__).resolve().parents[3]
ARCHIVE = ARCHIVE_ROOT
INDEX = ROOT / "docs/vldb/era_same_file_reanalysis_20261119_v2_artifacts/main_existing_files_candidates_5828.csv"
OUTPUT = ROOT / "docs/vldb/structured_consumers_20261124"
DATASETS = ("MITBIH", "WeakShape")
DILATIONS = (1, 2, 4, 8)
SEED = 20261124
TASK = "multiscale_convolution_classification"
METRIC = "balanced_accuracy"
ARCHIVE_COLUMNS = (
    "dataset", "backend", "condition_id", "family", "epsilon", "rho", "tau",
    "full_bytes", "raw_bytes", "CR", "e_pool_member", "expanded_pool_member",
    "reconstruction_sha256", "stream_sha256",
)


def load_split(prepared, name, split):
    rows = np.load(prepared / f"{name}_{split}_values.npy", allow_pickle=False)
    with np.load(prepared / f"{name}_{split}_targets.npz", allow_pickle=False) as meta:
        return rows, meta["labels"], meta["group_ids"], meta["record_ids"]


class ConvolutionFeatures:
    def __init__(self):
        rng = np.random.default_rng(SEED)
        kernels = rng.standard_normal((len(DILATIONS), 8, 9)).astype(np.float32)
        kernels -= kernels.mean(axis=2, keepdims=True)
        self.kernels = kernels / np.linalg.norm(kernels, axis=2, keepdims=True)
        self.biases = {}

    def transform(self, rows, learn_biases=False):
        rows = np.asarray(rows, dtype=np.float64)
        if rows.ndim != 2 or not np.isfinite(rows).all():
            raise ValueError("Expected finite [query, time] waveforms.")
        centered = rows - rows.mean(axis=1, keepdims=True)
        rms = np.sqrt(np.mean(centered**2, axis=1, keepdims=True))
        normalized = np.divide(centered, rms, out=np.zeros_like(centered), where=rms > 0)
        normalized = normalized.astype(np.float32)
        features = []
        for dilation, kernels in zip(DILATIONS, self.kernels):
            span = (kernels.shape[1] - 1) * dilation + 1
            patches = sliding_window_view(normalized, span, axis=1)[:, :, ::dilation]
            patches = np.ascontiguousarray(patches)
            responses = patches.reshape(-1, kernels.shape[1]) @ kernels.T
            responses = responses.reshape(len(rows), patches.shape[1], len(kernels))
            if learn_biases:
                self.biases[dilation] = np.median(responses.reshape(-1, len(kernels)), axis=0)
            for block in np.array_split(responses, 4, axis=1):
                features.append(block.max(axis=1))
                features.append((block > self.biases[dilation]).mean(axis=1))
        result = np.column_stack(features).astype(np.float64)
        if result.shape != (len(rows), 256):
            raise ValueError(f"Unexpected feature shape {result.shape}")
        return result


def archived_candidates(index):
    with index.open(encoding="utf-8-sig", newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r["dataset"] in DATASETS
                and r["consumer"] == "shape_map10" and r["expanded_pool_member"] == "True"]
    for name in DATASETS:
        for backend in ("sz3", "zfp"):
            panel = [r for r in rows if r["dataset"] == name and r["backend"] == backend]
            if len({r["condition_id"] for r in panel}) != 280 or len(panel) != 280:
                raise ValueError(f"Incomplete candidate pool in {name}/{backend}.")
            if sum(r["e_pool_member"] == "True" for r in panel) != 145:
                raise ValueError(f"Incomplete E-only candidate pool in {name}/{backend}.")
    return rows


def evaluate_accuracy(predictions, labels, groups):
    _, group_scores = _aggregate(predictions == labels, groups, labels)
    return float(np.mean(group_scores))


def fit_consumer(name, archive):
    train, train_labels, _, train_ids = load_split(archive / "data/prepared", name, "train")
    raw, labels, groups, record_ids = load_split(archive / "data/prepared", name, "val")
    if np.intersect1d(train_ids, record_ids).size:
        raise ValueError("Train and evaluation records overlap.")
    features = ConvolutionFeatures()
    classifier = make_pipeline(
        StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced",
                                             solver="lbfgs", max_iter=2000),
    )
    classifier.fit(features.transform(train, learn_biases=True), train_labels)
    if classifier[-1].n_iter_.max() >= 2000:
        raise RuntimeError(f"Classifier did not converge on {name}.")
    raw_predictions = classifier.predict(features.transform(raw))
    raw_score = evaluate_accuracy(raw_predictions, labels, groups)
    return (features, classifier, train, raw, labels, groups, record_ids, raw_predictions, raw_score)


def evaluate_dataset(name, archive, candidates):
    features, classifier, train, raw, labels, groups, record_ids, raw_predictions, raw_score = fit_consumer(name, archive)
    cache = {}
    results = []
    for row in candidates:
        if row["dataset"] != name:
            continue
        sha = row["reconstruction_sha256"]
        relative = row["reconstruction_path"].split("/results/", maxsplit=1)[1]
        contents = (archive / "results" / relative).read_bytes()
        if hashlib.sha256(contents).hexdigest() != sha:
            raise ValueError(f"Decoded array digest mismatch for {row['condition_id']}.")
        if sha not in cache:
            decoded = np.load(io.BytesIO(contents), allow_pickle=False).reshape(raw.shape)
            predictions = classifier.predict(features.transform(decoded))
            score = evaluate_accuracy(predictions, labels, groups)
            agreement = float(np.mean(predictions == raw_predictions))
            cache[sha] = score, agreement, predictions
        score, agreement, predictions = cache[sha]
        if row["family"] == "lossless" and (score != raw_score or agreement != 1):
            raise AssertionError("Lossless predictions must equal RAW predictions.")
        result = {key: row[key] for key in ARCHIVE_COLUMNS}
        result.update(task=TASK, metric=METRIC, score=score, raw_score=raw_score, higher_is_better=True,
                      agreement=agreement, n_queries=len(raw), predictions=predictions)
        results.append(result)
    metadata = {
        "n_train": len(train), "n_queries": len(raw), "n_query_groups": len(np.unique(groups)),
        "classes": classifier[-1].classes_.tolist(), "n_model_iterations": classifier[-1].n_iter_.tolist(),
        "unique_decodings_scored": len(cache), "candidate_rows": len(results), "raw_score": raw_score,
        "query_ids": record_ids.tolist(), "query_labels": labels.tolist(),
        "query_groups": groups.tolist(), "raw_predictions": raw_predictions.tolist(),
    }
    return results, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--index", type=Path, default=INDEX)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    candidates = archived_candidates(args.index)
    rows = []
    prediction_arrays = {}
    summary = {
        "task": TASK, "metric": METRIC,
        "feature_protocol": "Per-window centered unit RMS; 32 zero-mean unit-norm length-9 Gaussian filters; 8 per dilation 1,2,4,8; valid convolution (cross-correlation), per-filter raw TRAIN median threshold, maximum and positive proportion pooled in each of four consecutive time blocks.",
        "training_protocol": "Separate classifier for each dataset, trained only on its original TRAIN. StandardScaler plus balanced class-weight L2 LogisticRegression, C=1, lbfgs, max_iter=2000. Fixed models across both backends and all reconstructions.",
        "scoring_protocol": "BA: equal group weights, then equal weights for observed classes within group; agreement: unweighted fraction of query predictions identical to RAW.",
        "seed": SEED, "python": platform.python_version(), "numpy": np.__version__, "sklearn": sklearn.__version__,
        "index_sha256": hashlib.sha256(args.index.read_bytes()).hexdigest(), "datasets": {},
    }
    with threadpool_limits(limits=1):
        for name in DATASETS:
            results, metadata = evaluate_dataset(name, args.archive, candidates)
            prediction_arrays[name + "_condition_ids"] = np.asarray([r["condition_id"] for r in results])
            prediction_arrays[name + "_backends"] = np.asarray([r["backend"] for r in results])
            prediction_arrays[name + "_predictions"] = np.stack([r.pop("predictions") for r in results])
            for key in ("query_ids", "query_labels", "query_groups", "raw_predictions"):
                prediction_arrays[name + "_" + key] = np.asarray(metadata[key])
            rows.extend(results)
            summary["datasets"][name] = metadata
            print(f"{name}: {len(results)} candidates, RAW BA {metadata['raw_score']:.6f}", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    prediction_target = args.output / "shape_predictions.npz"
    temporary = prediction_target.with_suffix(".npz.tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **prediction_arrays)
    temporary.replace(prediction_target)
    target = args.output / "shape_scores.csv"
    temporary = target.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(target)
    summary_target = args.output / "shape_summary.json"
    temporary = summary_target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(summary_target)


if __name__ == "__main__":
    main()
