"""Fixed, supervised two-view retrieval of annotated MIT-BIH heartbeat classes."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from experiments.vldb.era_joint_search_20261117.paths import ARCHIVE_ROOT

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "docs/vldb/structured_consumers_20261124"
INDEX = ROOT / "docs/vldb/era_same_file_reanalysis_20261119_v2_artifacts/main_existing_files_candidates_5828.csv"
TASK = "two_view_discriminant_retrieval"


def existing_path(value):
    if value.startswith("./results/"):
        return ARCHIVE_ROOT / value
    if os.name == "nt" and value.startswith("/mnt/"):
        return Path(value[5] + ":" + value[6:])
    return Path(value)


def feature_views(rows):
    rows = np.asarray(rows, dtype=np.float64).reshape(-1, 256)
    centered = rows - rows.mean(axis=1, keepdims=True)
    scale = np.sqrt(np.mean(centered**2, axis=1, keepdims=True))
    normalized = np.divide(centered, scale, out=np.zeros_like(rows), where=scale > 0)
    morphology = normalized.reshape(-1, 32, 8).mean(axis=2)
    lag_features = []
    for segment in (rows, rows[:, :128], rows[:, 128:]):
        for lag in (1, 2, 4, 8, 16):
            left = segment[:, :-lag] - segment[:, :-lag].mean(axis=1, keepdims=True)
            right = segment[:, lag:] - segment[:, lag:].mean(axis=1, keepdims=True)
            denominator = np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
            numerator = np.einsum("ij,ij->i", left, right)
            lag_features.append(np.divide(numerator, denominator, out=np.zeros(len(rows)), where=denominator > 1e-15))
    return morphology, np.column_stack(lag_features)


def projection(train_view, labels):
    scaler = StandardScaler().fit(train_view)
    classes = np.unique(labels)
    model = LinearDiscriminantAnalysis(
        solver="eigen", shrinkage=0.1, priors=np.full(len(classes), 1 / len(classes))
    ).fit(scaler.transform(train_view), labels)
    coordinates = model.transform(scaler.transform(train_view))
    return scaler, model, StandardScaler().fit(coordinates)


def embed(view, fitted):
    scaler, model, final_scaler = fitted
    transformed = model.transform(scaler.transform(view))
    return final_scaler.transform(transformed) / np.sqrt(transformed.shape[1])


def squared_distances(queries, gallery):
    return (queries**2).sum(axis=1)[:, None] + (gallery**2).sum(axis=1) - 2 * queries @ gallery.T


def rankings(distances, excluded):
    distances = distances.copy()
    distances[excluded] = np.inf
    return np.argsort(distances, axis=1, kind="stable")[:, :10]


def candidate_rows(index, pilot):
    with index.open(encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["dataset"] == "MITBIH"]
    if pilot:
        for r in rows:
            r["reconstruction_sha256"] = r["decoded_sha256"]
            r["reconstruction_path"] = str(index.parent / r["decoded_relpath"])
        expected = 16
    else:
        rows = [r for r in rows if r["primary"] == "True" and r["expanded_pool_member"] == "True"]
        expected = 560
    assert len({r["condition_id"] for r in rows}) == len(rows) == expected
    return rows


def main(prepared, index, output, pilot):
    def split(name):
        x = np.load(prepared / f"MITBIH_{name}_values.npy")
        with np.load(prepared / f"MITBIH_{name}_targets.npz") as data:
            return x, data["labels"], data["group_ids"], data["record_ids"]

    gallery_x, gallery_labels, _, gallery_ids = split("train")
    raw_x, labels, groups, query_ids = split("val")
    excluded = query_ids[:, None] == gallery_ids
    relevant = (gallery_labels[None, :] == labels[:, None]) & ~excluded
    positives = np.minimum(10, relevant.sum(axis=1))
    if np.any(positives == 0) or np.any((~excluded).sum(axis=1) < 10):
        raise ValueError("Insufficient gallery coverage")
    weights = np.zeros(len(labels))
    for group in np.unique(groups):
        subset = groups == group
        classes = np.unique(labels[subset])
        for label in classes:
            members = subset & (labels == label)
            weights[members] = 1 / (len(np.unique(groups)) * len(classes) * members.sum())
    assert np.isclose(weights.sum(), 1)

    training = feature_views(gallery_x)
    fitted = [projection(view, gallery_labels) for view in training]
    gallery = [embed(view, model) for view, model in zip(training, fitted)]

    def ap(top):
        rel = gallery_labels[top] == labels[:, None]
        precision = np.cumsum(rel, axis=1) / np.arange(1, 11)
        return np.sum(precision * rel, axis=1) / positives

    def distances(rows):
        return [squared_distances(embed(view, model), bank)
                for view, model, bank in zip(feature_views(rows), fitted, gallery)]

    raw_distances = distances(raw_x)
    raw_top = rankings((raw_distances[0] + raw_distances[1]) / 2, excluded)
    raw_ap = ap(raw_top)
    raw_score = float(weights @ raw_ap)
    selected = candidate_rows(index, pilot)
    rows, results, all_ap, all_top = [], {}, [], []
    for item in selected:
        digest = item["reconstruction_sha256"]
        path = existing_path(item["reconstruction_path"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch: {path}")
        if digest not in results:
            signals = np.load(path).reshape(raw_x.shape)
            shape_dist, lag_dist = distances(signals)
            top = rankings((shape_dist + lag_dist) / 2, excluded)
            results[digest] = top, ap(top)
        top, scores = results[digest]
        score = float(weights @ scores)
        if item["family"] == "lossless" and not np.array_equal(raw_top, top):
            raise ValueError("Lossless ranking differs from original")
        row = {k: item[k] for k in ("dataset", "backend", "condition_id", "family", "epsilon", "rho",
                                    "tau", "full_bytes", "CR", "reconstruction_sha256")}
        row.update(task=TASK, metric="map_at_10", score=score, raw_score=raw_score, higher_is_better=True,
                   agreement=np.average(np.all((gallery_labels[top] == labels[:, None]) ==
                                               (gallery_labels[raw_top] == labels[:, None]), axis=1), weights=weights))
        rows.append(row)
        all_ap.append(scores)
        all_top.append(top)

    output.mkdir(parents=True, exist_ok=True)
    with (output / "mixed_scores.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(output / "mixed_predictions.npz", top10_indices=np.asarray(all_top, dtype=np.uint16),
                        ap=np.asarray(all_ap), raw_top10=raw_top, raw_ap=raw_ap, labels=labels, groups=groups,
                        record_ids=query_ids, weights=weights, gallery_ids=gallery_ids, gallery_labels=gallery_labels,
                        conditions=np.array([r["condition_id"] for r in rows]))
    summary = dict(task=TASK, raw_score=raw_score, raw_morphology_only=float(weights @ ap(rankings(raw_distances[0], excluded))),
                   raw_lag_only=float(weights @ ap(rankings(raw_distances[1], excluded))), candidates=len(rows),
                   distinct_reconstructions=len(results), training_size=len(gallery_x), queries=len(raw_x))
    (output / "mixed_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--prepared", type=Path, default=ARCHIVE_ROOT / "data/prepared")
    cli.add_argument("--index", type=Path, default=INDEX)
    cli.add_argument("--pilot-index", type=Path, help="Score the new MIT-BIH pilot encodings with the same model")
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        default_output = args.pilot_index.parent if args.pilot_index else RESULTS
        main(args.prepared, args.pilot_index or args.index, args.output or default_output, bool(args.pilot_index))
