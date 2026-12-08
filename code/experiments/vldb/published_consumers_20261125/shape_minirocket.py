"""Reproduce the MiniRocket author implementation on the archived shape files.

Use Python 3.10, numpy 1.26.4, numba 0.65.0 and scikit-learn 1.1.3.
Download code/minirocket.py from the upstream commit recorded below, then run
python -m experiments.vldb.published_consumers_20261125.shape_minirocket
--upstream /path/to/that/minirocket.py (as one command).
"""
import argparse
import csv
import hashlib
import io
import json
import platform
import sys
from pathlib import Path

import numba
import numpy as np
import scipy
import sklearn
from sklearn.linear_model import RidgeClassifierCV
from threadpoolctl import threadpool_limits

from experiments.vldb.structured_consumers_20261124 import compare_results, shape

COMMIT = "0b1c245d9c9dbc50886f28bc7b32d5d45b5663d6"
CODE_SHA = "d72107e43f65884ed337af5a97bd03ccdefbab9d0f26e1d17f1f9bd15fdfea80"
SEED = 20261125
TASK = "minirocket_classification"
OUTPUT = shape.ROOT / "docs/vldb/published_consumers_20261125"


@numba.njit
def seed_compiled_numpy(seed):
    np.random.seed(seed)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def write_rows(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def evaluate(minirocket, dataset, candidates, archive, out):
    prepared = archive / "data/prepared"
    train, train_y, train_groups, train_ids = shape.load_split(prepared, dataset, "train")
    raw, labels, groups, query_ids = shape.load_split(prepared, dataset, "val")
    if np.intersect1d(train_ids, query_ids).size:
        raise ValueError(f"{dataset} train and query records overlap")
    train = np.ascontiguousarray(train, dtype=np.float32)
    seed_compiled_numpy(SEED)
    parameters = minirocket.fit(train)
    # Author README's example, including its feature normalization and alpha grid.
    # sklearn 1.1.3 still accepts normalize=True, which was later removed.
    model = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10), normalize=True)
    model.fit(minirocket.transform(train, parameters), train_y)
    if dataset == "MITBIH":
        np.savez_compressed(out/"shape_frozen_MITBIH.npz", dilations=parameters[0],
                            features_per_dilation=parameters[1], biases=parameters[2],
                            coefficients=model.coef_, intercept=model.intercept_,
                            classes=model.classes_, seed=SEED, alpha=model.alpha_)
    print(f"{dataset}: fitted {len(parameters[2])} features on {len(train)} train windows", flush=True)
    raw_predictions = model.predict(minirocket.transform(np.ascontiguousarray(raw, dtype=np.float32), parameters))
    raw_score = shape.evaluate_accuracy(raw_predictions, labels, groups)

    # A deterministic classifier can score byte-identical windows once, including
    # windows shared by distinct whole-file reconstructions. Keep original order.
    unique_windows = {}
    positions_by_file = {}
    selected = [r for r in candidates if r["dataset"] == dataset]
    for r in selected:
        sha = r["reconstruction_sha256"]
        relative = r["reconstruction_path"].split("/results/", 1)[1]
        content = (archive / "results" / relative).read_bytes()
        if digest(content) != sha:
            raise ValueError(f"Incorrect reconstruction hash for {r['condition_id']}")
        if sha not in positions_by_file:
            array = np.load(io.BytesIO(content), allow_pickle=False).reshape(raw.shape)
            if array.dtype != np.float32 or not np.isfinite(array).all():
                raise ValueError(f"Unexpected encoded array {r['condition_id']}")
            positions_by_file[sha] = [unique_windows.setdefault(window.tobytes(), len(unique_windows))
                                      for window in array]
    windows = list(unique_windows)
    batches = []
    for i in range(0, len(windows), 384):
        x = np.frombuffer(b"".join(windows[i:i+384]), dtype=np.float32).reshape(-1, raw.shape[1])
        features = minirocket.transform(x.copy(), parameters)
        batches.append(model.predict(features))
    pred = np.concatenate(batches)
    results = []
    all_predictions = []
    for r in selected:
        predictions = pred[positions_by_file[r["reconstruction_sha256"]]]
        score = shape.evaluate_accuracy(predictions, labels, groups)
        if r["family"] == "lossless" and not np.array_equal(predictions, raw_predictions):
            raise AssertionError("Lossless predictions differed from predictions on original data")
        row = {k: r[k] for k in shape.ARCHIVE_COLUMNS}
        row.update(task=TASK, metric="balanced_accuracy", score=score,
                   raw_score=raw_score, higher_is_better=True, n_queries=len(labels),
                   raw_prediction_agreement=float(np.mean(predictions == raw_predictions)))
        results.append(row)
        all_predictions.append(predictions)
    np.savez_compressed(out / f"shape_predictions_{dataset}.npz", labels=labels, groups=groups,
                        query_ids=query_ids, predictions=np.stack(all_predictions),
                        condition_ids=np.asarray([r["condition_id"] for r in selected]),
                        raw_predictions=raw_predictions)
    summary = dict(train=train.shape[0], queries=raw.shape[0], query_groups=len(np.unique(groups)),
                   overlap_train_query_groups=len(np.intersect1d(train_groups, groups)),
                   actual_features=len(parameters[2]), unique_query_waveforms=len(windows),
                   unique_complete_reconstructions=len(positions_by_file),
                   raw_score=raw_score, alpha=float(model.alpha_),
                   raw_accuracy=float(np.mean(raw_predictions == labels)),
                   parameter_hashes=[digest(a.tobytes()) for a in parameters])
    return results, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--archive", type=Path, default=shape.ARCHIVE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    if digest(args.upstream.read_bytes()) != CODE_SHA or args.upstream.name != "minirocket.py":
        raise ValueError("Provide the original, pinned MiniRocket source file")
    sys.path.insert(0, str(args.upstream.resolve().parent))
    import minirocket

    if Path(minirocket.__file__).resolve() != args.upstream.resolve():
        raise ValueError("Unexpected MiniRocket module")
    numba.set_num_threads(min(args.threads, numba.config.NUMBA_NUM_THREADS))
    candidates = shape.archived_candidates(shape.INDEX)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    metadata = dict(method="MiniRocket + RidgeClassifierCV (author README)",
                    upstream=f"https://github.com/angus924/minirocket/blob/{COMMIT}/code/minirocket.py",
                    upstream_sha256=CODE_SHA, doi="10.1145/3447548.3467231",
                    seed=SEED, standardize_input=False, normalized_ridge_features=True,
                    alpha_grid=np.logspace(-3,3,10).tolist(), group_weighted_evaluation=True,
                    model_fit_on="original training split only; no class weighting or label-dependent balancing",
                    numba=numba.__version__, sklearn=sklearn.__version__, scipy=scipy.__version__,
                    numpy=np.__version__, python=platform.python_version(),
                    index_sha256=digest(shape.INDEX.read_bytes()), datasets={})
    with threadpool_limits(limits=2, user_api="blas"):
        for dataset in shape.DATASETS:
            scored, summary = evaluate(minirocket, dataset, candidates, args.archive, out)
            rows.extend(scored)
            metadata["datasets"][dataset] = summary
            print(dataset, summary, flush=True)
    scores = out / "shape_scores.csv"
    write_rows(scores, rows)
    canonical, pools = compare_results.load_metadata()
    panels = compare_results.load_panels([scores], canonical, pools)
    tables = compare_results.analyze(panels)
    for table in ("panel_summary", "budget_pairs", "quality_targets", "raw_reference"):
        write_rows(out / f"shape_{table}.csv", [r for r in tables[table] if r["pool"]=="expanded"])
    metadata["score_table_sha256"] = digest(scores.read_bytes())
    (out/"shape_provenance.json").write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
