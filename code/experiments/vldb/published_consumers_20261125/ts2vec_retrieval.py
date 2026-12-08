"""Use one frozen TS2Vec encoder to retrieve ten annotated MIT-BIH training beats."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from ts2vec_training import ROOT, arguments, create_encoder, sha

sys.path.insert(0, str(ROOT / "experiments/vldb/structured_consumers_20261124"))
import compare_results
from mixed import INDEX, candidate_rows, existing_path, rankings, squared_distances


TASK = "TS2Vec_full_series_Euclidean_retrieval"
FIXED_PAIRS = {
    "SBD_validation": ("MITBIH_zfp_L16_E_7a0fdd5902cc", "MITBIH_zfp_L16_ER_cea671396de3"),
    "TS2Vec_validation": ("MITBIH_zfp_L16_E_9ae492a696e9", "MITBIH_zfp_L16_ERA_ce857bdd091f"),
}
SELECTION = {cid: method for method, pair in FIXED_PAIRS.items() for cid in pair}


def split(data, name):
    features = np.load(data/f"MITBIH_{name}_values.npy", allow_pickle=False)
    with np.load(data/f"MITBIH_{name}_targets.npz", allow_pickle=False) as archive:
        return (features, *[archive[k] for k in ("labels", "group_ids", "record_ids")])


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def archive_waves(row, shape):
    decoded_path = existing_path(row["reconstruction_path"])
    stream_path = existing_path(row["stream_path"])
    if sha(decoded_path) != row["reconstruction_sha256"] or sha(stream_path) != row["stream_sha256"]:
        raise ValueError(f"Hash mismatch: {row['condition_id']}")
    if stream_path.stat().st_size != int(row["full_bytes"]):
        raise ValueError("Whole file size mismatch")
    values = np.load(decoded_path, allow_pickle=False)
    if values.shape not in (shape, (shape[0], 1, shape[1])):
        raise ValueError(f"Unexpected MIT-BIH reconstruction shape {values.shape}")
    return values.reshape(shape)


def get_indices(waves, unique):
    rows = np.asarray(waves, dtype="<f4")
    if not np.isfinite(rows).all():
        raise ValueError("Nonfinite waveform")
    return np.array([unique.setdefault(row.tobytes(), len(unique)) for row in rows])


def targets(gallery, labels, groups, ids):
    _, training_labels, training_groups, training_ids = gallery
    excluded = ids[:, None] == training_ids
    if excluded.any() or set(groups) & set(training_groups):
        raise ValueError("Query identity or patient overlaps the frozen training bank")
    denom = np.minimum(10, (training_labels[None, :] == labels[:, None]).sum(axis=1))
    assert (denom > 0).all()
    weights = np.zeros(len(labels))
    for group in np.unique(groups):
        group_mask = groups == group
        classes = np.unique(labels[group_mask])
        for label in classes:
            mask = group_mask & (labels == label)
            weights[mask] = 1/(len(np.unique(groups))*len(classes)*mask.sum())
    assert np.isclose(weights.sum(), 1)
    return excluded, denom, weights


def predict(embeddings, indices, gallery_emb, labels, training_labels, excluded, denom):
    # Float64 distance arithmetic keeps ties between identical values stable.
    queries = embeddings[indices]
    top = rankings(squared_distances(queries, gallery_emb), excluded)
    rel = training_labels[top] == labels[:, None]
    prec = np.cumsum(rel, axis=1) / np.arange(1,11)
    ap = np.sum(prec*rel, axis=1) / denom
    return top, ap


def test_entries(data):
    assembled = data.parents[1] / "results/assembled/test"
    result = []
    for cid in SELECTION:
        row = json.loads((assembled/cid/"COMPLETE.json").read_text(encoding="utf-8"))["cost"]
        if row["condition_id"] != cid or row["split"] != "TEST":
            raise ValueError("Unexpected TEST identity or split")
        result.append(row)
    return result


def main():
    config = arguments()
    training = json.loads((config.output/"ts2vec_training.json").read_text(encoding="utf-8"))
    weights_path = config.output/"ts2vec_encoder.pkl"
    if (sha(weights_path) != training["checkpoint_sha256"] or training["actual_updates"] != 600
            or sha(config.data/"MITBIH_train_values.npy") != training["input_sha256"]):
        raise ValueError("Frozen weights or original gallery differ")
    gallery = split(config.data,"train")
    splits = {name:split(config.data,name) for name in ("val","test")}
    if set(splits["val"][2]) & set(splits["test"][2]):
        raise ValueError("Evaluation partitions overlap in patients")
    selected = dict(val=candidate_rows(INDEX, False), test=test_entries(config.data))
    unique = {}
    gallery_indices = get_indices(gallery[0], unique)
    raw_indices, archives = {}, {}
    split_provenance = {}
    for name, (raw, labels, groups, ids) in splits.items():
        raw_indices[name] = get_indices(raw, unique)
        archives[name] = []
        for item in selected[name]:
            waves = archive_waves(item, raw.shape)
            archive_indices = get_indices(waves, unique)
            if item["family"] == "lossless" and not np.array_equal(archive_indices, raw_indices[name]):
                raise ValueError("Lossless file does not recover the original queries")
            archives[name].append(archive_indices)
        split_provenance[name] = dict(n_queries=len(raw), n_patient_groups=len(np.unique(groups)),
                                      values_sha256=sha(config.data/f"MITBIH_{name}_values.npy"),
                                      targets_sha256=sha(config.data/f"MITBIH_{name}_targets.npz"))
    print(f"Encoding {len(unique)} distinct waveforms using one frozen encoder", flush=True)
    model = create_encoder(config)
    model.load(str(weights_path))
    data = np.frombuffer(b"".join(unique), dtype="<f4").reshape(-1,256,1).copy()
    embeddings = model.encode(data, encoding_window="full_series", batch_size=8).astype(np.float64)
    assert embeddings.shape == (len(unique),320) and np.isfinite(embeddings).all()
    gallery_emb = embeddings[gallery_indices]
    results = {}
    for name,(raw, labels, groups, ids) in splits.items():
        excluded, denom, weights = targets(gallery, labels, groups, ids)
        def rank(indices):
            return predict(embeddings, indices, gallery_emb, labels, gallery[1], excluded, denom)
        raw_top, raw_ap = rank(raw_indices[name])
        raw_score = float(weights@raw_ap)
        rows, tops, aps = [], [], []
        for item, indices in zip(selected[name],archives[name]):
            top, ap = rank(indices)
            same = np.all(top == raw_top, axis=1)
            if item["family"] == "lossless" and not same.all():
                raise ValueError("Lossless ranks differ")
            row = {k:item[k] for k in ("dataset","backend","condition_id","family","epsilon","rho","tau",
                                       "full_bytes","CR","stream_sha256","reconstruction_sha256")}
            row.update(split=name, task=TASK, metric="map_at_10", higher_is_better=True,
                       score=float(weights@ap),raw_score=raw_score,exact_raw_top10_count=int(same.sum()),
                       exact_raw_top1_count=int((top[:,0]==raw_top[:,0]).sum()),n_queries=len(ids))
            rows.append(row)
            tops.append(top.astype(np.uint16))
            aps.append(ap)
        results[name] = rows
        np.savez_compressed(config.output/f"ts2vec_{name}_rankings.npz", conditions=[r["condition_id"] for r in rows],
                            top10=tops, ap=aps, raw_top10=raw_top, raw_ap=raw_ap, weights=weights,
                            exclude_ids=ids, groups=groups, labels=labels, gallery_ids=gallery[3],
                            gallery_labels=gallery[1])
        split_provenance[name]["raw_map10"] = raw_score
    path = config.output/"ts2vec_scores.csv"
    write_rows(path, results["val"])
    write_rows(config.output/"ts2vec_fixed_pair.csv",
               [dict(selection=SELECTION[r["condition_id"]], **r)
                for r in results["val"]+results["test"] if r["condition_id"] in SELECTION])
    metadata, pools = compare_results.load_metadata()
    panels = compare_results.load_panels([path], metadata, pools)
    assert len(panels)==2 and len(results["val"])==560
    tables = compare_results.analyze(panels)
    for name in ("panel_summary","quality_targets","budget_pairs"):
        write_rows(config.output/f"ts2vec_{name}.csv", [r for r in tables[name] if r["pool"]=="expanded"])
    audit = dict(task=TASK, checkpoint_sha256=sha(weights_path), input_index_sha256=sha(INDEX),
                 script_sha256=sha(Path(__file__)), distinct_sequences_encoded=len(unique),
                 gallery_size=len(gallery[0]), gallery_targets_sha256=sha(config.data/"MITBIH_train_targets.npz"),
                 distance="squared Euclidean on original full_series features, ascending, stable gallery order",
                 aggregation="AP@10 with same-class gallery relevance, mean first within each present class, "
                 "then equally across classes in each patient group and equally across patient groups.",
                 test_scope="Two fixed pairs selected on validation: an earlier SBD E/ER pair and the "
                 "TS2Vec validation E/ERA pair saving 12.55% at a fixed quality target. No TEST selection.",
                 test_conditions=FIXED_PAIRS,
                 splits=split_provenance)
    (config.output/"ts2vec_audit.json").write_text(json.dumps(audit, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(split_provenance), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
