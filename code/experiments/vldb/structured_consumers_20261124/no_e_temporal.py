"""Replay the frozen rate consumer for the pilot with optional E, R and A."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from . import temporal


def evaluate_panel(rows, dataset, meta, config):
    split = meta["splits"]["val"]
    source = np.load(config.data / split["values_path"], allow_pickle=False)
    with np.load(config.data / split["targets_path"], allow_pickle=False) as archive:
        target = archive["targets"].copy()
        groups = archive["group_ids"].copy()
        records = archive["record_ids"].copy()
        valid = archive["target_valid"] & np.isfinite(target)
    weights = temporal.group_weights(groups, valid)
    valid_weights = weights[valid]
    raw_prediction, raw_fallback = temporal.estimate(source, meta["fs"], meta["fallback_bpm"])
    raw_score = float(valid_weights @ np.abs(raw_prediction[valid] - target[valid]))
    condition_ids, predictions, fallbacks, metrics = [], [], [], []
    for row in rows:
        rebuilt = config.run / row["decoded_relpath"]
        stream = config.run / row["stream_relpath"]
        actual_bytes = stream.stat().st_size
        if actual_bytes != int(row["full_bytes"]) or int(row["raw_bytes"]) != source.nbytes:
            raise ValueError(f"{row['condition_id']}: measured file bytes differ")
        for path, names in ((stream, ("stream_sha256",)),
                            (rebuilt, ("decoded_sha256", "reconstruction_sha256"))):
            expected = next((row[name] for name in names if row.get(name)), None)
            if expected and hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"{row['condition_id']}: unexpected content {path.name}")
        decoded = np.load(rebuilt, allow_pickle=False)
        p, failed = temporal.estimate(decoded, meta["fs"], meta["fallback_bpm"])
        if p.shape != raw_prediction.shape:
            raise ValueError(f"{row['condition_id']}: incomplete decoded window set")
        errors = np.abs(p[valid] - target[valid])
        entry = dict(row)
        entry.update(task=temporal.TASK, metric="mae_bpm", higher_is_better=False,
                     score=float(valid_weights @ errors), raw_score=raw_score,
                     within_two_bpm=float(valid_weights @ (errors <= 2.)),
                     agreement=float(valid_weights @ (p[valid] == raw_prediction[valid])),
                     output_mae_bpm=float(valid_weights @ np.abs(p[valid] - raw_prediction[valid])),
                     fallback_windows=int(failed[valid].sum()), n_evaluable=int(valid.sum()),
                     n_groups=len(np.unique(groups[valid])))
        condition_ids.append(row["condition_id"])
        predictions.append(p)
        fallbacks.append(failed)
        metrics.append(entry)
    np.savez_compressed(config.run / f"predictions_{dataset}.npz",
                        condition_ids=np.array(condition_ids), record_ids=records, group_ids=groups,
                        target=target, target_valid=valid, group_weight=weights,
                        raw_prediction=raw_prediction, raw_fallback=raw_fallback,
                        prediction=np.array(predictions), fallback=np.array(fallbacks))
    return metrics


def paired_results(scores):
    results = []
    for dataset in temporal.DATASETS:
        for backend in temporal.BACKENDS:
            panel = [r for r in scores if r["dataset"] == dataset and r["backend"] == backend]
            conditions = {(r["family"], r["epsilon"]): r for r in panel}
            e_values = sorted((r["epsilon"] for r in panel if r["family"] == "E"), key=float)
            for structural in ("R", "A"):
                alone = next(r for r in panel if r["family"] == structural)
                for epsilon in e_values:
                    limited = conditions["E" + structural, epsilon]
                    baseline = conditions["E", epsilon]
                    results.append(dict(
                        dataset=dataset, backend=backend, structural=structural,
                        rho=alone["rho"], tau=alone["tau"], epsilon=epsilon,
                        off_id=alone["condition_id"], on_id=limited["condition_id"],
                        e_only_id=baseline["condition_id"], raw_mae=alone["raw_score"],
                        off_bytes=alone["full_bytes"], on_bytes=limited["full_bytes"],
                        e_only_bytes=baseline["full_bytes"], off_mae=alone["score"],
                        on_mae=limited["score"], e_only_mae=baseline["score"],
                        on_minus_off_bytes=int(limited["full_bytes"]) - int(alone["full_bytes"]),
                        on_minus_off_mae=limited["score"] - alone["score"],
                        off_violations_at_e=int(alone["windows_exceed_E_" + epsilon.replace(".", "_")]),
                        same_decoded_sha=alone.get("decoded_sha256") == limited.get("decoded_sha256")))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=temporal.OUTPUT / "no_e_temporal")
    parser.add_argument("--data", type=Path, default=temporal.DATA)
    args = parser.parse_args()
    meta = json.loads((args.data / "PREPARATION.json").read_text(encoding="utf-8"))["datasets"]
    with (args.run / "encodings.csv").open(newline="", encoding="utf-8-sig") as file:
        encodings = list(csv.DictReader(file))
    if len({r["condition_id"] for r in encodings}) != len(encodings):
        raise ValueError("Duplicate encoded conditions")
    scores = []
    for dataset in temporal.DATASETS:
        rows = [r for r in encodings if r["dataset"] == dataset]
        if not rows or {r["backend"] for r in rows} != set(temporal.BACKENDS):
            raise ValueError(f"Incomplete integration for {dataset}")
        scores.extend(evaluate_panel(rows, dataset, meta[dataset], args))
    for name, rows in (("no_e_temporal_scores", scores),
                       ("paired_temporal_results", paired_results(scores))):
        with (args.run / (name + ".csv")).open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    print(f"Validated {len(scores)} stored files and scored all decoded windows.")


if __name__ == "__main__":
    main()
