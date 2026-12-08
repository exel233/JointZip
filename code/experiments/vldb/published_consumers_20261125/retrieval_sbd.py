"""Rank original MIT-BIH beats by the SIGMOD 2015 k-Shape shape-based distance.

Run from the repository root with python -m experiments.vldb.published_consumers_20261125.retrieval_sbd.
Optional --reference is the authors' pinned kshape/core.py for an additional implementation check.
"""
import argparse
import csv
import hashlib
import importlib.util
import io
import json
import time
from pathlib import Path
from experiments.vldb.era_joint_search_20261117.paths import ARCHIVE_ROOT

import numpy as np
import torch

from experiments.vldb.structured_consumers_20261124 import compare_results, mixed, shape


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "docs/vldb/published_consumers_20261125"
PAPER = "https://www.cs.columbia.edu/~gravano/Papers/2015/sigmod2015.pdf"
COMMIT = "bfe27fd3498afd837572807f4d2f9f078c592cd2"
REFERENCE = f"https://github.com/TheDatumOrg/kshape-python/blob/{COMMIT}/kshape/core.py"
REFERENCE_SHA = "ba02a69ae8ff5c42ead7fc62ccb84f7d7d059e8640454b0a002d074f5feeca51"


def unit_center(x):
    centered = np.asarray(x, dtype=np.float64) - np.mean(x, axis=1, dtype=np.float64, keepdims=True)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    return np.divide(centered, norms, out=np.zeros_like(centered), where=norms > 0)


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def retrieval_weights(labels, groups):
    weights = np.zeros(len(labels))
    for group in np.unique(groups):
        members = groups == group
        classes = np.unique(labels[members])
        for label in classes:
            same = members & (labels == label)
            weights[same] = 1 / (len(np.unique(groups)) * len(classes) * same.sum())
    return weights


def gallery_distance(normalized_gallery, device):
    n = normalized_gallery.shape[1]
    fft_size = 1 << (2 * n - 1).bit_length()
    bank = torch.fft.rfft(torch.as_tensor(normalized_gallery, device=device), n=fft_size).conj()

    def fft_distance(q):
        spectrum = torch.fft.rfft(torch.as_tensor(q, device=device), n=fft_size)
        cc = torch.fft.irfft(spectrum[:, None] * bank, n=fft_size)
        # All positive and negative offsets with nonempty overlap. Keep the
        # full-window normalization for every offset, including partial overlap.
        maximum = torch.maximum(cc[..., :n].amax(dim=-1), cc[..., -(n - 1):].amax(dim=-1))
        return (1 - maximum).cpu().numpy()

    return fft_distance


def rank_queries(windows, distance):
    top = np.empty((len(windows), 10), dtype=np.uint16)
    for start in range(0, len(windows), 12):
        dist = distance(unit_center(windows[start:start + 12]))
        top[start:start + len(dist)] = np.argsort(dist, axis=1, kind="stable")[:, :10]
    return top


def score_rankings(top, labels, gallery_labels, weights):
    relevant = labels[:, None] == gallery_labels[top]
    denominator = np.minimum(10, (labels[:, None] == gallery_labels).sum(axis=1))
    precision = np.cumsum(relevant, axis=1) / np.arange(1, 11)
    ap = (relevant * precision).sum(axis=1) / denominator
    return float(weights @ ap), ap


def verify(fft_distance, queries, gallery, reference):
    # Include original beats, a constant window, and a shifted copy. Compare
    # every tested query against the complete original gallery by direct sums.
    cases = unit_center(np.vstack((queries[::31], np.zeros_like(queries[0]), np.roll(queries[0], 11))))
    actual = fft_distance(cases)
    direct = np.array([[1 - np.correlate(q, g, mode="full").max() for g in gallery] for q in cases])
    direct_error = float(np.max(np.abs(actual - direct)))
    np.testing.assert_allclose(actual, direct, atol=1e-12, rtol=0)
    for row, expected in zip(actual, direct):
        np.testing.assert_array_equal(np.argsort(row, kind="stable")[:10], np.argsort(expected, kind="stable")[:10])
    upstream_error = None
    if reference is not None:
        if hashlib.sha256(reference.read_bytes()).hexdigest() != REFERENCE_SHA:
            raise ValueError("Reference must match the pinned upstream commit")
        spec = importlib.util.spec_from_file_location("kshape_reference", reference)
        upstream = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(upstream)
        offsets = np.arange(0, len(gallery), 97)
        expected = np.array([[1 - upstream._ncc_c_3dim([q[:, None], gallery[j, :, None]]).max()
                              for j in offsets] for q in cases])
        upstream_error = float(np.max(np.abs(actual[:, offsets] - expected)))
        np.testing.assert_allclose(actual[:, offsets], expected, atol=1e-12, rtol=0)
    return dict(direct_max_absolute_error=direct_error, direct_query_count=len(cases), direct_gallery_size=len(gallery),
                upstream_max_absolute_error=upstream_error, upstream_source_sha256=REFERENCE_SHA)


def main(args):
    start = time.perf_counter()
    gallery_x, gallery_labels, gallery_groups, gallery_ids = shape.load_split(args.prepared, "MITBIH", "train")
    raw, labels, groups, query_ids = shape.load_split(args.prepared, "MITBIH", "val")
    if np.intersect1d(gallery_ids, query_ids).size or np.intersect1d(groups, gallery_groups).size:
        raise ValueError("Expected distinct queries and gallery from nonoverlapping patient groups")
    if raw.shape != (128, 256) or gallery_x.shape != (1536, 256):
        raise ValueError("Unexpected MIT-BIH split sizes")
    weights = retrieval_weights(labels, groups)

    canonical = {}

    def intern(windows):
        return [canonical.setdefault(row.tobytes(), len(canonical)) for row in windows.reshape(raw.shape)]

    raw_ids = intern(raw)
    records = mixed.candidate_rows(args.index, False)
    all_files = {}
    for r in records:
        digest = r["reconstruction_sha256"]
        buf = mixed.existing_path(r["reconstruction_path"]).read_bytes()
        if hashlib.sha256(buf).hexdigest() != digest:
            raise ValueError(f"Incorrect archived reconstruction {r['condition_id']}")
        if digest not in all_files:
            arr = np.load(io.BytesIO(buf))
            if arr.dtype != raw.dtype:
                raise ValueError("Inconsistent sample storage dtype")
            all_files[digest] = intern(arr)
    unique = np.frombuffer(b"".join(canonical), dtype=raw.dtype).reshape(-1, raw.shape[1])
    gallery = unit_center(gallery_x)
    fft_distance = gallery_distance(gallery, args.device)
    checks = verify(fft_distance, raw, gallery, args.reference)
    top = rank_queries(unique, fft_distance)
    raw_top = top[raw_ids]
    raw_score, raw_ap = score_rankings(raw_top, labels, gallery_labels, weights)
    arrays, rows, ap_rows = [], [], []
    for item in records:
        current = top[all_files[item["reconstruction_sha256"]]]
        score, ap = score_rankings(current, labels, gallery_labels, weights)
        if item["family"] == "lossless":
            np.testing.assert_array_equal(current, raw_top)
        row = {k: item[k] for k in ("dataset", "backend", "condition_id", "family", "epsilon", "rho",
                                    "tau", "full_bytes", "CR", "reconstruction_sha256")}
        row.update(task="sbd_retrieval", metric="map_at_10", score=score, raw_score=raw_score, higher_is_better=True,
                   ordered_top10_agreement=float(np.mean(np.all(current == raw_top, axis=1))),
                   first_id_agreement=float(np.mean(current[:, 0] == raw_top[:, 0])))
        arrays.append(current)
        ap_rows.append(ap)
        rows.append(row)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "retrieval_scores.csv"
    write_rows(path, rows)
    panels = compare_results.load_panels([path], *compare_results.load_metadata())
    tables = compare_results.analyze(panels)
    for name in ("panel_summary", "budget_pairs", "quality_targets", "raw_reference"):
        write_rows(args.out / f"retrieval_{name}.csv", [r for r in tables[name] if r["pool"] == "expanded"])
    np.savez_compressed(args.out / "retrieval_rankings.npz", top10_indices=np.array(arrays), raw_top10=raw_top,
                        individual_ap=np.array(ap_rows), raw_ap=raw_ap, query_ids=query_ids, gallery_ids=gallery_ids,
                        conditions=np.array([r["condition_id"] for r in rows]), labels=labels, groups=groups,
                        gallery_labels=gallery_labels, weights=weights)
    summary = dict(paper=PAPER, authors_code=REFERENCE, comparison="E = 144 options plus lossless; expanded = same + 27 ER + 27 EA + 81 ERA",
                   normalization="mean-centered unit Euclidean norm per beat; equivalent to z-score plus full-norm NCC",
                   distance="1 - maximum coefficient-normalized cross-correlation over all 511 nonempty-overlap shifts",
                   constant_query="zero after centering, NCC 0 to all references, gallery-order ties",
                   ties="stable original gallery order", metric="class relevance AP@10; means across classes within patient group, then groups",
                   published_component="SBD distance. Top-10 retrieval, labels, gallery and aggregation are study-specific.",
                   evaluation_alias="val", groups=len(np.unique(groups)), raw_score=raw_score, condition_count=len(rows),
                   train_beats=len(gallery_x), queries=len(raw), distinct_reconstructed_files=len(all_files), distinct_queries=len(unique),
                   device=str(args.device), torch=torch.__version__, numpy=np.__version__, checks=checks,
                   index_sha256=hashlib.sha256(args.index.read_bytes()).hexdigest(),
                   elapsed_seconds=round(time.perf_counter()-start,1))
    (args.out / "retrieval_summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--prepared", type=Path, default=ARCHIVE_ROOT / "data/prepared")
    cli.add_argument("--index", type=Path, default=mixed.INDEX)
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    cli.add_argument("--reference", type=Path, help="Local copy of pinned upstream core.py for additional verification")
    main(cli.parse_args())
