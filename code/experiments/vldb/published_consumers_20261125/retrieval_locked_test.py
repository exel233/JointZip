"""Evaluate the two validation winners per backend at the Raw-SBD validation target on held-out MIT-BIH."""
import argparse
import csv
import hashlib
import io
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from experiments.vldb.published_consumers_20261125 import retrieval_sbd as sbd


LOCKED = {
    "sz3": ("MITBIH_sz3_L16_E_77b155dea211", "MITBIH_sz3_L16_E_77b155dea211"),
    "zfp": ("MITBIH_zfp_L16_E_7a0fdd5902cc", "MITBIH_zfp_L16_ER_cea671396de3"),
}


def verify_bytes(path, expected_hash, size=None):
    buf = path.read_bytes()
    if hashlib.sha256(buf).hexdigest() != expected_hash or (size is not None and len(buf) != size):
        raise ValueError(f"Incorrect bytes for {path}")
    return buf


def main(args):
    target_file = args.out / "retrieval_raw_reference.csv"
    with target_file.open(encoding="utf-8", newline="") as src:
        validation = {r["backend"]: (r["e_condition_id"], r["joint_condition_id"]) for r in csv.DictReader(src)}
    if validation != LOCKED:
        raise ValueError("Selected IDs differ from original two validation backend comparisons")
    root = args.archive / "data"
    prep_path = root / "PREPARATION.json"
    binding = json.loads((root / "TEST_BINDING.json").read_text())
    prep = json.loads(verify_bytes(prep_path, binding["preparation_sha256"]))
    splits = {}
    source_hashes = {}
    for split in ("train", "val", "test"):
        meta = binding["datasets"]["MITBIH"] if split == "test" else prep["datasets"]["MITBIH"]["splits"][split]
        for item in meta["artifacts"]:
            verify_bytes(root / item["path"], item["sha256"], item["bytes"])
            source_hashes[item["path"]] = item["sha256"]
        splits[split] = sbd.shape.load_split(root / "prepared", "MITBIH", split)
    for left, right in itertools.combinations(splits, 2):
        for col in (2, 3):
            if np.intersect1d(splits[left][col], splits[right][col]).size:
                raise ValueError(f"Group/beat overlap between {left} and {right}")
    gallery, gallery_labels, _, gallery_ids = splits["train"]
    raw, labels, groups, query_ids = splits["test"]
    weights = sbd.retrieval_weights(labels, groups)
    distance = sbd.gallery_distance(sbd.unit_center(gallery), args.device)
    raw_top = sbd.rank_queries(raw, distance)
    raw_score, raw_ap = sbd.score_rankings(raw_top, labels, gallery_labels, weights)
    # Verify that this path exactly reproduces the earlier validation dictionary and Raw rankings.
    with np.load(args.out / "retrieval_rankings.npz") as validation_arrays:
        np.testing.assert_array_equal(gallery_ids, validation_arrays["gallery_ids"])
        np.testing.assert_array_equal(sbd.rank_queries(splits["val"][0], distance), validation_arrays["raw_top10"])

    rows, arrays, per_query = [], [], []
    for cid in dict.fromkeys(i for pair in LOCKED.values() for i in pair):
        folder = args.archive / "results/assembled/test" / cid
        completion = json.loads((folder / "COMPLETE.json").read_text())
        cost = completion["cost"]
        if not (completion["protocol_sha256"] == binding["freeze_token"] and cost["condition_id"] == cid
                and cost["split"] == "TEST" and cost["n_windows"] == cost["enabled_strict_pass"] == len(raw)):
            raise ValueError(f"Incorrect split, condition, or strict-check count for {cid}")
        streams = {n: verify_bytes(folder / n, h) for n, h in completion["files"].items()}
        if (len(streams["stream.jzf"]) != cost["full_bytes"] or
                completion["files"]["stream.jzf"] != cost["stream_sha256"] or
                completion["files"]["decoded.npy"] != cost["reconstruction_sha256"]):
            raise ValueError(f"Test archive hash/accounting mismatch for {cid}")
        restored = np.load(io.BytesIO(streams["decoded.npy"])).reshape(raw.shape)
        top = sbd.rank_queries(restored, distance)
        score, ap = sbd.score_rankings(top, labels, gallery_labels, weights)
        rows.append(dict(condition_id=cid, backend=cost["backend"], family=cost["family"],
                         epsilon=cost["epsilon"], rho=cost["rho"], full_bytes=cost["full_bytes"], raw_bytes=cost["raw_bytes"],
                         CR=cost["CR"], groups=len(np.unique(groups)), queries=len(raw), raw_map10=raw_score, map10=score,
                         exact_top1_count=int(np.sum(top[:, 0] == raw_top[:, 0])),
                         exact_top10_order_count=int(np.sum(np.all(top == raw_top, axis=1))),
                         exact_top10_set_count=int(np.sum(np.all(np.sort(top,axis=1) == np.sort(raw_top,axis=1),axis=1))),
                         stream_sha256=cost["stream_sha256"], reconstruction_sha256=cost["reconstruction_sha256"]))
        arrays.append(top)
        per_query.append(ap)
    sbd.write_rows(args.out / "retrieval_locked_test_scores.csv", rows)
    np.savez_compressed(args.out / "retrieval_locked_test_rankings.npz", top10_indices=np.array(arrays), raw_top10=raw_top,
                        individual_ap=np.array(per_query), raw_ap=raw_ap, conditions=np.array([r["condition_id"] for r in rows]),
                        labels=labels, groups=groups, weights=weights, query_ids=query_ids, gallery_ids=gallery_ids,
                        gallery_labels=gallery_labels)
    info = dict(locked_val_selection=LOCKED, selection_sha256=hashlib.sha256(target_file.read_bytes()).hexdigest(),
                test_binding_sha256=hashlib.sha256((root / "TEST_BINDING.json").read_bytes()).hexdigest(),
                source_sha256=source_hashes, protocol="VAL Raw mAP target, unchanged gallery, no TEST search or retuning",
                groups={k:np.unique(v[2]).tolist() for k,v in splits.items()}, raw_score=raw_score,
                distinct_archive_count=len(rows), query_count=len(raw))
    (args.out / "retrieval_locked_test_audit.json").write_text(json.dumps(info,indent=2)+"\n", encoding="utf-8")
    for row in rows:
        print(row["backend"],row["family"],row["full_bytes"],row["map10"],row["raw_map10"],
              row["exact_top1_count"],row["exact_top10_order_count"],row["exact_top10_set_count"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, default=sbd.shape.ARCHIVE)
    cli.add_argument("--out", type=Path, default=sbd.OUT)
    cli.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    main(cli.parse_args())
