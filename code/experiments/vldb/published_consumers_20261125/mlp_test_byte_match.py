"""Compare each locked structural TEST file with every archived E file within 1% in bytes."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from experiments.vldb.era_joint_search_20261117.paths import ARCHIVE_ROOT

import numpy as np

from experiments.vldb.published_consumers_20261125 import mlp_locked_test as locked

ARCHIVES = (locked.mlp.shape.ARCHIVE, ARCHIVE_ROOT.with_name("JointZip_published_locked_test_20261125"))


def existing_costs(protocol_hash):
    costs = {}
    for root in ARCHIVES:
        for path in (root/"results/assembled/test").glob("MITBIH_*/COMPLETE.json"):
            record = json.loads(path.read_bytes())
            cost = record["cost"]
            if cost["family"] not in ("E", "native_E"):
                continue
            cid = cost["condition_id"]
            stream = (path.parent/"stream.jzf").read_bytes()
            if (path.parent.name != cid or cost["split"] != "TEST" or cost["dataset"] != "MITBIH"
                or int(cost["n_windows"]) != 704 or int(cost["enabled_numerical_pass"]) != 704
                or record["protocol_sha256"] != protocol_hash or cost["full_bytes"] != len(stream)
                or hashlib.sha256(stream).hexdigest() != cost["stream_sha256"]):
                raise ValueError(f"{path}: invalid complete-file metadata")
            if cid in costs and costs[cid][0] != cost:
                raise ValueError(f"{cid}: conflicting archival copies")
            costs[cid] = (cost, path.parent)
    return costs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panels", nargs="+", choices=locked.LOCKED, default=list(locked.LOCKED))
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--manifest", type=Path, default=locked.mlp.OUT/"shape_locked_test_archives.csv")
    args = parser.parse_args()
    out = locked.mlp.OUT
    with args.manifest.open(newline="") as src:
        registered = {r["condition_id"]:r for r in csv.DictReader(src)}
    protocols = {r["protocol_sha256"] for r in registered.values()}
    if len(protocols)!=1:
        raise ValueError("Inconsistent frozen TEST protocol hashes")
    costs = existing_costs(protocols.pop())
    for panel in args.panels:
        inputs = locked.LOCKED[panel]
        joint = registered[inputs[1]]
        size = int(joint["full_bytes"])
        backend = joint["backend"]
        rows = []
        for cid,(c,path) in sorted(costs.items()):
            if c["backend"] != backend:
                continue
            gap = abs(c["full_bytes"] - size)
            maximum = max(size, c["full_bytes"])
            rows.append(dict(panel=panel, structural_id=inputs[1], structural_bytes=size, e_id=cid,
                             e_family=c["family"], e_bytes=c["full_bytes"], absolute_gap=gap,
                             gap_fraction=gap/maximum, eligible=100*gap<=maximum))
        prefix = out/f"mlp_test_byte_match_{panel}"
        locked.mlp.write_rows(prefix.with_name(prefix.name+"_inventory.csv"),rows)
        matches = [r for r in rows if r["eligible"]]
        summary = dict(panel=panel, structural_id=inputs[1],structural_bytes=size,
                       archived_framework_E=sum(r["e_family"]=="E" for r in rows),
                       archived_native_E=sum(r["e_family"]=="native_E" for r in rows),
                       matches_framework_E=sum(r["e_family"]=="E" for r in matches),
                       matches_native_E=sum(r["e_family"]=="native_E" for r in matches))
        locked.mlp.write_rows(prefix.with_name(prefix.name+"_summary.csv"),[summary])
        print(panel, "archived E-only:", len(rows), "within 1%:", len(matches), flush=True)
        if not matches:
            continue
        data = locked.mlp.shape.ARCHIVE/"data/prepared"
        binding_data = (data.parent/"TEST_BINDING.json").read_bytes()
        if hashlib.sha256(binding_data).hexdigest() != locked.BINDING_SHA:
            raise ValueError("Held-out TEST binding changed")
        binding = json.loads(binding_data)
        family = panel.split("_")[0]
        predict,seeds = locked.mlp_models() if family=="mlp" else locked.rocket_model(args.upstream)
        with np.load(out/f"mlp_locked_test_{panel}.npz") as locked_preds:
            labels, groups = locked_preds["labels"],locked_preds["groups"]
            joint_pred = locked_preds[inputs[1]]
            query_ids = locked_preds["query_ids"]
            raw_pred = locked_preds["raw_predictions"]
        def group_scores(predictions):
            return np.array([[locked.mlp.shape.evaluate_accuracy(p[groups==g],labels[groups==g],groups[groups==g])
                              for g in np.unique(groups)] for p in predictions])
        joint_ba = group_scores(joint_pred)
        scores = []
        patient_scores = []
        preds = {}
        val,_,_,_ = locked.mlp.shape.load_split(data,"MITBIH","val")
        locked.confirm_model(predict,val,family,inputs)
        for r in matches:
            cid = r["e_id"]
            cost, path = costs[cid]
            row = {**cost, "val_condition_id":cid, "consumer":family, "test_binding_sha256":locked.BINDING_SHA,
                   "test_values_sha256":joint["test_values_sha256"],"protocol_sha256":joint["protocol_sha256"],
                   "n_groups":11, "reconstruction_path":str(path/"decoded.npy"), "stream_path":str(path/"stream.jzf")}
            decoded,_,_ = locked.decode_record(row,cid,(704,256),family,binding)
            preds[cid] = predict(decoded)
            e_ba = group_scores(preds[cid])
            deltas = (joint_ba-e_ba).mean(axis=0)
            for i,g in enumerate(np.unique(groups)):
                patient_scores.append(dict(panel=panel,structural_id=inputs[1],e_id=cid,group=g,
                                           e_BA=e_ba[:,i].mean(),structural_BA=joint_ba[:,i].mean(),
                                           delta_BA=deltas[i]))
            scores.append(dict(**r,e_BA=e_ba.mean(),structural_BA=joint_ba.mean(),delta_BA=deltas.mean(),
                               e_reconstruction_sha256=cost["reconstruction_sha256"],
                               structural_reconstruction_sha256=joint["reconstruction_sha256"],
                               identical_reconstructions=cost["reconstruction_sha256"]==joint["reconstruction_sha256"],
                               identical_predictions=int(np.count_nonzero(preds[cid]==joint_pred)),
                               total_predictions=int(joint_pred.size),
                               groups_better=int(sum(deltas>1e-12)),groups_tied=int(sum(abs(deltas)<=1e-12)),
                               groups_worse=int(sum(deltas < -1e-12)),
                               **{f"e_BA_{s}":ba for s,ba in zip(seeds,e_ba.mean(axis=1))},
                               **{f"structural_BA_{s}":ba for s,ba in zip(seeds,joint_ba.mean(axis=1))}))
        locked.mlp.write_rows(prefix.with_name(prefix.name+"_scores.csv"),scores)
        locked.mlp.write_rows(prefix.with_name(prefix.name+"_groups.csv"),patient_scores)
        np.savez_compressed(prefix.with_suffix(".npz"),**preds,**{inputs[1]:joint_pred},seeds=seeds,
                            query_ids=query_ids,labels=labels,groups=groups,raw_predictions=raw_pred)
        print(scores, flush=True)


if __name__=="__main__":
    main()
