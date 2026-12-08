"""Evaluate only complete, VAL-selected MITBIH pairs on held-out TEST.

Run with --upstream pointing at the pinned, unmodified MiniRocket source.
--panels mlp_sz3 evaluates the MLP pair from the locked archive manifest.
"""
import argparse
import csv
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch

from experiments.vldb.published_consumers_20261125 import mlp_wang as mlp
from experiments.vldb.published_consumers_20261125 import shape_minirocket as rocket

LOCKED = {
    "mlp_sz3": ("MITBIH_sz3_L16_E_73411254c86f", "MITBIH_sz3_L16_ER_94f9aa031fb3"),
    "minirocket_sz3": ("MITBIH_sz3_L16_E_f7fe5c5d42f9", "MITBIH_sz3_L16_EA_1ec440a97d03"),
    "minirocket_zfp": ("MITBIH_zfp_L16_E_9ae492a696e9", "MITBIH_zfp_L16_EA_c889a749290c"),
}
BINDING_SHA = "b1af6749e69909ad8bbea83bd68b151e2033c1b20fa3efb79d10af1231c4502a"


def decode_record(record, cid, expected_shape, family, binding):
    path = Path(record["reconstruction_path"]).parent
    expected_hash = binding["datasets"]["MITBIH"]["artifacts"][0]["sha256"]
    if (path.name != cid or record["val_condition_id"] != cid
        or Path(record["stream_path"]) != path/"stream.jzf"
        or record["consumer"].lower() != family or record["test_binding_sha256"] != BINDING_SHA
        or record["test_values_sha256"] != expected_hash or record["protocol_sha256"] != binding["freeze_token"]):
        raise ValueError(f"Archive manifest does not match the locked panel for {cid}")
    meta = json.loads((path/"COMPLETE.json").read_text(encoding="utf-8"))
    cost = meta["cost"]
    stream = (path/"stream.jzf").read_bytes()
    recon = (path/"decoded.npy").read_bytes()
    if (cost["condition_id"] != cid or cost["split"] != "TEST" or cost["dataset"] != "MITBIH"
        or int(cost["full_bytes"]) != len(stream) or int(cost["n_windows"]) != expected_shape[0]
        or int(cost["enabled_numerical_pass"]) != expected_shape[0]
        or hashlib.sha256(stream).hexdigest() != cost["stream_sha256"]
        or hashlib.sha256(recon).hexdigest() != cost["reconstruction_sha256"]
        or int(record["full_bytes"]) != len(stream) or int(record["n_groups"]) != 11
        or int(record["n_windows"]) != expected_shape[0]
        or any(cost[key]!=record[key] for key in ("reconstruction_sha256","stream_sha256","backend","family"))):
        raise ValueError(f"Invalid source or cost for {cid}")
    decoded = np.load(io.BytesIO(recon), allow_pickle=False)
    if decoded.dtype != np.float32 or not np.isfinite(decoded).all():
        raise ValueError(f"Invalid Float32 reconstruction for {cid}")
    return decoded.reshape(expected_shape), cost, path


def mlp_models():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(4)
    models = []
    for seed in mlp.SEEDS:
        path = mlp.OUT/f"mlp_frozen_seed{seed}.pt"
        state = torch.load(path, weights_only=True, map_location="cpu")
        classes = state["classes"].numpy()
        model = mlp.build_network(state["input_length"], len(classes)).to(device)
        model.load_state_dict(state["state_dict"])
        model.eval()
        models.append((model, classes, state["train_mean"], state["train_std"]))

    def run(x):
        results = []
        for model,classes,mu,sigma in models:
            a = torch.as_tensor(((x.astype("f8")-mu)/sigma).astype("f4"), device=device)
            results.append(mlp.predict(model,a,classes))
        return np.stack(results)

    return run, mlp.SEEDS


def rocket_model(upstream):
    if upstream is None or rocket.digest(upstream.read_bytes()) != rocket.CODE_SHA:
        raise ValueError("Provide the original pinned MiniRocket source via --upstream")
    sys.path.insert(0,str(upstream.resolve().parent))
    import minirocket
    if Path(minirocket.__file__).resolve()!=upstream.resolve():
        raise ValueError("Loaded a different MiniRocket implementation")
    rocket.numba.set_num_threads(min(6,rocket.numba.config.NUMBA_NUM_THREADS))
    with np.load(mlp.OUT/"shape_frozen_MITBIH.npz") as data:
        params=tuple(data[k] for k in ("dilations","features_per_dilation","biases"))
        coef,intercept,classes=(data[k] for k in ("coefficients","intercept","classes"))
    if len(classes)<3 or len(coef)!=len(classes):
        raise ValueError("Expected a multiclass frozen RidgeClassifier")

    def run(x):
        features=minirocket.transform(np.ascontiguousarray(x,dtype="f4"),params)
        return classes[(features@coef.T+intercept).argmax(axis=1)][None,:]

    return run, (rocket.SEED,)


def confirm_model(predict, raw, family, ids):
    cached=mlp.OUT/("mlp_predictions_MITBIH.npz" if family=="mlp"
                    else "shape_predictions_MITBIH.npz")
    with np.load(cached) as z:
        raw_predictions=z["raw_predictions"]
        if family!="mlp":
            raw_predictions=raw_predictions[None,:]
        if not np.array_equal(predict(raw),raw_predictions):
            raise ValueError("Frozen weights disagree with published validation predictions")
        ordered=z["ordered_condition_ids" if family=="mlp" else "condition_ids"].tolist()
        for cid in ids:
            i=ordered.index(cid)
            expected=z["predictions"][:,i] if family=="mlp" else z["predictions"][i][None,:]
            row=next(r for r in rocket.shape.archived_candidates(rocket.shape.INDEX) if r["condition_id"]==cid)
            path=mlp.shape.ARCHIVE/"results"/row["reconstruction_path"].split("/results/",1)[1]
            content=path.read_bytes()
            if hashlib.sha256(content).hexdigest()!=row["reconstruction_sha256"]:
                raise ValueError(f"Incorrect VAL reconstruction for {cid}")
            actual=predict(np.load(io.BytesIO(content),allow_pickle=False).reshape(raw.shape))
            if not np.array_equal(expected,actual):
                raise ValueError(f"Frozen model did not reproduce VAL for {cid}")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream",type=Path)
    parser.add_argument("--panels",nargs="+",choices=LOCKED,default=list(LOCKED))
    parser.add_argument("--manifest",type=Path,default=mlp.OUT/"shape_locked_test_archives.csv")
    parser.add_argument("--output",type=Path,default=mlp.OUT)
    args=parser.parse_args()
    protocol=json.loads((mlp.OUT/"mlp_locked_test_protocol.json").read_bytes())
    data=mlp.shape.ARCHIVE/"data/prepared"
    binding_bytes=(data.parent/"TEST_BINDING.json").read_bytes()
    if hashlib.sha256(binding_bytes).hexdigest()!=BINDING_SHA:
        raise ValueError("Held-out TEST binding changed")
    binding=json.loads(binding_bytes)
    for rec in binding["datasets"]["MITBIH"]["artifacts"]:
        payload=(data.parent/rec["path"]).read_bytes()
        if len(payload)!=rec["bytes"] or hashlib.sha256(payload).hexdigest()!=rec["sha256"]:
            raise ValueError(f"TEST split changed: {rec['path']}")
    with args.manifest.open(newline="") as src:
        manifest={row["condition_id"]:row for row in csv.DictReader(src)}
    raw,labels,groups,query_ids=mlp.shape.load_split(data,"MITBIH","test")
    val,_,val_groups,_=mlp.shape.load_split(data,"MITBIH","val")
    _,_,train_groups,_=mlp.shape.load_split(data,"MITBIH","train")
    if len(groups)!=704 or len(np.unique(groups))!=11 or np.intersect1d(groups,np.r_[train_groups,val_groups]).size:
        raise ValueError("Unexpected TEST cohort or train/validation subject overlap")
    args.output.mkdir(exist_ok=True,parents=True)
    for panel in args.panels:
        ids=LOCKED[panel]
        family=panel.split("_")[0]
        frozen=protocol["panels"][panel]["validation_points"]
        if [r["condition_id"] for r in frozen]!=list(ids):
            raise ValueError(f"{panel}: validation configuration IDs changed")
        for r in frozen:
            row=manifest[r["condition_id"]]
            if (int(r["full_bytes"])!=int(row["val_bytes"]) or r["family"]!=row["family"]
                or any(float(r[k])!=float(row[k]) for k in ("epsilon","rho","tau"))):
                raise ValueError(f"{panel}: validation parameters changed")
        names=([f"mlp_frozen_seed{s}.pt" for s in mlp.SEEDS] if family=="mlp"
               else ["shape_frozen_MITBIH.npz"])
        if any(hashlib.sha256((mlp.OUT/name).read_bytes()).hexdigest()!=protocol["models"][name]
               for name in names):
            raise ValueError(f"{panel}: frozen model changed")
        files=[decode_record(manifest[cid],cid,raw.shape,family,binding) for cid in ids]
        predict,seeds=mlp_models() if family=="mlp" else rocket_model(args.upstream)
        confirm_model(predict,val,family,ids)
        raw_pred=predict(raw)
        rows=[]
        group_rows=[]
        preds={}
        for cid,(x,cost,path) in zip(ids,files):
            predicted=predict(x)
            preds[cid]=predicted
            row={k:cost[k] for k in ("condition_id","backend","family","epsilon","rho","tau",
                                      "full_bytes","raw_bytes","reconstruction_sha256","stream_sha256")}
            row.update(panel=panel,split="TEST",queries=len(raw),groups=len(np.unique(groups)),
                       complete_record=str(path))
            ba,raw_ba=[],[]
            for seed,p,q in zip(seeds,predicted,raw_pred):
                ba.append(mlp.shape.evaluate_accuracy(p,labels,groups))
                raw_ba.append(mlp.shape.evaluate_accuracy(q,labels,groups))
                row[f"BA_{seed}"]=ba[-1]
                row[f"Raw_BA_{seed}"]=raw_ba[-1]
                for group in np.unique(groups):
                    mask=groups==group
                    group_rows.append(dict(panel=panel,condition_id=cid,seed=seed,group=group,
                                           n=int(mask.sum()),BA=mlp.shape.evaluate_accuracy(p[mask],labels[mask],groups[mask]),
                                           Raw_BA=mlp.shape.evaluate_accuracy(q[mask],labels[mask],groups[mask])))
            row.update(mean_BA=np.mean(ba),mean_raw_BA=np.mean(raw_ba))
            rows.append(row)
        common=args.output/f"mlp_locked_test_{panel}"
        mlp.write_rows(common.with_suffix(".csv"),rows)
        mlp.write_rows(common.with_name(common.name+"_groups.csv"),group_rows)
        by_group=[]
        for group in np.unique(groups):
            means=[np.mean([r["BA"] for r in group_rows if r["condition_id"]==cid and r["group"]==group])
                   for cid in ids]
            by_group.append(dict(panel=panel,group=group,E_mean_BA=means[0],joint_mean_BA=means[1],
                                 delta_BA=means[1]-means[0]))
        mlp.write_rows(common.with_name(common.name+"_group_deltas.csv"),by_group)
        deltas=np.asarray([r["delta_BA"] for r in by_group])
        leave_one_out=(deltas.sum()-deltas)/(len(deltas)-1)
        compare=dict(panel=panel,E_id=ids[0],joint_id=ids[1],E_bytes=rows[0]["full_bytes"],
                     joint_bytes=rows[1]["full_bytes"],E_BA=rows[0]["mean_BA"],joint_BA=rows[1]["mean_BA"],
                     delta_BA=deltas.mean(),groups_better=int(sum(deltas>1e-12)),
                     groups_tied=int(sum(abs(deltas)<=1e-12)),groups_worse=int(sum(deltas< -1e-12)),
                     leave_one_group_out_min_delta_BA=leave_one_out.min(),
                     leave_one_group_out_max_delta_BA=leave_one_out.max())
        mlp.write_rows(common.with_name(common.name+"_comparison.csv"),[compare])
        np.savez_compressed(common.with_suffix(".npz"),**preds,raw_predictions=raw_pred,
                            seeds=seeds,query_ids=query_ids,labels=labels,groups=groups)
        print(panel,[(r["full_bytes"],r["mean_BA"],r["mean_raw_BA"]) for r in rows],flush=True)


if __name__=="__main__":
    main()
