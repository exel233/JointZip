"""Reproduce the fixed 100-epoch Wang et al. MLP archival comparison.

Run python -m experiments.vldb.published_consumers_20261125.mlp_wang .
"""
import argparse
import copy
import csv
import hashlib
import io
import json
import os
import platform
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch import nn

from experiments.vldb.structured_consumers_20261124 import shape, compare_results

OUT = shape.ROOT / "docs/vldb/published_consumers_20261125"
SEEDS = (42, 43, 44)
EPOCHS = 100
TASK = "wang_mlp_100epochs"
ORIGINAL_CODE = "https://github.com/cauchyturing/UCR_Time_Series_Classification_Deep_Learning_Baseline/blob/3ecc8971fa768bd01ada7f3a613688255e6256c2/MLP.py"


def build_network(length, n_classes):
    net = nn.Sequential(nn.Dropout(0.1), nn.Linear(length, 500), nn.ReLU(),
                        nn.Dropout(0.2), nn.Linear(500, 500), nn.ReLU(),
                        nn.Dropout(0.2), nn.Linear(500, 500), nn.ReLU(),
                        nn.Dropout(0.3), nn.Linear(500, n_classes))
    for layer in net:
        if isinstance(layer, nn.Linear):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
    return net


def fit(x, y, n_classes, seed):
    torch.manual_seed(seed)
    model = build_network(x.shape[1], n_classes).to(x.device)
    optimizer = torch.optim.Adadelta(model.parameters(), lr=0.1, rho=0.95, eps=1e-8, foreach=True)
    loss_fn = nn.CrossEntropyLoss()
    best_loss = float("inf")
    best_epoch = 0
    best_weights = None
    batch = min(len(x)//10,16)
    for epoch in range(1, EPOCHS+1):
        losses = []
        for idx in torch.randperm(len(x), device=x.device).split(batch):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x[idx]), y[idx])
            loss.backward()
            optimizer.step()
            losses.append(loss.detach() * len(idx))
        mean_loss = (torch.stack(losses).sum() / len(x)).item()
        if mean_loss < best_loss:
            best_loss, best_epoch = mean_loss, epoch
            best_weights = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_weights)
    model.eval()
    return model, {"best_train_loss": best_loss, "epoch": best_epoch, "seed": seed}


def write_rows(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def predict(model, x, classes):
    with torch.inference_mode():
        return classes[torch.cat([model(b).argmax(dim=1) for b in x.split(512)]).cpu().numpy()]


def score_dataset(dataset, candidates, archive, out, device):
    data = archive / "data/prepared"
    x_train, y_train, train_groups, train_ids = shape.load_split(data, dataset, "train")
    raw, labels, groups, query_ids = shape.load_split(data, dataset, "val")
    if np.intersect1d(train_ids,query_ids).size or np.intersect1d(train_groups,groups).size:
        raise ValueError(f"{dataset}: overlapping train and evaluation IDs or groups")
    mu, sigma = float(x_train.mean(dtype="f8")), float(x_train.std(dtype="f8"))

    def normalized(a):
        return torch.as_tensor(((a.astype(np.float64)-mu)/sigma).astype("f4"),device=device)

    classes, mapped = np.unique(y_train, return_inverse=True)
    x = normalized(x_train)
    y = torch.as_tensor(mapped,device=device,dtype=torch.long)
    unique = {}
    positions = {}
    for r in candidates:
        sha = r["reconstruction_sha256"]
        path = archive / "results" / r["reconstruction_path"].split("/results/",1)[1]
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest()!=sha:
            raise ValueError("Reconstruction digest mismatch")
        if sha not in positions:
            decoded = np.load(io.BytesIO(content),allow_pickle=False).reshape(raw.shape)
            if decoded.dtype!=np.float32 or not np.isfinite(decoded).all():
                raise ValueError("Expected finite Float32 queries")
            positions[sha] = [unique.setdefault(w.tobytes(),len(unique)) for w in decoded]
    ws = normalized(np.frombuffer(b"".join(unique),dtype="f4").reshape(-1,raw.shape[1]))
    raw_tensor = normalized(raw)
    all_predictions,raw_predictions,training = [],[],[]
    for seed in SEEDS:
        model, state = fit(x,y,len(classes),seed)
        if dataset == "MITBIH":
            torch.save({
                "state_dict": {key: value.detach().cpu() for key,value in model.state_dict().items()},
                "classes": torch.as_tensor(classes), "train_mean": mu, "train_std": sigma,
                "input_length": raw.shape[1], "seed": seed, "selected_epoch": state["epoch"],
            }, out/f"mlp_frozen_seed{seed}.pt")
        p = predict(model,ws,classes)
        all_predictions.append(np.stack([p[positions[r["reconstruction_sha256"]]] for r in candidates]))
        raw_predictions.append(predict(model,raw_tensor,classes))
        training.append(state)
        print(f"{dataset} seed {seed}: trained and scored",flush=True)
    all_predictions = np.stack(all_predictions)
    raw_predictions = np.stack(raw_predictions)
    raw_scores = [shape.evaluate_accuracy(p,labels,groups) for p in raw_predictions]
    scored = []
    for i,r in enumerate(candidates):
        preds = all_predictions[:,i]
        scores = [shape.evaluate_accuracy(p,labels,groups) for p in preds]
        if r["family"]=="lossless" and not np.array_equal(preds,raw_predictions):
            raise ValueError("Lossless predictions differed from original")
        rec = {k:r[k] for k in shape.ARCHIVE_COLUMNS}
        rec.update(task=TASK,metric="balanced_accuracy",score=float(np.mean(scores)),
                   raw_score=float(np.mean(raw_scores)), higher_is_better=True)
        for seed,score,raw_score in zip(SEEDS,scores,raw_scores):
            rec[f"ba_seed_{seed}"]=score
            rec[f"raw_ba_seed_{seed}"]=raw_score
        scored.append(rec)
    np.savez_compressed(out/f"mlp_predictions_{dataset}.npz", seeds=SEEDS,
                        ordered_condition_ids=[r["condition_id"] for r in candidates],
                        predictions=all_predictions,raw_predictions=raw_predictions,labels=labels,
                        groups=groups,query_ids=query_ids,train_ids=train_ids)
    return scored,dict(train=len(x),queries=len(raw),groups=len(np.unique(groups)),
                       mean=mu,std=sigma,raw_ba=raw_scores,training=training)


def selected_original_pairs(rows, comparison, previous_task):
    pairs = [r for r in compare_results.read_csv(comparison) if
             r["dataset"]=="MITBIH" and r["task"]==previous_task and r["pool"]=="expanded"
             and int(r["joint_bytes"])<int(r["e_bytes"])]
    if len(pairs)!=2:
        raise ValueError("Expected the two reported heartbeat classification comparisons")
    results=[]
    by_id={r["condition_id"]:r for r in rows}
    for pair in pairs:
        a,b=by_id[pair["e_condition_id"]],by_id[pair["joint_condition_id"]]
        record=dict(dataset=a["dataset"],backend=a["backend"],e_id=a["condition_id"],
                    joint_id=b["condition_id"],family=b["family"],e_bytes=a["full_bytes"],
                    joint_bytes=b["full_bytes"],e_mean=a["score"],joint_mean=b["score"])
        for seed in SEEDS:
            record[f"e_ba_{seed}"]=a[f"ba_seed_{seed}"]
            record[f"joint_ba_{seed}"]=b[f"ba_seed_{seed}"]
        results.append(record)
    return results


def seed_frontiers(raw_panels, scores_by_id):
    results = []
    for seed in SEEDS:
        seed_panels = {}
        for key,(points,higher,_) in raw_panels.items():
            seed_points = []
            for point in points:
                row = scores_by_id[point.cid]
                score = float(row[f"ba_seed_{seed}"])
                seed_points.append(compare_results.Point(point.cid, point.family, point.size,
                                                         score, score, point.meta))
            raw_score = float(scores_by_id[points[0].cid][f"raw_ba_seed_{seed}"])
            seed_panels[key] = seed_points, higher, raw_score
        tables = compare_results.analyze(seed_panels)
        results.extend(dict(seed=seed, **r) for r in tables["panel_summary"] if r["pool"]=="expanded")
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,default=shape.ARCHIVE)
    parser.add_argument("--output",type=Path,default=OUT)
    args=parser.parse_args()
    out=args.output
    out.mkdir(exist_ok=True,parents=True)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(4)
    rows=[]
    details={}
    cand=shape.archived_candidates(shape.INDEX)
    for dataset in shape.DATASETS:
        selected=[r for r in cand if r["dataset"]==dataset]
        scored,details[dataset]=score_dataset(dataset,selected,args.archive,out,device)
        rows.extend(scored)
        write_rows(out/f"mlp_scores_{dataset}.csv",scored)
        print(dataset,details[dataset],flush=True)
    write_rows(out/"mlp_scores.csv",rows)
    canonical,pools=compare_results.load_metadata()
    panels=compare_results.load_panels([out/"mlp_scores.csv"],canonical,pools)
    tables=compare_results.analyze(panels)
    for table in ("panel_summary","quality_targets","budget_pairs","raw_reference"):
        write_rows(out/f"mlp_{table}.csv",[r for r in tables[table] if r["pool"]=="expanded"])
    write_rows(out/"mlp_seed_frontiers.csv",seed_frontiers(panels,{r["condition_id"]:r for r in rows}))
    write_rows(out/"mlp_original_pairs.csv",selected_original_pairs(
        rows,shape.OUTPUT/"comparison/quality_targets.csv",shape.TASK))
    minirocket_table=OUT/"shape_quality_targets.csv"
    if minirocket_table.exists():
        write_rows(out/"mlp_minirocket_pairs.csv",selected_original_pairs(
            rows,minirocket_table,"minirocket_classification"))
    metadata=dict(original_paper="https://doi.org/10.1109/IJCNN.2017.7966039",original_code=ORIGINAL_CODE,
                  implementation="PyTorch port using final linear logits and fused log-softmax cross-entropy.",
                  epochs=EPOCHS,original_epochs=5000, batch_size=16, seed=list(SEEDS),
                  architecture="input dropout .1, three 500-unit ReLU hidden layers with subsequent dropout .2/.2/.3, softmax classification via cross entropy",
                  training="Glorot uniform, zero biases, plain cross entropy, Adadelta(lr=.1,rho=.95,eps=1e-8) per paper; smallest training loss among 100 epochs",
                  score="within each original evaluation group macro-recall over represented labels, then group mean, then arithmetic mean of three seed scores, no ensembling",
                  validation="No reconstruction or evaluation score used to train, adjust settings, or select checkpoints",
                  numpy=np.__version__,torch=torch.__version__,cuda=torch.version.cuda,
                  python=platform.python_version(),device=torch.cuda.get_device_name(0) if device.type=="cuda" else "CPU",
                  index_sha256=hashlib.sha256(shape.INDEX.read_bytes()).hexdigest(),datasets=details)
    (out/"mlp_protocol.json").write_text(json.dumps(metadata,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
