"""Reconstruct Table 6 from measured complete-file scores and audit optional checks."""
import csv
from collections import Counter
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results/selectable_constraints"
POOL = {"E": 144, "lossless": 1, "ER": 27, "EA": 27, "ERA": 81}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def require(value, message):
    if not value:
        raise ValueError(message)


def best_at_budget(pool, budget):
    return min((r for r in pool if int(r["full_bytes"]) <= budget),
               key=lambda r: (-float(r["score"]), int(r["full_bytes"]), r["condition_id"]))


def smallest_at_target(pool, target):
    return min((r for r in pool if float(r["score"]) >= target - 1e-12),
               key=lambda r: (int(r["full_bytes"]), -float(r["score"]), r["condition_id"]))


def weakshape():
    expected = {
        ("MLP", "sz3"): (4470, 4463, 4470, 0.65625, 16148, 4470),
        ("MiniRocket", "sz3"): (10928, 10928, 10922, 115/128, 15313, 10922),
        ("MiniRocket", "zfp"): (None, None, None, None, 12931, 9012),
    }
    winners = {}
    for model, table in [("MLP", "mlp_scores.csv"), ("MiniRocket", "shape_scores.csv")]:
        rows = read_csv(TABLES / "published" / table)
        for backend in ("sz3", "zfp"):
            panel = [r for r in rows if r["dataset"] == "WeakShape" and r["backend"] == backend]
            require(Counter(r["family"] for r in panel) == POOL, f"Incomplete {model}/{backend}")
            require(len({r["condition_id"] for r in panel}) == len(panel), "Duplicate condition")
            e = [r for r in panel if r["e_pool_member"] == "True"]
            require(len(e) == 145 and all(r["expanded_pool_member"] == "True" for r in panel),
                    "Unexpected pool membership")
            targets = {float(r["raw_score"]) for r in panel}
            require(len(targets) == 1, "Uncompressed accuracy differs across candidates")
            target = targets.pop()
            small = [smallest_at_target(arm, target) for arm in (e, panel)]
            sizes = tuple(int(r["full_bytes"]) for r in small)
            print(f"{model}/{backend} target BA {100*target:.4f}%: {sizes[0]} / {sizes[1]} bytes")
            if (model, backend) not in expected:
                continue
            budget, dense_size, joint_size, dense_score, target_dense, target_joint = expected[model, backend]
            require(sizes == (target_dense, target_joint), "Table 6 target sizes changed")
            for r in small:
                winners[r["condition_id"]] = r
            if budget is not None:
                a, b = [best_at_budget(arm, budget) for arm in (e, panel)]
                require((int(a["full_bytes"]), int(b["full_bytes"])) == (dense_size, joint_size),
                        "Table 6 budget sizes changed")
                require(abs(float(a["score"])-dense_score) < 1e-10 and float(b["score"]) == 1,
                        "Table 6 budget scores changed")
                print(f"  budget {budget}: BA {100*float(a['score']):.4f}% / {100*float(b['score']):.4f}%")
                for r in (a, b):
                    winners[r["condition_id"]] = r
    for name, row in winners.items():
        data = (TABLES / "weakshape_streams" / (name + ".jzf")).read_bytes()
        require(len(data) == int(row["full_bytes"]) and hashlib.sha256(data).hexdigest() == row["stream_sha256"],
                f"Stored stream mismatch: {name}")
    print(f"Verified the sizes and SHA-256 digests of {len(winners)} distinct selected synthetic files.")


def optional_checks():
    rows = (read_csv(TABLES / "no_e_pilot/encodings.csv") +
            read_csv(TABLES / "no_e_temporal/encodings.csv"))
    rows = [r for r in rows if not r["epsilon"]]
    rows.extend(read_csv(TABLES / "ra_pilot/scores.csv"))
    require(Counter(r["family"] for r in rows) == {"R": 8, "A": 8, "RA": 2},
            "Unexpected E-disabled roster")
    for r in rows:
        require(not r["epsilon"], "Point-error bound present")
        if "R" in r["family"]:
            require(float(r["min_R"]) >= float(r["rho"]), "Selected Pearson threshold failed")
        if "A" in r["family"]:
            require(float(r["max_A"]) <= float(r["tau"]), "Selected ACF threshold failed")
    print("Verified the recorded selected bounds on 18 E-disabled files.")


if __name__ == "__main__":
    weakshape()
    optional_checks()

