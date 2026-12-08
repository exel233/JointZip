"""Compare saved whole-file task scores at matched budgets and E-frontier quality.

Run without arguments for the three new consumers. --check-legacy independently
compares the selected configuration IDs to all 20 previously published panels.
"""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[3]
OLD = ROOT / "docs/vldb/era_same_file_reanalysis_20261119_v2_artifacts"
METADATA = OLD / "main_existing_files_candidates_5828.csv"
RESULTS = ROOT / "docs/vldb/structured_consumers_20261124"
TOL = 1e-12
BASE = {"E", "lossless"}
STRUCTURAL = ("ER", "EA", "ERA")
VARIANTS = {f"E+{f}": BASE | {f} for f in STRUCTURAL}
VARIANTS["expanded"] = BASE | set(STRUCTURAL)
EXPECTED = {"E": 144, "lossless": 1, "ER": 27, "EA": 27, "ERA": 81}
PANEL = ("dataset", "backend", "task", "metric")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def boolean(value):
    v = str(value).strip().lower()
    require(v in {"true", "1", "higher", "false", "0", "lower"}, f"Invalid direction/flag: {value}")
    return v in {"true", "1", "higher"}


def load_metadata():
    unique = {}
    pools = defaultdict(set)
    for r in read_csv(METADATA):
        cid = r["condition_id"]
        keys = ("dataset", "backend", "family", "epsilon", "rho", "tau", "raw_bytes",
                "full_bytes", "stream_sha256", "reconstruction_sha256", "expanded_pool_member",
                "e_pool_member", "n_windows", "enabled_numerical_pass")
        record = {k: r[k] for k in keys}
        require(unique.setdefault(cid, record) == record, f"Inconsistent metadata: {cid}")
        if boolean(r["expanded_pool_member"]):
            require(boolean(r["e_pool_member"]) == (r["family"] in BASE), cid)
            require(int(r["enabled_numerical_pass"]) == int(r["n_windows"]), cid)
            pools[r["dataset"], r["backend"]].add(cid)
    for group, ids in pools.items():
        require(Counter(unique[c]["family"] for c in ids) == EXPECTED, f"Bad family counts: {group}")
    return unique, pools


@dataclass(frozen=True)
class Point:
    cid: str
    family: str
    size: int
    score: float
    utility: float
    meta: dict


def load_panels(paths, metadata, pools):
    panels = defaultdict(dict)
    specs = {}
    for path in paths:
        rows = read_csv(path)
        require(rows, f"No scores in {path}")
        for r in rows:
            cid = r["condition_id"]
            require(cid in metadata, f"Unknown condition {cid}: {path}")
            meta = metadata[cid]
            key = tuple(r[k] for k in PANEL)
            require((meta["dataset"], meta["backend"]) == key[:2], f"Scored wrong file: {cid}")
            if not boolean(meta["expanded_pool_member"]):
                continue
            higher, raw = boolean(r["higher_is_better"]), float(r["raw_score"])
            original = specs.setdefault(key, (higher, raw))
            require(original[0] == higher and abs(original[1] - raw) <= TOL, f"Inconsistent panel: {key}")
            score = float(r["score"])
            require(math.isfinite(score) and math.isfinite(raw), f"Invalid score: {key}/{cid}")
            require(cid not in panels[key], f"Duplicate score: {key}/{cid}")
            panels[key][cid] = Point(cid, meta["family"], int(meta["full_bytes"]), score,
                                     score if higher else -score, meta)
    outputs = {}
    for key, points in panels.items():
        require(set(points) == pools[key[:2]], f"Missing scored candidates in {key}: {pools[key[:2]] - set(points)}")
        direction, raw = specs[key]
        by_hash = {}
        for p in points.values():
            saved = by_hash.setdefault(p.meta["reconstruction_sha256"], p.score)
            require(abs(saved - p.score) <= TOL, f"Same reconstruction got different scores: {p.cid}")
            if p.family == "lossless":
                require(abs(p.score - raw) <= TOL, f"Lossless differs from Raw: {key}")
        outputs[key] = (list(points.values()), direction, raw)
    tasks = defaultdict(set)
    for ds, backend, task, metric in outputs:
        tasks[ds, task, metric].add(backend)
    require(all(v == {"sz3", "zfp"} for v in tasks.values()), f"Unpaired backends: {tasks}")
    require(outputs, "No expanded candidates were scored")
    return outputs


def representative(points):
    return min(points, key=lambda p: (p.size, p.family not in BASE, p.cid))


def top_quality(points):
    best = max(p.utility for p in points)
    return [p for p in points if p.utility >= best - TOL]


def budget_pick(pool, budget):
    feasible = [p for p in pool if p.size <= budget]
    best = top_quality(feasible)
    pick = representative(best)
    return pick, {p.family for p in best if p.size == pick.size}, {p.family for p in best}


def quality_pick(pool, target):
    feasible = [p for p in pool if p.utility >= target - TOL]
    size = min(p.size for p in feasible)
    cheapest = [p for p in feasible if p.size == size]
    return representative(top_quality(cheapest)), {p.family for p in cheapest}


def frontier(pool):
    by_size = defaultdict(list)
    for p in pool:
        by_size[p.size].append(p)
    best = -math.inf
    result = []
    for size, same in sorted(by_size.items()):
        best_here = max(p.utility for p in same)
        if best_here > best + TOL:
            result.append(representative(top_quality(same)))
        best = max(best, best_here)
    return result


def list_families(families):
    return "|".join(f for f in ("E", "lossless", *STRUCTURAL) if f in families)


def selected(label, p):
    fields = {k: p.meta[k] for k in ("epsilon", "rho", "tau")}
    fields.update(condition_id=p.cid, family=p.family, bytes=p.size,
                  CR=int(p.meta["raw_bytes"]) / p.size, score=p.score)
    return {f"{label}_{k}": v for k, v in fields.items()}


def paired(common, base, joint):
    gap = abs(base.size - joint.size) / max(base.size, joint.size)
    gain = joint.utility - base.utility
    return {**common, **selected("e", base), **selected("joint", joint),
            "utility_gain": gain, "quality_improved": gain > TOL,
            "actual_byte_gap_fraction": gap,
            "size_class": "exact" if base.size == joint.size else "near" if gap <= .01 else "unmatched",
            "byte_saving_fraction": 1 - joint.size / base.size, "CR_multiplier": base.size / joint.size,
            "same_reconstruction": base.meta["reconstruction_sha256"] == joint.meta["reconstruction_sha256"]}


def direct_near_pairs(common, efront, joint_pool):
    """All added candidates vs efficient E points optimal up to the larger actual size.

    This supplemental comparison includes added candidates omitted by the budget
    sweep when another added configuration has better quality. It excludes weak
    E baselines and pairs whose two measured sizes differ by more than 1%.
    """
    rows = []
    for base in efront:
        for p in joint_pool:
            if p.family in BASE or p.utility <= base.utility + TOL:
                continue
            largest = max(p.size, base.size)
            if abs(p.size - base.size) > .01 * largest:
                continue
            if any(other.size <= largest and other.utility > base.utility + TOL for other in efront):
                continue
            rows.append(paired(common, base, p))
    return rows


def family_budget_rows(basic, points, base, min_e_bytes):
    """Compare every family's best score at the very same full-pool byte limit."""
    pools = {variant: [p for p in points if p.family in allowed] for variant, allowed in VARIANTS.items()}
    result = []
    for budget in sorted({p.size for p in points if p.size >= min_e_bytes}):
        baseline = budget_pick(base, budget)[0]
        winner, same_size, best_families = budget_pick(points, budget)
        row = {**basic, "budget_bytes": budget, **selected("e", baseline), **selected("joint", winner),
               "utility_gain": winner.utility - baseline.utility,
               "families_at_best_quality_within_budget": list_families(best_families),
               "families_at_selected_size_and_quality": list_families(same_size)}
        for family in STRUCTURAL:
            p = budget_pick(pools[f"E+{family}"], budget)[0]
            row.update({f"with_{family}_condition_id": p.cid, f"with_{family}_bytes": p.size,
                        f"with_{family}_score": p.score})
        result.append(row)
    return result


def analyze_panel(key, points, higher, raw, tables):
    base = [p for p in points if p.family in BASE]
    efront = frontier(base)
    raw_e, _ = quality_pick(base, raw if higher else -raw)
    basic = dict(zip(PANEL, key))
    basic.update(higher_is_better=higher, raw_score=raw, n_windows=int(base[0].meta["n_windows"]))
    require(all(p.meta["raw_bytes"] == base[0].meta["raw_bytes"] for p in points), f"Raw size mismatch: {key}")
    tables["family_budget_breakpoints"].extend(family_budget_rows(basic, points, base, efront[0].size))
    for variant, permitted in VARIANTS.items():
        pool = [p for p in points if p.family in permitted]
        common = {**basic, "pool": variant}
        pairs = {}
        low_requests = 0
        for budget in sorted({p.size for p in pool}):
            if budget < efront[0].size:
                low_requests += 1
                continue
            e, _, _ = budget_pick(base, budget)
            j, best_at_size, best_any_size = budget_pick(pool, budget)
            require(j.utility >= e.utility - TOL, f"Nested pool worsened under budget: {key}/{budget}")
            pair = (e.cid, j.cid)
            if pair not in pairs:
                pairs[pair] = {**paired(common, e, j), "first_budget_bytes": budget,
                               "last_budget_breakpoint": budget, "breakpoints": 0,
                               "families_at_selected_size_and_quality": list_families(best_at_size),
                               "families_at_best_quality_within_first_budget": list_families(best_any_size)}
            pairs[pair]["last_budget_breakpoint"] = budget
            pairs[pair]["breakpoints"] += 1
        budget_rows = list(pairs.values())
        tables["budget_pairs"].extend(budget_rows)
        quality_rows = []
        for target in efront:
            j, cheapest = quality_pick(pool, target.utility)
            require(j.size <= target.size and j.utility >= target.utility - TOL, f"Quality failure: {key}")
            quality_rows.append({**paired(common, target, j),
                                 "families_at_minimum_target_bytes": list_families(cheapest)})
        tables["quality_targets"].extend(quality_rows)
        raw_joint, tied = quality_pick(pool, raw_e.utility)
        raw_pair = {**paired(common, raw_e, raw_joint), "families_at_minimum_target_bytes": list_families(tied)}
        tables["raw_reference"].append(raw_pair)
        near = [r for r in budget_rows if r["size_class"] != "unmatched" and r["quality_improved"]]
        smaller = [r for r in quality_rows if r["joint_bytes"] < r["e_bytes"]]
        tables["panel_summary"].append({
            **common, "dense_candidates": len(base), "pool_candidates": len(pool),
            "budget_pairs": len(budget_rows), "pool_only_low_breakpoints": low_requests,
            "exact_better": sum(r["size_class"] == "exact" for r in near),
            "near_nonexact_better": sum(r["size_class"] == "near" for r in near),
            "exact_or_near_tied": sum(r["size_class"] != "unmatched" and not r["quality_improved"] for r in budget_rows),
            "unmatched_budget_pairs": sum(r["size_class"] == "unmatched" for r in budget_rows),
            "largest_near_utility_gain": max((r["utility_gain"] for r in near), default=0.),
            "e_frontier_targets": len(quality_rows), "quality_smaller": len(smaller),
            "quality_equal_bytes": len(quality_rows) - len(smaller),
            "largest_quality_byte_saving_fraction": max((r["byte_saving_fraction"] for r in smaller), default=0.),
            "raw_e_bytes": raw_e.size, "raw_joint_bytes": raw_joint.size,
            "raw_e_score": raw_e.score, "raw_joint_score": raw_joint.score,
            "raw_e_CR": raw_pair["e_CR"], "raw_joint_CR": raw_pair["joint_CR"],
            "raw_joint_family": raw_joint.family, "raw_target_families": list_families(tied),
            **{f"quality_smaller_only_{f}": sum(r["families_at_minimum_target_bytes"] == f for r in smaller)
               for f in STRUCTURAL}})
        if variant == "expanded":
            tables["supplemental_direct_near"].extend(direct_near_pairs(common, efront, pool))


def analyze(panels):
    names = ("budget_pairs", "quality_targets", "raw_reference", "panel_summary",
             "family_budget_breakpoints", "supplemental_direct_near")
    tables = {name: [] for name in names}
    for key, (points, higher, raw) in sorted(panels.items()):
        analyze_panel(key, points, higher, raw, tables)
    return tables


def check_legacy(metadata):
    """Check all base-vs-expanded selected condition IDs against the frozen V2 tables."""
    panels = defaultdict(list)
    directions = {}
    raw_scores = {}
    for r in read_csv(METADATA):
        if not boolean(r["expanded_pool_member"]):
            continue
        key = (r["dataset"], r["backend"], "legacy", r["consumer"])
        higher = boolean(r["higher_is_better"])
        score = float(r["score"])
        meta = metadata[r["condition_id"]]
        panels[key].append(Point(r["condition_id"], r["family"], int(r["full_bytes"]), score,
                                 score if higher else -score, meta))
        directions[key] = higher
        if r["family"] == "lossless":
            raw_scores[key] = score
    results = analyze({k: (v, directions[k], raw_scores[k]) for k, v in panels.items()})
    for table, filename, base_field in (
        ("budget_pairs", "budget_unique_selected_pairs.csv", "dense_condition_id"),
        ("quality_targets", "quality_all_dense_frontier_targets.csv", "dense_condition_id"),
        ("raw_reference", "raw_reference_direct_quality_20_reused.csv", "base_condition_id")):
        expected = {(r["dataset"], r["backend"], r["consumer"], r[base_field], r["expanded_condition_id"])
                    for r in read_csv(OLD / filename)}
        actual = {(r["dataset"], r["backend"], r["metric"], r["e_condition_id"], r["joint_condition_id"])
                  for r in results[table] if r["pool"] == "expanded"}
        require(expected == actual, f"Legacy mismatch in {table}: {expected ^ actual}")
        print(f"Legacy {table}: matched {len(expected)} selected pairs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="*", type=Path)
    parser.add_argument("--out", type=Path, default=RESULTS / "comparison")
    parser.add_argument("--check-legacy", action="store_true")
    args = parser.parse_args()
    metadata, pools = load_metadata()
    if args.check_legacy:
        check_legacy(metadata)
        if not args.inputs:
            return
    paths = args.inputs or [RESULTS / f"{name}_scores.csv" for name in ("shape", "temporal", "mixed")]
    panels = load_panels(paths, metadata, pools)
    results = analyze(panels)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in results.items():
        fields = list(rows[0]) if rows else list(results["raw_reference"][0])[:-1]
        with NamedTemporaryFile(dir=args.out, mode="w", encoding="utf-8", newline="", delete=False) as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
            temp = Path(handle.name)
        temp.replace(args.out / f"{name}.csv")
    audit = {"inputs_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [METADATA, *paths]},
             "panels": len(panels), "panel_scores": sum(len(points) for points, _, _ in panels.values()),
             "rows": {k: len(v) for k, v in results.items()}, "quality_tolerance": TOL,
             "near_size_fraction": 0.01, "expected_full_pool": EXPECTED,
             "budget_and_quality_tie_break": "smaller bytes; E/lossless first; lexicographic condition ID",
             "scope": "descriptive measured candidate frontiers on each same whole input file"}
    (args.out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit["rows"]))


if __name__ == "__main__":
    main()
