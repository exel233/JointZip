"""Compare newly assembled R-only and A-only files with the two older measured pools."""
import csv
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

if __package__:
    from . import compare_results as comp
else:
    import compare_results as comp


PILOTS = [
    comp.RESULTS / "no_e_pilot" / "pilot_scores.csv",
    comp.RESULTS / "no_e_pilot" / "mixed_scores.csv",
    comp.RESULTS / "no_e_temporal" / "no_e_temporal_scores.csv",
]


def compare_one(row, score, higher, pool):
    size = int(row["full_bytes"])
    utility = score if higher else -score
    affordable = any(p.size <= size for p in pool)
    target_reachable = max(p.utility for p in pool) >= utility - comp.TOL
    budget_winner = comp.budget_pick(pool, size)[0] if affordable else None
    quality_winner = comp.quality_pick(pool, utility)[0] if target_reachable else None
    quality_gap = utility - budget_winner.utility if affordable else None
    cheaper_legacy = target_reachable and quality_winner.size < size
    better_legacy = affordable and quality_gap < -comp.TOL
    if cheaper_legacy or better_legacy:
        status = "dominated_by_existing"
    elif affordable and abs(quality_gap) <= comp.TOL:
        status = "matches_existing_frontier"
    else:
        status = "extends_existing_frontier"
    # Independent dominance check, including ties at the existing complete-file size.
    weakly_dominating = [p for p in pool if p.size <= size and p.utility >= utility - comp.TOL]
    strict = [p for p in weakly_dominating if p.size < size or p.utility > utility + comp.TOL]
    expected = ("dominated_by_existing" if strict else "matches_existing_frontier"
                if weakly_dominating else "extends_existing_frontier")
    comp.require(expected == status, f"Dominance mismatch: {row['condition_id']}")
    gap = abs(size - budget_winner.size) / max(size, budget_winner.size) if affordable else None
    return {
        "status": status, "count": len(pool), "budget_has_old_file": affordable,
        "target_reachable_by_old": target_reachable,
        "best_at_budget_id": budget_winner.cid if affordable else "",
        "best_at_budget_family": budget_winner.family if affordable else "",
        "best_at_budget_bytes": budget_winner.size if affordable else "",
        "best_at_budget_score": budget_winner.score if affordable else "",
        "new_minus_best_at_budget_utility": quality_gap,
        "budget_winner_actual_byte_gap_fraction": gap,
        "budget_winner_size_within_1pct": gap <= .01 if affordable else "",
        "min_at_target_id": quality_winner.cid if target_reachable else "",
        "min_at_target_family": quality_winner.family if target_reachable else "",
        "min_at_target_bytes": quality_winner.size if target_reachable else "",
        "min_at_target_score": quality_winner.score if target_reachable else "",
        "new_byte_saving_at_target_fraction": 1 - size / quality_winner.size if target_reachable else "",
    }


def main():
    metadata, pools = comp.load_metadata()
    scored = [comp.RESULTS / f"{name}_scores.csv" for name in ("shape", "mixed", "temporal")]
    panels = comp.load_panels(scored, metadata, pools)
    result = []
    seen = set()
    for path in PILOTS:
        encodings = {r["condition_id"]: r for r in comp.read_csv(path.parent / "encodings.csv")}
        for r in comp.read_csv(path):
            family = r["family"]
            if family not in ("R", "A"):
                continue
            cid = r["condition_id"]
            encoded = encodings[cid]
            key = tuple(r[k] for k in comp.PANEL)
            comp.require((key, family) not in seen, f"Duplicate pilot for {key}/{family}")
            seen.add((key, family))
            for name in ("dataset", "backend", "condition_id", "family", "epsilon", "rho", "tau", "full_bytes"):
                comp.require(encoded[name] == r[name], f"Wrong encoding for {key}/{name}")
            digest = r.get("decoded_sha256") or r["reconstruction_sha256"]
            comp.require(digest == encoded["decoded_sha256"], f"Wrong decoded file for {key}")
            comp.require(not r["epsilon"] and bool(r["rho"]) == (family == "R")
                         and bool(r["tau"]) == (family == "A"), f"Wrong contract: {cid}")
            points, higher, raw = panels[key]
            score = float(r["score"])
            comp.require(comp.boolean(r["higher_is_better"]) == higher and abs(float(r["raw_score"])-raw) <= comp.TOL
                         and math.isfinite(score), f"Scoring mismatch: {cid}")
            comp.require(all(int(p.meta["raw_bytes"]) == int(encoded["raw_bytes"]) for p in points), cid)
            row = {**dict(zip(comp.PANEL, key)), "higher_is_better": higher, "raw_score": raw,
                   "new_condition_id": cid, "new_family": family, "new_rho": r["rho"], "new_tau": r["tau"],
                   "new_bytes": int(r["full_bytes"]), "new_CR": float(r["CR"]), "new_score": score,
                   "new_stream_sha256": encoded["stream_sha256"]}
            for name, pool in (("dense_E", [p for p in points if p.family in comp.BASE]), ("expanded", points)):
                comparison = compare_one(r, score, higher, pool)
                row.update({f"{name}_{k}": v for k, v in comparison.items()})
            result.append(row)
    comp.require(seen == {(panel, f) for panel in panels for f in ("R", "A")}, "Incomplete pilot panels")
    result.sort(key=lambda r: tuple(r[k] for k in comp.PANEL) + (r["new_family"],))
    target = comp.RESULTS / "no_e_against_frontier.csv"
    with NamedTemporaryFile(mode="w", dir=target.parent, encoding="utf-8", newline="", delete=False) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)
        tmp = Path(handle.name)
    tmp.replace(target)
    print(f"{len(result)} points compared to both earlier pools: {target}")


if __name__ == "__main__":
    main()
