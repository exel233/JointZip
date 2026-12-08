"""V2: two parallel, descriptive same-file comparisons of saved measurements.

Reads CSV only. Never imports scientific code, encodes, decodes or scores tasks.
All source scientific and V1 delivery files remain read-only.
"""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import hashlib
import json
import math

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / 'docs/vldb/era_same_file_reanalysis_20261119_artifacts'
OUT = ROOT / 'docs/vldb/era_same_file_reanalysis_20261119_v2_artifacts'
SOURCE = OLD / 'all_candidates.csv'
SCIENTIFIC = ROOT / 'docs/vldb/era_joint_search_20261117_artifacts'
TOL = 1e-12
BASE_COUNTS = {'E': 144, 'ER': 27, 'EA': 27, 'ERA': 81, 'native_E': 9, 'lossless': 1}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(name, rows, fields=None):
    fields = fields or list(dict.fromkeys(k for row in rows for k in row))
    assert fields, name
    with (OUT / name).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def in_e(row):
    return row['family'] in ('E', 'lossless')


def representative(rows):
    return min(rows, key=lambda r: (r['_bytes'], not in_e(r), r['condition_id']))


def budget_pick(pool, budget):
    eligible = [r for r in pool if r['_bytes'] <= budget]
    assert eligible
    best = max(r['_utility'] for r in eligible)
    return representative([r for r in eligible if r['_utility'] >= best - TOL])


def quality_pick(pool, target):
    eligible = [r for r in pool if r['_utility'] >= target - TOL]
    assert eligible
    smallest = min(r['_bytes'] for r in eligible)
    at_size = [r for r in eligible if r['_bytes'] == smallest]
    best = max(r['_utility'] for r in at_size)
    return representative([r for r in at_size if r['_utility'] >= best - TOL])


def frontier_representatives(pool):
    by_bytes = defaultdict(list)
    for row in pool:
        by_bytes[row['_bytes']].append(row)
    best_previous = -math.inf
    out = []
    for size, rows in sorted(by_bytes.items()):
        quality = max(r['_utility'] for r in rows)
        if quality > best_previous + TOL:
            ties = [r for r in rows if r['_utility'] >= quality - TOL]
            out.append((representative(ties), len(ties)))
        best_previous = max(best_previous, quality)
    return out


def configuration(row):
    if row['family'] == 'lossless':
        return 'lossless'
    r = row['rho'] if float(row['rho']) >= 0 else 'off'
    a = row['tau'] if float(row['tau']) >= 0 else 'off'
    return f"{row['family']}(E={row['epsilon']},R={r},A={a})"


def base_info(panel, row, variant, e_pool, expanded_pool):
    return dict(dataset=panel[0], backend=panel[1], L=panel[2], consumer=panel[3],
        primary=row['primary'] == 'True', higher_is_better=row['higher_is_better'] == 'True',
        source_split='VAL', analysis_scope='same_existing_whole_file', variant=variant,
        n_windows=int(row['n_windows']), raw_bytes=int(row['raw_bytes']),
        dense_pool_count=len(e_pool), expanded_pool_count=len(expanded_pool), tolerance=TOL)


def selected_info(label, row):
    out = {f'{label}_{k}': row[k] for k in ('condition_id', 'family', 'epsilon', 'rho', 'tau',
        'origin', 'stream_path', 'stream_sha256', 'reconstruction_sha256')}
    out.update({f'{label}_bytes': row['_bytes'], f'{label}_CR': int(row['raw_bytes']) / row['_bytes'],
        f'{label}_score': float(row['score']), f'{label}_utility': row['_utility'],
        f'{label}_configuration': configuration(row)})
    return out


def compare(panel, base, expanded, variant, e_pool, expanded_pool):
    row = base_info(panel, base, variant, e_pool, expanded_pool)
    row.update(selected_info('dense', base))
    row.update(selected_info('expanded', expanded))
    delta = expanded['_utility'] - base['_utility']
    gap = abs(expanded['_bytes'] - base['_bytes']) / max(expanded['_bytes'], base['_bytes'])
    cost = ('exact_same_bytes' if expanded['_bytes'] == base['_bytes'] else
            'approx_same_CR_le_1pct' if gap <= .01 else 'unmatched_actual_bytes_gt_1pct')
    quality = 'better' if delta > TOL else 'tied' if abs(delta) <= TOL else 'lower'
    size = ('smaller' if expanded['_bytes'] < base['_bytes'] else
            'same' if expanded['_bytes'] == base['_bytes'] else 'larger')
    assert delta >= -TOL
    row.update(delta_utility=delta, task_relation=quality, file_relation=size,
        same_CR_class=cost, actual_byte_gap_fraction=gap,
        byte_savings_fraction=1 - expanded['_bytes'] / base['_bytes'],
        CR_multiplier=base['_bytes'] / expanded['_bytes'],
        CR_increase_fraction=base['_bytes'] / expanded['_bytes'] - 1,
        task_better=quality == 'better', task_tied=quality == 'tied', task_lower=quality == 'lower',
        smaller_file=size == 'smaller', same_task_smaller_file=size == 'smaller' and quality == 'tied',
        better_task_larger_file=size == 'larger' and quality == 'better',
        pareto_dominates_dense=size != 'larger' and (size == 'smaller' or quality == 'better'),
        same_reconstruction=base['reconstruction_sha256'] == expanded['reconstruction_sha256'],
        descriptive_only=True, ordinary_CI_or_pvalue_used=False)
    return row


def enumerate_panel(panel, e_pool, expanded_pool, variant):
    thresholds = sorted({r['_bytes'] for r in expanded_pool})
    dense_min = min(r['_bytes'] for r in e_pool)
    requests, low = [], []
    for i, budget in enumerate(thresholds):
        end = thresholds[i + 1] - 1 if i + 1 < len(thresholds) else ''
        added = budget_pick(expanded_pool, budget)
        if budget < dense_min:
            row = base_info(panel, added, variant, e_pool, expanded_pool)
            row.update(line='budget', budget_bytes=budget, budget_interval_end_inclusive=end,
                dense_minimum_feasible_bytes=dense_min,
                interpretation='expanded_only_feasible; not same_CR comparison and not a dense tie')
            row.update(selected_info('expanded', added))
            low.append(row)
            continue
        base = budget_pick(e_pool, budget)
        row = compare(panel, base, added, variant, e_pool, expanded_pool)
        row.update(line='budget', budget_bytes=budget, budget_interval_end_inclusive=end,
            dense_minimum_feasible_bytes=dense_min,
            both_within_same_upper_budget=max(base['_bytes'], added['_bytes']) <= budget)
        assert row['both_within_same_upper_budget']
        requests.append(row)

    groups = defaultdict(list)
    for row in requests:
        groups[(row['dense_condition_id'], row['expanded_condition_id'])].append(row)
    pairs = []
    for key, group in sorted(groups.items(), key=lambda item: min(x['budget_bytes'] for x in item[1])):
        first = group[0]
        pair = {k: v for k, v in first.items() if k not in ('budget_bytes', 'budget_interval_end_inclusive')}
        intervals = [[r['budget_bytes'], r['budget_interval_end_inclusive']] for r in group]
        merged = []
        for start, end in intervals:
            if merged and merged[-1][1] != '' and merged[-1][1] + 1 == start:
                merged[-1][1] = end
            else:
                merged.append([start, end])
        pair.update(unique_pair_index=len(pairs) + 1, breakpoint_request_count=len(group),
            first_requested_budget_bytes=min(r['budget_bytes'] for r in group),
            last_requested_budget_bytes=max(r['budget_bytes'] for r in group),
            budget_interval_start_bytes=merged[0][0], budget_interval_end_inclusive=merged[-1][1],
            budget_intervals_json=json.dumps(merged, separators=(',', ':')),
            final_interval_unbounded=merged[-1][1] == '')
        pairs.append(pair)

    quality_rows = []
    for index, (base, tie_count) in enumerate(frontier_representatives(e_pool), 1):
        added = quality_pick(expanded_pool, base['_utility'])
        row = compare(panel, base, added, variant, e_pool, expanded_pool)
        assert added['_bytes'] <= base['_bytes'] and added['_utility'] >= base['_utility'] - TOL
        row.update(line='quality', dense_frontier_point_index=index,
            dense_frontier_tied_configurations=tie_count, target_utility=base['_utility'],
            target_score=float(base['score']), target_is_dense_actual_quality=True,
            quality_outcome=('smaller_file_actual_quality_no_worse' if added['_bytes'] < base['_bytes'] else
                'same_bytes_better_quality' if added['_utility'] > base['_utility'] + TOL else
                'same_bytes_same_quality'))
        quality_rows.append(row)
    return requests, pairs, quality_rows, low


def panel_summary(panel, requests, pairs, quality, low, variant):
    sample = (pairs or quality)[0]
    out = {k: sample[k] for k in ('dataset', 'backend', 'L', 'consumer', 'primary', 'higher_is_better',
        'raw_bytes', 'n_windows', 'source_split', 'dense_pool_count', 'expanded_pool_count')}
    out.update(variant=variant, budget_unique_breakpoint_requests=len(requests), budget_unique_selected_pairs=len(pairs),
        expanded_only_low_budget_breakpoints=len(low),
        expanded_only_low_budget_start=min((r['budget_bytes'] for r in low), default=''),
        expanded_only_low_budget_end=max((r['budget_interval_end_inclusive'] for r in low), default=''),
        quality_unique_dense_frontier_targets=len(quality))
    for name, rows in [('budget_pairs', pairs), ('budget_requests', requests)]:
        for cls, prefix in [('exact_same_bytes', 'exact'), ('approx_same_CR_le_1pct', 'approx'),
                            ('unmatched_actual_bytes_gt_1pct', 'unmatched')]:
            subset = [r for r in rows if r['same_CR_class'] == cls]
            out[f'{name}_{prefix}_count'] = len(subset)
            for relation in ('better', 'tied', 'lower'):
                out[f'{name}_{prefix}_task_{relation}'] = sum(r['task_relation'] == relation for r in subset)
        out[f'{name}_better_task_larger_file'] = sum(r['better_task_larger_file'] for r in rows)
        out[f'{name}_same_task_smaller_file'] = sum(r['same_task_smaller_file'] for r in rows)
        out[f'{name}_Pareto_dominates_dense'] = sum(r['pareto_dominates_dense'] for r in rows)
        out[f'{name}_selected_families_json'] = json.dumps(dict(sorted(Counter(r['expanded_family'] for r in rows).items())))
    for outcome in ('smaller_file_actual_quality_no_worse', 'same_bytes_better_quality', 'same_bytes_same_quality'):
        out[f'quality_{outcome}'] = sum(r['quality_outcome'] == outcome for r in quality)
    out['quality_max_byte_savings_fraction'] = max((r['byte_savings_fraction'] for r in quality), default=0)
    out['quality_max_CR_multiplier'] = max((r['CR_multiplier'] for r in quality), default=1)
    out['quality_selected_families_json'] = json.dumps(dict(sorted(Counter(r['expanded_family'] for r in quality).items())))
    return out


def run_variant(panels, variant, include_extras):
    requests, pairs, quality, low, summaries = [], [], [], [], []
    for panel, rows in sorted(panels.items()):
        candidates = [r for r in rows if r['family'] != 'native_E' and (include_extras or r['origin'] != 'byte_calibration')]
        e_pool = [r for r in candidates if in_e(r)]
        assert {r['condition_id'] for r in e_pool} <= {r['condition_id'] for r in candidates}
        req, pair, qual, low_panel = enumerate_panel(panel, e_pool, candidates, variant)
        requests.extend(req); pairs.extend(pair); quality.extend(qual); low.extend(low_panel)
        summaries.append(panel_summary(panel, req, pair, qual, low_panel, variant))
    return requests, pairs, quality, low, summaries


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source_rows = read_csv(SOURCE)
    assert len(source_rows) == 5828
    panels = defaultdict(list)
    for raw in source_rows:
        row = dict(raw)
        row['_bytes'] = int(row['full_bytes'])
        row['_utility'] = float(row['mean_utility'])
        assert row['split'] == 'VAL' and row['numerical_valid'] == 'True'
        assert int(row['enabled_numerical_pass']) == int(row['n_windows'])
        assert math.isfinite(row['_utility'])
        sign = 1 if row['higher_is_better'] == 'True' else -1
        assert abs(row['_utility'] - sign * float(row['score'])) < TOL
        panels[(row['dataset'], row['backend'], row['L'], row['consumer'])].append(row)
    assert len(panels) == 20
    for panel, rows in panels.items():
        assert Counter(r['family'] for r in rows if r['origin'] != 'byte_calibration') == BASE_COUNTS
        assert len({(r['raw_bytes'], r['n_windows']) for r in rows}) == 1

    requests, pairs, quality, low, summaries = run_variant(panels, 'unified_base_grid', False)
    write_csv('budget_all_unique_breakpoint_requests.csv', requests)
    write_csv('budget_unique_selected_pairs.csv', pairs)
    write_csv('same_CR_exact_and_approx_pairs.csv', [r for r in pairs if r['same_CR_class'] != 'unmatched_actual_bytes_gt_1pct'])
    write_csv('same_budget_unmatched_actual_bytes_pairs.csv', [r for r in pairs if r['same_CR_class'] == 'unmatched_actual_bytes_gt_1pct'])
    write_csv('quality_all_dense_frontier_targets.csv', quality)
    low_fields = list(low[0]) if low else ['dataset', 'backend', 'consumer', 'budget_bytes', 'interpretation']
    write_csv('expanded_only_below_dense_minimum.csv', low, low_fields)
    write_csv('panel_two_line_summary.csv', summaries)
    write_csv('selected_settings_all_pairs_and_quality_targets.csv', pairs + quality)
    write_csv('native_reference_90_conditions.csv', [r for r in source_rows if r['family'] == 'native_E'])
    write_csv('extra_24_conditions_supplement.csv', [r for r in source_rows if r['origin'] == 'byte_calibration'])

    # Include the other existing input files for inspection only: their selected
    # conditions do not constitute a complete, matched search grid.
    other_source = SCIENTIFIC / 'test_candidates.csv'
    other_rows = read_csv(other_source)
    assert len(other_rows) == 454 and len({r['condition_id'] for r in other_rows}) == 227
    assert {r['split'] for r in other_rows} == {'TEST'}
    (OUT / 'other_existing_files_candidates_454.csv').write_bytes(other_source.read_bytes())
    (OUT / 'main_existing_files_candidates_5828.csv').write_bytes(SOURCE.read_bytes())
    inventory = []
    for group_name, group_rows, original_path, role in [
        ('main_full_grid_files', source_rows, SOURCE,
         'Complete base grid used in main 145-vs-280 comparison;24 extras separately excluded'),
        ('other_selected_only_files', other_rows, other_source,
         'Existing selected-only conditions on different larger input files; no grid-optimum comparison; do not mix byte costs with main files')]:
        grouped = defaultdict(list)
        for r in group_rows:
            grouped[(r['dataset'], r['backend'], r['L'])].append(r)
        for (dataset, backend, length), rr in sorted(grouped.items()):
            assert len({(r['split'], r['n_windows'], r['raw_bytes']) for r in rr}) == 1
            conditions = {r['condition_id'] for r in rr}
            assert Counter(r['condition_id'] for r in rr) == dict.fromkeys(conditions, 2)
            inventory.append(dict(group=group_name, dataset=dataset, backend=backend, L=length,
                input_file_id=f"{dataset}_original_{rr[0]['split']}_whole_file",
                source_split=rr[0]['split'], windows_per_file=int(rr[0]['n_windows']),
                raw_bytes_per_file=int(rr[0]['raw_bytes']), unique_conditions=len(conditions),
                metric_rows=len(rr), consumers=len({r['consumer'] for r in rr}),
                base_conditions=len({r['condition_id'] for r in rr if r['origin'] != 'byte_calibration'}),
                extra_conditions=len({r['condition_id'] for r in rr if r['origin'] == 'byte_calibration'}),
                main_search_comparison=group_name == 'main_full_grid_files', source=original_path.as_posix(),
                source_sha256=sha(original_path), interpretation=role))
    write_csv('existing_files_inventory.csv', inventory)

    raw = [r for r in read_csv(OLD / 'direct_quality_matches.csv') if 'Raw_reference' in r['reference']]
    assert len(raw) == 20
    for row in raw:
        row.update(reused_from=(OLD / 'direct_quality_matches.csv').as_posix(),
            reused_source_sha256=sha(OLD / 'direct_quality_matches.csv'),
            raw_quality_role='reference task quality from lossless, not theoretical upper bound')
    write_csv('raw_reference_direct_quality_20_reused.csv', raw)

    family_rows = []
    for panel in sorted(panels):
        for line, rows in [('budget_unique_pairs', pairs), ('quality_unique_frontier_targets', quality)]:
            subset = [r for r in rows if tuple(str(r[k]) for k in ('dataset', 'backend', 'L', 'consumer')) == panel]
            counts = Counter((r['expanded_family'], r['same_CR_class'], r['task_relation'], r['file_relation']) for r in subset)
            for key, count in sorted(counts.items()):
                family_rows.append(dict(dataset=panel[0], backend=panel[1], L=panel[2], consumer=panel[3],
                    primary=subset[0]['primary'], line=line, expanded_family=key[0], same_CR_class=key[1],
                    task_relation=key[2], file_relation=key[3], selected_pairs_or_targets=count))
    write_csv('selected_family_counts.csv', family_rows)

    sr, sp, sq, sl, ss = run_variant(panels, 'sensitivity_including_24_extra_conditions', True)
    write_csv('sensitivity_extra24_budget_unique_pairs.csv', sp)
    write_csv('sensitivity_extra24_quality_dense_frontier_targets.csv', sq)
    write_csv('sensitivity_extra24_panel_summary.csv', ss)

    links = []
    for filename, role in [
        ('all_candidates.csv', 'all 2914 conditions / 5828 metric rows, including 24 supplemental conditions'),
        ('coverage.csv', 'V1 exact coverage and full-file sizes'),
        ('stream_size_checks.csv', 'V1 checks: all 2914 measured stream sizes match'),
        ('anchor_comparisons_120.csv', 'three E anchor targets; actual comparison is separately optimized dense pool'),
        ('direct_quality_matches.csv', '60 anchor + 20 Raw direct matches to selected dense actual task quality'),
        ('dense_E_grid_budget_comparisons_2880.csv', 'prior complete E budget request grid'),
        ('dense_E_grid_direct_quality_matches_2880.csv', 'prior complete E actual-quality request grid'),
        ('pareto_frontiers.csv', 'original full-precision tied candidate frontiers'),
        ('SUMMARY.json', 'V1 independent same-file reanalysis and validation')]:
        path = OLD / filename
        links.append(dict(file=filename, path=path.as_posix(), sha256=sha(path), role=role, modified=False))
    for filename, role in [
        ('test_candidates.csv', 'Other five larger input files; 227 selected conditions / 454 metric rows; excluded from complete-grid main comparison'),
        ('raw_test.csv', 'Existing raw task measurements on the other files'),
        ('preprocessing.csv', 'Existing preprocessing comparison'),
        ('shared_context.csv', 'Existing fixed task context item accounting'),
        ('shared_context_totals.csv', 'Existing aggregate fixed task context storage accounting')]:
        path = SCIENTIFIC / filename
        links.append(dict(file=filename, path=path.as_posix(), sha256=sha(path), role=role, modified=False))
    write_csv('SOURCE_LINKS.csv', links)

    aggregate = []
    for primary in (True, False):
        pp = [r for r in pairs if r['primary'] == primary]
        qq = [r for r in quality if r['primary'] == primary]
        item = dict(primary=primary, unique_budget_pairs=len(pp), dense_frontier_quality_targets=len(qq),
            exact_better=sum(r['same_CR_class'] == 'exact_same_bytes' and r['task_better'] for r in pp),
            exact_tied=sum(r['same_CR_class'] == 'exact_same_bytes' and r['task_tied'] for r in pp),
            approx_better=sum(r['same_CR_class'] == 'approx_same_CR_le_1pct' and r['task_better'] for r in pp),
            approx_tied=sum(r['same_CR_class'] == 'approx_same_CR_le_1pct' and r['task_tied'] for r in pp),
            unmatched_pairs=sum(r['same_CR_class'] == 'unmatched_actual_bytes_gt_1pct' for r in pp),
            unmatched_better=sum(r['same_CR_class'] == 'unmatched_actual_bytes_gt_1pct' and r['task_better'] for r in pp),
            unmatched_tied=sum(r['same_CR_class'] == 'unmatched_actual_bytes_gt_1pct' and r['task_tied'] for r in pp),
            better_task_larger_file=sum(r['better_task_larger_file'] for r in pp),
            quality_smaller=sum(r['smaller_file'] for r in qq),
            quality_same_bytes_better=sum(r['quality_outcome'] == 'same_bytes_better_quality' for r in qq),
            quality_same_bytes_same=sum(r['quality_outcome'] == 'same_bytes_same_quality' for r in qq))
        assert item['unique_budget_pairs'] == sum(item[k] for k in ('exact_better','exact_tied','approx_better','approx_tied','unmatched_pairs'))
        assert item['dense_frontier_quality_targets'] == sum(item[k] for k in ('quality_smaller','quality_same_bytes_better','quality_same_bytes_same'))
        aggregate.append(item)
    summary = dict(schema='jointzip_same_file_two_line_v2', passed=True, errors=[],
        source=SOURCE.as_posix(), source_sha256=sha(SOURCE),
        main_pools={'dense_E': 145, 'expanded': 280, 'native_reference_only': 9},
        main_conditions=2890, supplemental_conditions=24, consumer_panels=20,
        existing_data_inventory=inventory,
        existing_data_totals={
            'main_metric_rows':5828, 'main_unique_conditions':2914, 'main_input_files':5,
            'main_windows_by_dataset':{r['dataset']:r['windows_per_file'] for r in inventory if r['group']=='main_full_grid_files'},
            'other_metric_rows':454, 'other_unique_conditions':227, 'other_input_files':5,
            'other_windows_by_dataset':{r['dataset']:r['windows_per_file'] for r in inventory if r['group']=='other_selected_only_files'},
            'total_metric_rows_for_inspection':6282,
            'total_file_specific_condition_instances':3141,
            'other_files_not_used_for_main_pool_optimization':True},
        budget_enumeration='Every distinct actual full-file byte length in expanded base pool; compare at and above dense minimum feasible bytes; constant selections between consecutive byte breakpoints; final interval unbounded.',
        budget_ties='Max utility within 1e-12, then min bytes, prefer E/lossless, stable condition_id.',
        quality_enumeration='Every unique nondominated (bytes,utility) dense E/lossless frontier working point; target is selected dense actual utility; min expanded bytes satisfying utility >= target-1e-12, then max utility, then prefer E/lossless and stable id.',
        actual_same_CR='Exact means same measured bytes; approximate means abs(B_dense-B_expanded)/max(B_dense,B_expanded)<=0.01. All >1% pairs unmatched for same-CR, retained as same-upper-budget comparisons.',
        grouping='Budget headline counts use unique selected configuration pairs within each consumer panel, not repeated requests. Quality counts use unique dense frontier points. Neither are independent samples.',
        uncertainty='Descriptive finite measured pool optimum on the same file; no ordinary CI/p-value, no global optimum or out-of-file generalization claim.',
        score_scope='One shared E/R/A setting per complete existing input file of 63 or 128 windows; compression includes framing/decoder metadata already in stream bytes.',
        source_roles='Original source split label VAL is retained for lineage; no VAL-to-TEST selection role in this analysis. Native and extra conditions kept separate.',
        breakpoint_requests=len(requests), unique_budget_pairs=len(pairs), quality_frontier_targets=len(quality),
        expanded_only_low_budget_breakpoints=len(low), aggregate=aggregate, panels=summaries,
        sensitivity={'definition':'Add all24 extra conditions; extra E joins both pools, extra ER/EA joins expanded; descriptive supplement only.',
            'unique_budget_pairs':len(sp),'quality_frontier_targets':len(sq),'panels':ss},
        old_links=links, script_sha256=sha(Path(__file__)),
        csv_sha256={p.name:sha(p) for p in sorted(OUT.glob('*.csv'))})
    (OUT / 'SUMMARY.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=False) + '\n', encoding='utf-8')
    print(json.dumps({k:summary[k] for k in ('passed','breakpoint_requests','unique_budget_pairs','quality_frontier_targets','expanded_only_low_budget_breakpoints','aggregate')},ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
