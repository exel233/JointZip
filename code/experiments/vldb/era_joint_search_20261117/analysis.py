"""VAL-only configuration selection and paired TEST reporting.

This module never encodes data or invokes a consumer. All candidate utilities
must be supplied by the driver. Search-space inspection and selection accept
VAL rows only. TEST inference is conditional on a previously frozen plan.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

SEED = 20261117
REPLICATES = 5000
ALPHA = .05
NEAR_CR = .01
FAMILIES = ('native_E', 'E', 'ER', 'EA', 'ERA', 'lossless')
DEFAULT_POOLS = ('native_E', 'E_coarse', 'E', 'ER', 'EA', 'ERA', 'joint')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def policy():
    return dict(version=1, anchors=[1., .25, .0625], pools=list(DEFAULT_POOLS),
        selection='VAL only; budget maximizes mean utility, quality minimizes actual complete bytes',
        quality_screen='VAL point estimate within the prespecified noninferiority margin; not a VAL inferential claim',
        inference='paired percentile bootstrap of independent patient/record utilities; conditional on frozen selection',
        replicates=REPLICATES, seed=SEED, confidence=.95,
        multiplicity='Primary is joint versus equal-candidate-count dense E at each framework E anchor, primary consumer and backend: Holm for budget superiority. Quality uses an intersection-union p=max(p_joint_vs_denseE_NI,p_joint_vs_anchor_NI,p_denseE_vs_anchor_NI), followed by Holm across quality targets. Fixed-anchor and other pool contrasts are descriptive.',
        exact_cr='identical integer complete bytes',
        approximate_cr='abs(B1-B0)/max(B1,B0)<=0.01',
        common_context='shared queries/dictionaries reported separately; decode metadata counted in every complete file',
        attribution='Report actual selected family/E/R/A. E-only or lossless selections never count as added R/A value; ERA gains require ER/EA contrasts to separate incremental effects.',
        no_test_oracle=True)


def _metadata(metadata):
    return metadata.get('datasets', metadata)


def _panel(row):
    return (row['dataset'], row['backend'], int(row['L']))


def _valid_costs(costs, split):
    seen = set()
    denominators = defaultdict(set)
    out = []
    for row in costs:
        r = dict(row)
        if str(r.get('split', split)).upper() != split:
            raise ValueError('Incorrect cost split for ' + str(r.get('condition_id')))
        if r['condition_id'] in seen:
            raise ValueError('Duplicate condition: ' + r['condition_id'])
        seen.add(r['condition_id'])
        if r['family'] not in FAMILIES or not isinstance(r['numerical_valid'], bool):
            raise ValueError('Invalid family or missing explicit validity')
        for k in ('full_bytes', 'raw_bytes'):
            if isinstance(r[k], bool) or int(r[k]) != r[k] or r[k] <= 0:
                raise ValueError('Invalid byte count')
            r[k] = int(r[k])
        if r['raw_bytes'] % 4:
            raise ValueError('Raw denominator must contain float32 bytes')
        denominators[_panel(r)].add(r['raw_bytes'])
        out.append(r)
    if any(len(v) != 1 for v in denominators.values()):
        raise ValueError('Methods have unequal raw denominators within a panel')
    return out


def index_evaluations(evaluations, split=None):
    """Accept flat metric rows or condition -> {metrics: [...]} mappings."""
    rows = []
    if isinstance(evaluations, dict):
        for cid, value in evaluations.items():
            if isinstance(value, dict) and 'metrics' in value:
                for m in value['metrics']:
                    rows.append({**value, **m, 'condition_id': cid})
            else:
                rows.extend(dict(m, condition_id=cid) for m in value)
    else:
        for r in evaluations:
            if 'metrics' in r:
                rows.extend({**r, **m} for m in r['metrics'])
            else:
                rows.append(dict(r))
    indexed = {}
    for row in rows:
        r = {k: v for k, v in row.items() if k not in ('metrics', 'predictions')}
        if split and str(r.get('split', split)).upper() != split:
            raise ValueError('Selection/reporting received the wrong evaluation split')
        ids, values = list(r['unit_ids']), list(r['utility'])
        if not ids or len(ids) != len(values) or len(set(map(str, ids))) != len(ids):
            raise ValueError('Invalid independent unit identities')
        if not all(math.isfinite(float(x)) for x in values):
            raise ValueError('Nonfinite utility')
        r['unit_ids'], r['utility'] = ids, [float(v) for v in values]
        r['mean_utility'] = sum(r['utility']) / len(r['utility'])
        r['primary'] = bool(r.get('primary', False))
        if 'score' not in r:
            r['score'] = r['mean_utility'] if r.get('higher_is_better', True) else -r['mean_utility']
        if not math.isfinite(float(r['score'])):
            raise ValueError('Nonfinite displayed metric')
        key = (r['condition_id'], r['consumer'])
        if key in indexed:
            raise ValueError('Duplicate evaluation: ' + str(key))
        indexed[key] = r
    return indexed


def _pool(rows, name):
    def included(r):
        family = r['family']
        if family == 'lossless':
            return True
        if name == 'joint':
            return family in ('E', 'ER', 'EA', 'ERA') and r.get('origin') != 'dense_E_control'
        if name == 'E_coarse':
            return family == 'E' and r.get('origin') != 'dense_E_control'
        return family == name
    return [r for r in rows if r['numerical_valid'] and included(r)]


def _margin(metadata, dataset, consumer, metric):
    margins = _metadata(metadata)[dataset].get('noninferiority_margins', {})
    value = margins.get(consumer, metric.get('noninferiority_margin'))
    if value is None or not math.isfinite(float(value)) or value < 0:
        raise ValueError('A prespecified noninferiority margin is required for ' + dataset + '/' + consumer)
    return float(value)


def make_plan(val_costs, val_evaluations, metadata, anchors=(1., .25, .0625), pools=DEFAULT_POOLS):
    """Make a deterministic plan without accepting TEST costs or scores.

    A missing or invalid native anchor creates explicit unmatched rows rather
    than changing the anchor epsilon. The active ER/EA/ERA pools do not inherit
    E fallback; joint does. Lossless is an endpoint available to every pool.
    """
    costs = _valid_costs(val_costs, 'VAL')
    scores = index_evaluations(val_evaluations, 'VAL')
    grouped = defaultdict(list)
    for r in costs:
        grouped[_panel(r)].append(r)
        for key, ev in scores.items():
            if key[0] == r['condition_id'] and ev.get('dataset', r['dataset']) != r['dataset']:
                raise ValueError('Evaluation dataset mismatch')
    comparisons, selected, counts = [], set(), []
    for panel, rows in sorted(grouped.items()):
        dataset, backend, L = panel
        consumers = sorted({c for cid, c in scores if any(r['condition_id'] == cid for r in rows)})
        if not consumers:
            raise ValueError('No VAL consumers in panel ' + str(panel))
        primary_flags = []
        for consumer in consumers:
            available = [scores[(r['condition_id'], consumer)] for r in rows
                         if (r['condition_id'], consumer) in scores]
            flags = {r['primary'] for r in available}
            if len(flags) != 1:
                raise ValueError('Consumer primary status changed between conditions')
            primary_flags.append(next(iter(flags)))
            unit_sets = {tuple(sorted(map(str, r['unit_ids']))) for r in available}
            if len(unit_sets) != 1:
                raise ValueError('VAL candidate consumer populations differ')
        if sum(primary_flags) != 1:
            raise ValueError('Exactly one prespecified primary consumer is required per panel')
        for pool_name in pools:
            p = _pool(rows, pool_name)
            counts.append(dict(dataset=dataset, backend=backend, L=L, pool=pool_name,
                               valid_candidates=len(p), condition_ids=[r['condition_id'] for r in p]))
        for anchor_family in ('E', 'native_E'):
            for epsilon in anchors:
                found = [r for r in rows if r['family'] == anchor_family and
                         math.isclose(float(r['epsilon']), epsilon, rel_tol=1e-12, abs_tol=0)]
                if len(found) > 1:
                    raise ValueError('Duplicate anchor specification')
                anchor = found[0] if found else None
                if anchor:
                    selected.add(anchor['condition_id'])
                for consumer in consumers:
                    anchor_score = scores.get((anchor['condition_id'], consumer)) if anchor else None
                    exemplar = anchor_score or next(scores[(r['condition_id'], consumer)] for r in rows
                                                    if (r['condition_id'], consumer) in scores)
                    margin = _margin(metadata, dataset, consumer, exemplar)
                    for pool_name in pools:
                        pool = _pool(rows, pool_name)
                        missing = [r['condition_id'] for r in pool if (r['condition_id'], consumer) not in scores]
                        if missing:
                            raise ValueError('Missing VAL consumer for valid candidates: ' + ','.join(missing[:3]))
                        for goal in ('budget', 'quality'):
                            row = dict(dataset=dataset, backend=backend, L=L, anchor_family=anchor_family,
                                anchor_epsilon=float(epsilon), anchor_id=anchor['condition_id'] if anchor else None,
                                consumer=consumer, primary=exemplar['primary'], pool=pool_name, goal=goal,
                                margin=margin, selected_id=None, selection_split='VAL',
                                status='selected', pool_valid_candidates=len(pool))
                            row['comparison_id'] = digest(row)[:20]
                            if anchor is None or not anchor['numerical_valid']:
                                row['status'] = 'missing_anchor' if anchor is None else 'native_anchor_invalid'
                            elif anchor_score is None:
                                raise ValueError('Missing valid anchor VAL consumer')
                            else:
                                a = anchor_score['mean_utility']
                                row.update(val_anchor_bytes=anchor['full_bytes'], val_anchor_utility=a,
                                           val_anchor_score=anchor_score['score'])
                                if goal == 'budget':
                                    feasible = [r for r in pool if r['full_bytes'] <= anchor['full_bytes']]
                                    choose = lambda r: (-scores[(r['condition_id'], consumer)]['mean_utility'],
                                                        r['full_bytes'], r['epsilon'], r['condition_id'])
                                else:
                                    feasible = [r for r in pool if scores[(r['condition_id'], consumer)]['mean_utility'] >= a-margin-1e-14]
                                    choose = lambda r: (r['full_bytes'], -scores[(r['condition_id'], consumer)]['mean_utility'],
                                                        r['epsilon'], r['condition_id'])
                                row['val_feasible_candidates'] = len(feasible)
                                if feasible:
                                    pick = min(feasible, key=choose)
                                    metric = scores[(pick['condition_id'], consumer)]
                                    row.update(selected_id=pick['condition_id'], selected_family=pick['family'],
                                        selected_epsilon=pick['epsilon'], selected_rho=pick['rho'], selected_tau=pick['tau'],
                                        val_selected_bytes=pick['full_bytes'], val_selected_utility=metric['mean_utility'],
                                        val_selected_score=metric['score'], val_delta_utility=metric['mean_utility']-a)
                                    selected.add(pick['condition_id'])
                                else:
                                    row['status'] = 'no_valid_budget_candidate' if goal == 'budget' else 'no_val_quality_candidate'
                            comparisons.append(row)
        selected.update(r['condition_id'] for r in rows if r['family'] == 'lossless')
    plan = dict(schema='jointzip.era_joint.selection.v1', policy=policy(),
                selection_used_test_scores=False, selection_used_test_costs=False,
                val_costs_sha256=digest(costs), val_evaluations_sha256=digest(val_evaluations),
                comparisons=comparisons, selected_condition_ids=sorted(selected), search_counts=counts)
    plan['core_sha256'] = digest(plan)
    return plan


def selected_ids(plan):
    ids = set(plan['selected_condition_ids'])
    for row in plan['comparisons']:
        if row.get('calibrated_condition_id'):
            ids.add(row['calibrated_condition_id'])
    return sorted(ids)


def _seed(key):
    return (SEED + int(hashlib.sha256(str(key).encode()).hexdigest()[:8], 16)) % (2**32)


def paired_contrast(candidate, anchor, margin=0., replicates=REPLICATES, key=''):
    """Paired independent-unit inference, never pooled beat-level inference."""
    import numpy as np
    ids = [str(v) for v in anchor['unit_ids']]
    cmap = dict(zip(map(str, candidate['unit_ids']), candidate['utility']))
    if set(cmap) != set(ids):
        raise ValueError('Paired TEST independent units differ')
    d = np.asarray([cmap[i] for i in ids], dtype=np.float64) - np.asarray(anchor['utility'], dtype=np.float64)
    estimate = float(d.mean())
    out = dict(n_units=len(d), delta_utility=estimate, ci_low=None, ci_high=None,
               p_superiority=None, p_two_sided=None, p_noninferiority=None,
               interval_scope='conditional_on_frozen_configuration_and_consumer')
    if len(d) < 2:
        out['inference_status'] = 'insufficient_independent_units'
        return out
    if int(replicates) < 100:
        raise ValueError('At least 100 bootstrap replicates are required')
    rng = np.random.default_rng(_seed(key))
    # Bounded allocation for large query populations; identical stream on resume.
    means = []
    for start in range(0, replicates, 250):
        indices = rng.integers(0, len(d), size=(min(250, replicates-start), len(d)))
        means.extend(d[indices].mean(axis=1))
    b = np.asarray(means)
    low, high = np.quantile(b, [.025, .975])
    centered = b-estimate
    out.update(ci_low=float(low), ci_high=float(high),
        p_superiority=float((1+np.count_nonzero(centered >= estimate))/(replicates+1)),
        p_two_sided=float((1+np.count_nonzero(np.abs(centered) >= abs(estimate)))/(replicates+1)),
        p_noninferiority=float((1+np.count_nonzero(centered >= estimate+margin))/(replicates+1)),
        inference_status='paired_bootstrap')
    return out


def holm_adjust(values):
    """None values remain in the prespecified family as conservative p=1."""
    p = [1. if v is None else float(v) for v in values]
    order = sorted(range(len(p)), key=lambda i: (p[i], i))
    adjusted = [1.] * len(p)
    previous = 0.
    for rank, i in enumerate(order):
        previous = max(previous, min(1., p[i]*(len(p)-rank)))
        adjusted[i] = previous
    return adjusted


def _cost_relation(b1, b0):
    gap = abs(b1-b0)/max(b1,b0)
    return dict(byte_gap_fraction=gap, exact_same_cr=b1 == b0, approximate_same_cr=gap <= NEAR_CR,
                no_more_storage=b1 <= b0,
                cost_relation='exact_same_cr' if b1 == b0 else ('approx_same_cr' if gap <= NEAR_CR else
                    ('smaller_budget' if b1 < b0 else 'budget_exceeded')),
                byte_savings_fraction=(b0-b1)/b0, cr_ratio=b0/b1)


def evaluate_plan(plan, test_costs, test_evaluations, replicates=REPLICATES):
    costs = {r['condition_id']: r for r in _valid_costs(test_costs, 'TEST')}
    metrics = index_evaluations(test_evaluations, 'TEST')
    rows = []
    for item in plan['comparisons']:
        row = dict(item)
        cid = row.get('calibrated_condition_id') or row.get('selected_id')
        row['tested_id'] = cid
        row['test_status'] = row['status']
        row['p_superiority'] = row['p_noninferiority'] = None
        if row['status'] != 'selected':
            rows.append(row); continue
        if cid not in costs or row['anchor_id'] not in costs:
            raise ValueError('Frozen selected TEST condition missing')
        candidate, anchor = costs[cid], costs[row['anchor_id']]
        if row.get('calibrated_condition_id'):
            if row['goal'] != 'budget':
                raise ValueError('Same-quality selection cannot be changed by TEST rate calibration')
            original = costs.get(row['selected_id'])
            if original is None:
                raise ValueError('Original VAL-selected condition must remain in TEST evidence')
            if any(candidate[k] != original[k] for k in ('dataset', 'backend', 'L', 'family', 'rho', 'tau')):
                raise ValueError('Rate calibration changed the frozen structure/backend configuration')
        if _panel(candidate) != _panel(anchor):
            raise ValueError('Selected/anchor panels differ')
        if candidate['raw_bytes'] != anchor['raw_bytes']:
            raise ValueError('Selected/anchor TEST denominators differ')
        row.update(test_selected_bytes=candidate['full_bytes'], test_anchor_bytes=anchor['full_bytes'],
            test_selected_cr=candidate['raw_bytes']/candidate['full_bytes'],
            test_anchor_cr=anchor['raw_bytes']/anchor['full_bytes'],
            test_selected_family=candidate['family'], test_selected_epsilon=candidate['epsilon'],
            test_selected_rho=candidate['rho'], test_selected_tau=candidate['tau'],
            selected_numerical_valid=candidate['numerical_valid'], anchor_numerical_valid=anchor['numerical_valid'],
            **_cost_relation(candidate['full_bytes'], anchor['full_bytes']))
        if not candidate['numerical_valid'] or not anchor['numerical_valid']:
            row['test_status'] = 'native_test_invalid'
            rows.append(row); continue
        cm, am = metrics[(cid, row['consumer'])], metrics[(row['anchor_id'], row['consumer'])]
        row.update(test_selected_utility=cm['mean_utility'], test_anchor_utility=am['mean_utility'],
                   test_selected_score=cm['score'], test_anchor_score=am['score'])
        row.update(paired_contrast(cm, am, row['margin'], replicates,
                                  key=(cid, row['anchor_id'], row['consumer'])))
        row['test_status'] = 'evaluated'
        rows.append(row)
    for r in rows:
        r['inference'] = 'descriptive fixed-anchor comparison; primary tests compare joint to dense E'
        if r['test_status'] != 'evaluated':
            r['point_direction'] = 'unmatched'
            r['conclusion'] = 'unmatched'
            continue
        d = r['delta_utility']
        r['point_direction'] = 'improved' if d > 1e-12 else ('declined' if d < -1e-12 else 'tied')
        r['same_quality_point_estimate'] = d >= -r['margin']-1e-14
        r['noninferiority_ci_pass'] = r['ci_low'] is not None and r['ci_low'] >= -r['margin']
        if r['goal'] == 'budget':
            infer = r.get('holm_p_superiority', r['p_superiority'])
            superior = infer is not None and infer <= ALPHA and r['ci_low'] is not None and r['ci_low'] > 0
            r['quality_superiority_pass'] = superior
            if not (r['approximate_same_cr'] or r['no_more_storage']):
                r['conclusion'] = 'unmatched_budget_exceeded'
            elif superior:
                r['conclusion'] = 'quality_improvement_descriptive'
            elif r['ci_high'] is not None and r['ci_high'] < 0:
                r['conclusion'] = 'quality_decline_descriptive'
            elif abs(d) <= 1e-12:
                r['conclusion'] = 'observed_tie'
            else:
                r['conclusion'] = 'quality_difference_unconfirmed'
        else:
            infer = r.get('holm_p_noninferiority', r['p_noninferiority'])
            ni = r['noninferiority_ci_pass'] and infer is not None and infer <= ALPHA
            r['noninferiority_pass'] = ni
            if ni and r['test_selected_bytes'] < r['test_anchor_bytes']:
                r['conclusion'] = 'storage_saving_descriptive'
            elif ni and r['test_selected_bytes'] == r['test_anchor_bytes']:
                r['conclusion'] = 'same_storage_noninferior'
            elif ni:
                r['conclusion'] = 'more_storage_noninferior'
            elif r['ci_high'] is not None and r['ci_high'] < -r['margin']:
                r['conclusion'] = 'quality_noninferiority_failed'
            else:
                r['conclusion'] = 'quality_noninferiority_unconfirmed'
    return rows


def incremental_comparisons(plan, test_costs, test_evaluations, replicates=REPLICATES):
    """Descriptive paired contrasts between independently VAL-selected pools."""
    costs = {r['condition_id']: r for r in _valid_costs(test_costs, 'TEST')}
    metrics = index_evaluations(test_evaluations, 'TEST')
    groups = defaultdict(dict)
    for r in plan['comparisons']:
        key = tuple(r[k] for k in ('dataset', 'backend', 'L', 'anchor_family', 'anchor_epsilon', 'consumer', 'goal'))
        groups[key][r['pool']] = r
    result = []
    for key, g in sorted(groups.items()):
        for base, added in [('E', 'ER'), ('E', 'EA'), ('ER', 'ERA'), ('EA', 'ERA'), ('E', 'joint')]:
            if base not in g or added not in g:
                continue
            a, b = g[base], g[added]
            row = dict(zip(('dataset', 'backend', 'L', 'anchor_family', 'anchor_epsilon', 'consumer', 'goal'), key))
            primary_comparison = b['primary'] and b['anchor_family'] == 'E' and base == 'E' and added == 'joint'
            row.update(base_pool=base, added_pool=added, primary=b['primary'], margin=b['margin'],
                primary_comparison=primary_comparison,
                inference='Holm primary family' if primary_comparison else 'descriptive fixed-point contrast',
                p_superiority=None, p_noninferiority=None, p_quality_intersection=None, status='unmatched')
            aid = a.get('calibrated_condition_id') or a.get('selected_id')
            bid = b.get('calibrated_condition_id') or b.get('selected_id')
            row.update(base_id=aid, added_id=bid)
            for prefix, cid in [('base', aid), ('added', bid)]:
                if cid in costs:
                    actual = costs[cid]
                    row.update({prefix+'_'+field: actual[field] for field in ('family', 'epsilon', 'rho', 'tau')})
                    row[prefix+'_uses_R'] = actual['family'] in ('ER', 'ERA') and actual['rho'] >= 0
                    row[prefix+'_uses_A'] = actual['family'] in ('EA', 'ERA') and actual['tau'] >= 0
                    row[prefix+'_configuration'] = (actual['family'] + '(E=' + _fmt(actual['epsilon']) +
                        ',R=' + (_fmt(actual['rho']) if row[prefix+'_uses_R'] else 'off') +
                        ',A=' + (_fmt(actual['tau']) if row[prefix+'_uses_A'] else 'off') + ')')
            if aid in costs and bid in costs and costs[aid]['numerical_valid'] and costs[bid]['numerical_valid']:
                if _panel(costs[aid]) != _panel(costs[bid]) or costs[aid]['raw_bytes'] != costs[bid]['raw_bytes']:
                    raise ValueError('Pool comparison panels or raw byte denominators differ')
                row.update(status='evaluated', base_bytes=costs[aid]['full_bytes'], added_bytes=costs[bid]['full_bytes'],
                    **_cost_relation(costs[bid]['full_bytes'], costs[aid]['full_bytes']))
                row.update(base_score=metrics[(aid, a['consumer'])]['score'],
                           added_score=metrics[(bid, b['consumer'])]['score'])
                row.update(paired_contrast(metrics[(bid, b['consumer'])], metrics[(aid, a['consumer'])],
                                          b['margin'], replicates, key=(bid, aid, b['consumer'])))
                if primary_comparison and b['goal'] == 'quality':
                    anchor_id = b['anchor_id']
                    if anchor_id not in costs or not costs[anchor_id]['numerical_valid']:
                        row['anchor_target_status'] = 'anchor_missing_or_invalid'
                        row['p_quality_intersection'] = 1.
                    else:
                        anchor_metric = metrics[(anchor_id, b['consumer'])]
                        row['anchor_target_status'] = 'evaluated'
                        row['anchor_id'] = anchor_id
                        row['anchor_score'] = anchor_metric['score']
                        pvalues = [row['p_noninferiority']]
                        for prefix, cid in [('joint_target', bid), ('denseE_target', aid)]:
                            contrast = paired_contrast(metrics[(cid, b['consumer'])], anchor_metric,
                                b['margin'], replicates, key=(cid, anchor_id, b['consumer']))
                            for field in ('delta_utility', 'ci_low', 'ci_high', 'p_noninferiority'):
                                row[prefix+'_'+field] = contrast[field]
                            row[prefix+'_ci_pass'] = contrast['ci_low'] is not None and contrast['ci_low'] >= -b['margin']
                            pvalues.append(contrast['p_noninferiority'])
                        row['p_quality_intersection'] = max(1. if p is None else p for p in pvalues)
                row['point_direction'] = ('improved' if row['delta_utility'] > 1e-12 else
                                          ('declined' if row['delta_utility'] < -1e-12 else 'tied'))
            result.append(row)
    for goal, pfield, adjfield in [('budget', 'p_superiority', 'holm_p_superiority'),
                                 ('quality', 'p_quality_intersection', 'holm_p_noninferiority')]:
        family = [r for r in result if r['primary_comparison'] and r['goal'] == goal]
        for r, p in zip(family, holm_adjust([r[pfield] for r in family])):
            r[adjfield] = p
            r['multiplicity_family_size'] = len(family)
    for r in result:
        family = r.get('added_family')
        r['selected_constraint_pattern'] = ('E_only_no_RA' if family == 'E' else
            'lossless_endpoint_no_RA' if family == 'lossless' else
            'R_only_enabled' if family == 'ER' else 'A_only_enabled' if family == 'EA' else
            'R_and_A_enabled' if family == 'ERA' else 'no_valid_selection')
        if r['status'] != 'evaluated':
            r['point_direction'] = 'unmatched'
            r['conclusion'] = 'unmatched'
            r['benefit_attribution'] = 'unmatched_no_benefit_claim'
            r['ra_active_confirmed_gain'] = False
            continue
        if r['goal'] == 'budget':
            p = r.get('holm_p_superiority', r['p_superiority'])
            passed = p is not None and p <= ALPHA and r['ci_low'] is not None and r['ci_low'] > 0
            r['quality_superiority_pass'] = passed
            if not (r['approximate_same_cr'] or r['no_more_storage']):
                r['conclusion'] = 'unmatched_budget_exceeded'
            elif passed:
                r['conclusion'] = 'quality_improvement_confirmed' if r['primary_comparison'] else 'quality_improvement_descriptive'
            elif r['ci_high'] is not None and r['ci_high'] < 0:
                r['conclusion'] = 'quality_decline_descriptive'
            elif abs(r['delta_utility']) <= 1e-12:
                r['conclusion'] = 'observed_tie'
            else:
                r['conclusion'] = 'quality_difference_unconfirmed'
        else:
            p = r.get('holm_p_noninferiority', r['p_noninferiority'])
            pair_ci = r['ci_low'] is not None and r['ci_low'] >= -r['margin']
            pair_raw_pass = pair_ci and r['p_noninferiority'] is not None and r['p_noninferiority'] <= ALPHA
            r['pairwise_noninferiority_ci_pass'] = pair_ci
            r['pairwise_storage_saving_descriptive'] = pair_raw_pass and r['added_bytes'] < r['base_bytes']
            targets_pass = (r.get('joint_target_ci_pass', False) and r.get('denseE_target_ci_pass', False)) if r['primary_comparison'] else True
            r['both_anchor_targets_ci_pass'] = targets_pass if r['primary_comparison'] else None
            ni = p is not None and p <= ALPHA and pair_ci and targets_pass
            r['noninferiority_pass'] = ni
            if r['primary_comparison']:
                failures = []
                if not pair_raw_pass: failures.append('joint_vs_denseE_noninferiority_unconfirmed')
                for prefix in ('joint_target', 'denseE_target'):
                    target_p = r.get(prefix+'_p_noninferiority')
                    if not r.get(prefix+'_ci_pass') or target_p is None or target_p > ALPHA:
                        failures.append(prefix+'_noninferiority_unconfirmed')
                if p > ALPHA: failures.append('intersection_Holm_not_passed')
                r['quality_failure_reasons'] = failures
            if ni and r['added_bytes'] < r['base_bytes']:
                r['conclusion'] = 'storage_saving_confirmed' if r['primary_comparison'] else 'storage_saving_descriptive'
            elif ni and r['added_bytes'] == r['base_bytes']:
                r['conclusion'] = 'same_storage_noninferior'
            elif ni:
                r['conclusion'] = 'more_storage_noninferior'
            elif r['primary_comparison'] and not targets_pass:
                r['conclusion'] = 'anchor_quality_target_unconfirmed'
            elif r['ci_high'] is not None and r['ci_high'] < -r['margin']:
                r['conclusion'] = 'quality_noninferiority_failed'
            else:
                r['conclusion'] = 'quality_noninferiority_unconfirmed'
        confirmed = r['primary_comparison'] and r['conclusion'] in ('quality_improvement_confirmed', 'storage_saving_confirmed')
        active = r.get('added_uses_R', False) or r.get('added_uses_A', False)
        r['ra_active_confirmed_gain'] = confirmed and active
        if not confirmed:
            r['benefit_attribution'] = 'no_confirmed_primary_gain' if r['primary_comparison'] else 'descriptive_contrast_only'
        elif not active:
            r['benefit_attribution'] = 'configuration_selection_gain_without_RA'
        elif family == 'ER':
            r['benefit_attribution'] = 'R_enabled_configuration_gain_A_not_enabled'
        elif family == 'EA':
            r['benefit_attribution'] = 'A_enabled_configuration_gain_R_not_enabled'
        else:
            r['benefit_attribution'] = 'ERA_configuration_gain_requires_ER_EA_contrasts_for_incremental_attribution'
    return result


def candidate_rows(costs, evaluations, split):
    indexed = index_evaluations(evaluations, split)
    rows = []
    for cost in _valid_costs(costs, split):
        matches = [m for (cid, _), m in indexed.items() if cid == cost['condition_id']]
        if not matches:
            rows.append(dict(cost, consumer=None, consumer_status='not_scored'))
        for m in matches:
            rows.append(dict(cost, consumer=m['consumer'], primary=m['primary'], score=m['score'],
                             mean_utility=m['mean_utility'], n_units=len(m['unit_ids']),
                             higher_is_better=m.get('higher_is_better', True)))
    return rows


def _csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(k for r in rows for k in r)) or ['empty']
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False, sort_keys=True) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})


def _fmt(value, digits=5):
    if value is None:
        return '—'
    return f'{value:.{digits}g}' if isinstance(value, float) else str(value)


def _link_path(path):
    value = str(Path(path).resolve()).replace('\\', '/')
    if value.startswith('/mnt/') and len(value) > 7 and value[6] == '/':
        return value[5].upper() + ':/' + value[7:]
    return value


def _table(rows, columns):
    if not rows:
        return '无符合本表范围的记录。\n'
    header = '| ' + ' | '.join(label for key, label in columns) + ' |\n'
    header += '| ' + ' | '.join('---' for _ in columns) + ' |\n'
    return header + ''.join('| ' + ' | '.join(_fmt(r.get(k)).replace('|', '\\|').replace('\n', ' ')
                                             for k, _ in columns) + ' |\n' for r in rows)


def _aggregate(rows):
    counts = Counter((r['dataset'], r['anchor_family'], r['pool'], r['goal'], r['primary'],
                      r['point_direction'], r['conclusion']) for r in rows)
    return [dict(zip(('dataset', 'anchor_family', 'pool', 'goal', 'primary', 'point_direction', 'conclusion'), k), count=v)
            for k, v in sorted(counts.items())]


def _shared_context_tables(metadata):
    """Count real shared data files once, separating them from decoder headers."""
    rows, totals = [], []
    for dataset, md in _metadata(metadata).items():
        contexts = md.get('shared_context', md.get('shared_storage', []))
        if isinstance(contexts, dict):
            contexts = [contexts]
        if not contexts:
            rows.append(dict(dataset=dataset, note='Shared context not enumerated by preparation; closeout must resolve this omission'))
            continue
        local = []
        for context in contexts:
            r = dict(dataset=dataset, **context)
            text = (str(r.get('name', ''))+' '+str(r.get('role', ''))+' '+str(r.get('accounting', ''))).lower()
            if ('decoder' in text or 'normalization' in text) and ('serialized' in text or 'per-condition' in text):
                category = 'decoder_metadata_in_each_complete_file'
            elif 'software' in text or 'fixed consumer algorithm' in text:
                category = 'common_software_not_prorated'
            elif 'shared downstream' in text or 'dictionary' in text or 'consumer config' in text or 'model parameter' in text:
                category = 'shared_downstream_context'
            elif 'evaluation' in text or 'preprocessing audit' in text:
                category = 'evaluation_only_context'
            else:
                category = 'other_declared_shared_context'
            size = r.get('bytes', 0)
            if isinstance(size, bool) or int(size) != size or size < 0:
                raise ValueError('Invalid shared context byte count')
            r.update(bytes=int(size), storage_category=category, unique_counted_bytes=0)
            local.append(r)
        priority = {'shared_downstream_context': 0, 'other_declared_shared_context': 1,
                    'evaluation_only_context': 2, 'common_software_not_prorated': 3,
                    'decoder_metadata_in_each_complete_file': 4}
        seen = set()
        for r in sorted(local, key=lambda x: priority[x['storage_category']]):
            identity = str(r.get('path', r.get('sha256', dataset+'/'+r.get('name', 'unnamed')))).replace('\\', '/')
            countable = r['storage_category'] not in ('common_software_not_prorated', 'decoder_metadata_in_each_complete_file')
            duplicate = identity in seen
            r['duplicate_context_reference'] = duplicate
            if countable and not duplicate:
                r['unique_counted_bytes'] = r['bytes']
                seen.add(identity)
        rows.extend(local)
        for category in sorted({r['storage_category'] for r in local}):
            grouped = [r for r in local if r['storage_category'] == category]
            note = ('Already charged to each actual JZF1 file; descriptive zero is not free decoder metadata'
                    if category == 'decoder_metadata_in_each_complete_file' else
                    'Common software not prorated into compressed data; zero is not its physical installed size'
                    if category == 'common_software_not_prorated' else
                    'Real listed artifact bytes; duplicate references counted once per dataset')
            totals.append(dict(dataset=dataset, storage_category=category,
                unique_bytes=sum(r['unique_counted_bytes'] for r in grouped),
                references=len(grouped), duplicate_references=sum(r['duplicate_context_reference'] for r in grouped),
                note=note))
        totals.append(dict(dataset=dataset, storage_category='all_listed_data_context',
            unique_bytes=sum(r['unique_counted_bytes'] for r in local), references=len(local),
            duplicate_references=sum(r['duplicate_context_reference'] for r in local),
            note='Sum of unique declared task/evaluation data context; excludes software and already-charged per-file decoder headers'))
    return rows, totals


def preprocessing_table(preprocessing_rows, metadata, replicates=REPLICATES):
    """Preserve Raw-original/Raw5 rows and add descriptive paired deltas."""
    rows, errors, grouped = [], [], defaultdict(dict)
    for source in preprocessing_rows or []:
        r = dict(source)
        representation = r.get('representation')
        if representation not in ('raw_nativefs', 'raw5Hz'):
            raise ValueError('Unknown preprocessing representation')
        if r.get('compressed') is not False or r.get('downsampling_counted_as_CR') is not False:
            raise ValueError('Preprocessing rows must explicitly exclude compression claims')
        if not math.isfinite(float(r.get('sampling_rate', 0))) or r.get('sampling_rate', 0) <= 0:
            raise ValueError('Invalid preprocessing sampling rate')
        metric = next(iter(index_evaluations([{**r, 'condition_id': 'preprocessing'}]).values()))
        r.update(metric)
        r.pop('condition_id', None)
        r['n_units'] = len(r['unit_ids'])
        rate = r.get('failure_rate')
        if rate is not None and (not math.isfinite(float(rate)) or not 0 <= rate <= 1):
            raise ValueError('Invalid preprocessing failure rate')
        key = (r['dataset'], str(r['split']).upper(), r['consumer'])
        if representation in grouped[key]:
            raise ValueError('Duplicate preprocessing comparison row')
        grouped[key][representation] = r
        rows.append(r)
    for key, pair in sorted(grouped.items()):
        if set(pair) != {'raw_nativefs', 'raw5Hz'}:
            errors.append('Missing Raw-native/Raw5 counterpart: '+str(key))
            continue
        original, raw5 = pair['raw_nativefs'], pair['raw5Hz']
        contrast = paired_contrast(raw5, original, replicates=replicates, key=('preprocessing',)+key)
        raw5.update(raw_native_score=original['score'], raw5_minus_native_score=raw5['score']-original['score'],
                    preprocessing_delta_utility=contrast['delta_utility'],
                    preprocessing_ci_low=contrast['ci_low'], preprocessing_ci_high=contrast['ci_high'],
                    preprocessing_inference='descriptive paired effect of common preprocessing; excluded from codec CR')
    for dataset, md in _metadata(metadata).items():
        if md.get('raw_original_comparison_required'):
            found = [key for key in grouped if key[0] == dataset and key[1] == 'TEST']
            if not found:
                errors.append('Required TEST preprocessing comparison missing: '+dataset)
            for consumer in (md.get('primary'), md.get('secondary')):
                if consumer and (dataset, 'TEST', consumer) not in grouped:
                    errors.append('Required TEST preprocessing consumer missing: '+dataset+'/'+consumer)
    return rows, errors


def _plots(out_dir, val_rows):
    """Plot measured VAL candidates only; this is not a TEST oracle frontier."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plots = []
    panels = sorted({(r['dataset'], r['backend'], r['L'], r['consumer']) for r in val_rows
                     if r.get('primary') and r.get('consumer')})
    colors = dict(native_E='#777777', E='#1f77b4', ER='#ff7f0e', EA='#2ca02c', ERA='#d62728', lossless='#000000')
    for dataset, backend, L, consumer in panels:
        fig, ax = plt.subplots(figsize=(6.2, 4.3))
        for family in FAMILIES:
            points = [r for r in val_rows if (r['dataset'], r['backend'], r['L'], r['consumer']) ==
                      (dataset, backend, L, consumer) and r['family'] == family and r['numerical_valid']]
            if points:
                ax.scatter([r['full_bytes']/1024 for r in points], [r['mean_utility'] for r in points],
                           s=13, alpha=.55, label=family, color=colors[family])
        ax.set(xlabel='Complete file size (KiB; lower is better)', ylabel='VAL utility (higher is better)',
               title=f'{dataset} / {backend} / L={L}\n{consumer}: all valid measured VAL candidates')
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
        fig.tight_layout()
        name = f'val_{dataset}_{backend}_L{L}_{consumer}.png'
        path = Path(out_dir)/'figures'/name
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=180)
        fig.savefig(path.with_suffix('.pdf'))
        plt.close(fig)
        plots.extend([path, path.with_suffix('.pdf')])
    return plots


def report(plan, test_costs, test_evaluations, metadata, out_dir, report_path,
           raw_evaluations=None, provenance=None, val_costs=None, val_evaluations=None,
           replicates=REPLICATES, make_plots=True, preprocessing_rows=None):
    """Write all results, negatives and unmatched points; return file bindings.

    The driver must freeze its TEST scoring gate before supplying TEST metrics.
    It should put the gate SHA and protocol SHA in provenance. This function
    verifies that they are present rather than inventing a post-hoc gate.
    """
    provenance = provenance or {}
    if not provenance.get('protocol_sha256') or not provenance.get('test_scoring_gate_sha256'):
        raise ValueError('Report requires the frozen protocol and TEST scoring gate identities')
    if plan.get('selection_used_test_scores') is not False:
        raise ValueError('Plan must explicitly forbid TEST-score selection')
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    comparisons = evaluate_plan(plan, test_costs, test_evaluations, replicates)
    incremental = incremental_comparisons(plan, test_costs, test_evaluations, replicates)
    test_rows = candidate_rows(test_costs, test_evaluations, 'TEST')
    val_rows = candidate_rows(val_costs, val_evaluations, 'VAL') if val_costs is not None and val_evaluations is not None else []
    raw_rows = list(index_evaluations(raw_evaluations, 'TEST').values()) if raw_evaluations else []
    shared, shared_totals = _shared_context_tables(metadata)
    preprocessing, preprocessing_errors = preprocessing_table(preprocessing_rows, metadata, replicates)
    main = [r for r in incremental if r['primary_comparison']]
    attribution_counts = Counter((r['dataset'], r['goal'], r['selected_constraint_pattern'],
                                  r['conclusion'], r['benefit_attribution']) for r in main)
    attribution = [dict(zip(('dataset', 'goal', 'selected_constraint_pattern', 'conclusion', 'benefit_attribution'), key), count=n)
                   for key, n in sorted(attribution_counts.items())]
    tables = dict(primary_joint_vs_denseE=main, anchor_comparisons=comparisons, incremental_ra=incremental, selection_plan=plan['comparisons'],
                  aggregate_directions=_aggregate(comparisons), test_candidates=test_rows,
                  val_candidates=val_rows, search_counts=plan['search_counts'], raw_test=raw_rows,
                  native_invalid=[r for r in val_rows+test_rows if r['family'] == 'native_E' and not r['numerical_valid']],
                  shared_context=shared, shared_context_totals=shared_totals, preprocessing=preprocessing,
                  attribution_counts=attribution)
    for name, rows in tables.items():
        _csv(out/(name+'.csv'), rows)
    plots = _plots(out, val_rows) if make_plots and val_rows else []
    headline = main
    summary = [dict(conclusion=k, count=v) for k, v in sorted(Counter(r['conclusion'] for r in headline).items())]
    datasets = []
    for name, md in _metadata(metadata).items():
        datasets.append(dict(dataset=name, evidence_role=md.get('evidence_role', md.get('role', 'see preparation')),
            n_train=md.get('n_train'), n_val=md.get('n_val'), n_test=md.get('n_test'),
            length=md.get('length'), unit=md.get('statistical_unit', md.get('unit', 'patient or independent record'))))
    sections = [
        '# JointZip：固定 E-only 基线的 E/R/A 联合选参实验\n',
        '本报告评价任务已知时的参数配置能力。联合参数空间包含更丰富的编码配置，但不保证严格优于 E-only。所有正、零、负和未匹配结果均保留；结论限于登记的数据、消费者、候选范围和搜索预算。\n',
        '## 1. 冻结协议与证据范围\n',
        '协议 SHA256：`'+str(provenance['protocol_sha256'])+'`；TEST 评分 gate SHA256：`'+str(provenance['test_scoring_gate_sha256'])+'`。选点只用 VAL；TEST 用于冻结点验证。已有 TEST 再分析、跨域外部验证和新合成 seed 的证据性质以数据准备清单为准。\n',
        _table(datasets, [('dataset','数据'),('evidence_role','证据性质'),('n_train','TRAIN'),('n_val','VAL'),('n_test','TEST'),('length','长度'),('unit','统计单位')]),
        '## 2. 实验与计费\n',
        '主基线为 framework E，另列 native E。锚点 E 为 1、0.25、0.0625。ER、EA、ERA 表示相应结构门槛启用；joint 在登记的联合网格中选参并允许 E 兜底。主比较为联合网格选点与稠密 E-only 选点：两者在同一锚点定义的预算/质量目标下分别使用 VAL 选参。两者搜索候选数相等不表示内部压缩调用、CPU 时间或调参成本相等。无损完整文件作为共同端点。原生数值无效条件保留并排除有效候选池。\n',
        '预算目标在 VAL 上选择不超过锚点完整字节且平均任务 utility 最大的候选；同质量目标在 VAL 点估计达到锚点减预定容差时选择最小完整文件，随后用 TEST 非劣检验确认。质量主结论同时要求 joint 对稠密 E、joint 对原锚点、稠密 E 对原锚点三项非劣，避免两侧选点均偏离目标后仍宣称达到了同一个质量目标。VAL 达标本身不是 TEST 非劣证据。对选定结构门槛执行的无标签字节校准（如有）保留原选点与最终测试点身份；它不能读取 TEST 任务评分。\n',
        'CR 的分子是实际待编码 float32 输入字节，分母是实际完整可独立解码文件字节，计入头、形状、归一化参数、native 码流、修正和无损回退。预处理压缩了样本数的收益不计入 CR。固定 TRAIN 字典、查询、模型和标签等共用上下文单独列账；这不意味着端到端系统可以不存储它们。\n',
        '只有实际整数文件大小相同才称精确同 CR；两侧 abs(B1−B0)/max(B1,B0)≤1% 才称近似同 CR。其他结果标为更小预算或预算超支，不把共同预算冒充实际同 CR。\n',
        '共用上下文按实际清单文件大小单独列账；同一数据集中的同一路径只计一次，TRAIN 字典标签也作为评价真值引用时不会重复相加。下表区分任务运行所需字典/参数、仅评价所需真值/原采样率审计数据、共用软件，以及已经计入每个完整压缩文件的恢复元数据。软件行和恢复元数据说明行中的零，不表示其物理存储为零或恢复元数据免费。\n',
        _table(shared_totals, [('dataset','数据'),('storage_category','上下文类型'),('unique_bytes','去重字节'),('references','清单条目'),('duplicate_references','重复引用'),('note','计费说明')]),
        '## 3. 主结果：joint 对同候选数稠密 E-only\n',
        _table(summary, [('conclusion','结论'),('count','数量')]),
        _table(headline, [('dataset','数据'),('backend','后端'),('anchor_epsilon','锚点 E'),('consumer','主消费者'),('goal','目标'),('added_configuration','joint 实际配置'),('base_bytes','稠密 E 字节'),('added_bytes','joint 字节'),('base_score','稠密 E 质量'),('added_score','joint 质量'),('ci_low','Δutility CI下'),('ci_high','CI上'),('cost_relation','成本关系'),('holm_p_superiority','优效校正 p'),('holm_p_noninferiority','非劣校正 p'),('conclusion','结论')]),
        'joint 是候选池名称，不表示最终一定启用了 R 或 A。若选中 E-only 或无损端点，即使其 TEST 结果优于稠密 E 选点，也仅记为配置选择/验证波动下的收益，不能归因于 R/A 新增价值。下表按实际启用约束和确认结论分别计数；启用 ERA 的胜出也不能自动证明新增 A 的独立价值，仍须查看 ER→ERA 与 EA→ERA 的对照。\n',
        _table(attribution, [('dataset','数据'),('goal','目标'),('selected_constraint_pattern','实际约束'),('conclusion','证据结论'),('benefit_attribution','归因范围'),('count','数量')]),
        '## 4. 全部改善、持平、下降与未匹配\n',
        '下表计数覆盖两类锚点、所有候选池、两个目标与全部消费者。点估计方向与证据结论分别记录；观察到改善不等于多重比较校正后确认改善，非劣未确认也不等于已经证明下降。\n',
        _table(tables['aggregate_directions'], [('dataset','数据'),('anchor_family','锚点'),('pool','候选池'),('goal','目标'),('primary','主指标'),('point_direction','点估计'),('conclusion','证据结论'),('count','数量')]),
        '## 5. R 已有收益与新增 A\n',
        'ERA 对 E 的优势不能全部归因于 A。incremental_ra.csv 分别列出 E→ER、E→EA、ER→ERA、EA→ERA 以及 E→joint 的冻结选点比较。各池独立按 VAL 选择；文件大小不同的对比须保留成本差，不能称同 CR。以下为全部主消费者、framework E 锚点的增量结果，区间为描述性固定点配对区间。\n',
        _table([r for r in incremental if r['primary'] and r['anchor_family']=='E'], [('dataset','数据'),('backend','后端'),('anchor_epsilon','E锚点'),('goal','目标'),('base_pool','基池'),('added_pool','新池'),('base_bytes','基字节'),('added_bytes','新字节'),('delta_utility','Δutility'),('ci_low','CI下'),('ci_high','CI上'),('cost_relation','成本关系'),('status','状态')]),
        '## 6. 统计、消费者与局限\n',
        'utility 统一以越高越好表示；MAE 使用负值，展示的 score 保留原指标方向。每患者/独立生成记录为配对统计单位，5,000 次 bootstrap、种子 20261117、95% 百分位区间。主比较只含主消费者、framework E 锚点下的 joint 对稠密 E：预算优效构成一个 Holm 家族。同质量采用交并检验，先取 joint 对稠密 E、joint 对锚点、稠密 E 对锚点三项非劣 p 的最大值，再在全部质量目标间 Holm 校正，同时要求三项区间均通过。各族包括所有登记的数据×后端×锚点，未匹配项按 p=1 保留。pairwise_storage_saving_descriptive 字段单独记录两池间的描述性节省，不替代锚点质量目标验证。固定锚点比较、辅助消费者和其余增量比较为描述性结果。推断条件于冻结的配置、消费者与样本来源，不能据此宣称任意任务泛化、编码速度或全局最优。\n',
        '结构敏感的机制数据用于检验 Figure 1 所说明的风险是否能在实际编码与下游任务中出现；构造反例本身不是实测压缩收益。严格消费者与较稳健消费者均应保留，IID 阴性对照和历史 Ford 等负面背景不因新正面结果而被替换。若 E-only 已达到同质量、更小存储，或 joint 选择 E 兜底，这正说明该面板没有观察到结构约束的额外存储价值。\n',
        '\n'.join('- '+str(note) for note in provenance.get('development_limitations', []))+'\n',
        '## 7. 预处理影响：Raw 原采样率与 Raw 5 Hz\n',
        '下表直接展示共同预处理前后的任务质量、失败率、有效参考数量和独立统计单位数。两种表示采用相同目标、失败回退和消费者规则；原采样率因数据来源不同而不同。Raw5 与原始 Raw 的差异是预处理影响，不属于 codec 的压缩收益，也不进入 CR 分子或分母的额外收益计算。Raw5 行的 Δutility 统一以正值表示任务改善，区间仅为描述性配对区间。\n',
        _table(preprocessing, [('dataset','数据'),('split','划分'),('representation','表示'),('sampling_rate','Hz'),('consumer','消费者'),('score','原方向质量'),('failure_count','失败数'),('failure_rate','失败率'),('invalid_reference_count','无效参考数'),('n_records_evaluable','有效窗'),('n_records_total','全部窗'),('n_units','独立单位'),('fallback_bpm','回退 bpm'),('preprocessing_delta_utility','Raw5 Δutility'),('preprocessing_ci_low','CI下'),('preprocessing_ci_high','CI上')]),
        ('预处理完整性问题：'+ '; '.join(preprocessing_errors)+'\n') if preprocessing_errors else '预处理配对与必要报告检查通过。\n',
        '## 8. 完整结果文件\n',
        '\n'.join('- ['+name+'.csv]('+_link_path(out/(name+'.csv'))+')' for name in tables)+'\n',
        '全部 VAL 散点图展示实际测量的有限候选；不是 TEST 事后最优前沿。\n',
        '\n'.join('- ['+p.name+']('+_link_path(p)+')' for p in plots)+'\n',
    ]
    text = '\n'.join(sections)
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(text, encoding='utf-8')
    (out/'REPORT_ZH.md').write_text(text, encoding='utf-8')
    expected = set(selected_ids(plan))
    got = {r['condition_id'] for r in test_costs}
    errors = list(preprocessing_errors)
    if expected-got:
        errors.append('Missing frozen selected TEST costs')
    if any(not r['numerical_valid'] for r in test_costs if r['family'] != 'native_E'):
        errors.append('Framework/lossless numerical failure')
    if any('not enumerated' in str(r.get('note', '')) for r in shared):
        errors.append('Shared context accounting is incomplete')
    files = [report_path, out/'REPORT_ZH.md'] + [out/(n+'.csv') for n in tables] + plots
    manifest = dict(passed=not errors, errors=errors, missing=sorted(expected-got),
        unexpected=[], comparisons=len(comparisons), incremental_comparisons=len(incremental),
        protocol_sha256=provenance['protocol_sha256'], scoring_gate_sha256=provenance['test_scoring_gate_sha256'],
        files={str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        provenance=provenance)
    (out/'ANALYSIS_CLOSEOUT.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    return manifest
