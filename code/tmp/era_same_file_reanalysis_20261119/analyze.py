"""Deterministic, same-file finite-pool reanalysis of existing measured candidates.

Reads CSVs and stats existing streams only. Does not import scientific producers,
encode/decode, score consumers, tune from a different input file, or mutate inputs.
"""
from pathlib import Path
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'docs/vldb/era_joint_search_20261117_artifacts/val_candidates.csv'
OUT = ROOT / 'docs/vldb/era_same_file_reanalysis_20261119_artifacts'
TOL = 1e-12
FAMILIES = {'E', 'ER', 'EA', 'ERA', 'native_E', 'lossless'}
BASE_COUNTS = {'E':144, 'ER':27, 'EA':27, 'ERA':81, 'native_E':9, 'lossless':1}

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1048576), b''): h.update(b)
    return h.hexdigest()

def local(s):
    return Path(s[5].upper()+':/'+s[7:]) if s.startswith('/mnt/') else Path(s)

def write_csv(name, rows, fields=None):
    assert rows or fields, name
    if fields is None:
        fields = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/name).open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='raise', lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def bo(s): return s == 'True'

def ckey(r): return r['condition_id']

def in_e(r): return r['family'] in {'E', 'lossless'}

def representative(rows):
    # Caller already enforces a quality tie within the declared numerical tolerance.
    return min(rows, key=lambda r:(r['_bytes'], not in_e(r), ckey(r)))

def budget_pick(pool, budget):
    eligible = [r for r in pool if r['_bytes'] <= budget]
    assert eligible
    best_u = max(r['_utility'] for r in eligible)
    return representative([r for r in eligible if r['_utility'] >= best_u-TOL])

def quality_pick(pool, target):
    eligible = [r for r in pool if r['_utility'] >= target-TOL]
    assert eligible
    b = min(r['_bytes'] for r in eligible)
    at_b = [r for r in eligible if r['_bytes'] == b]
    best_u = max(r['_utility'] for r in at_b)
    return representative([r for r in at_b if r['_utility'] >= best_u-TOL])

def frontier(pool):
    """Retain all tied configurations at each nondominated cost/utility point."""
    by_bytes = defaultdict(list)
    for r in pool: by_bytes[r['_bytes']].append(r)
    best_previous = -math.inf
    retained = []
    for b, rr in sorted(by_bytes.items()):
        u = max(r['_utility'] for r in rr)
        if u > best_previous+TOL:
            kept = sorted((r for r in rr if r['_utility'] >= u-TOL), key=ckey)
            rep = representative(kept)
            for r in kept:
                retained.append((r, len(kept), r['condition_id']==rep['condition_id']))
        best_previous = max(best_previous, u)
    return retained

def config(r):
    if r['family']=='lossless': return 'lossless'
    rho = r['rho'] if float(r['rho']) >= 0 else 'off'
    tau = r['tau'] if float(r['tau']) >= 0 else 'off'
    return f"{r['family']}(E={r['epsilon']},R={rho},A={tau})"

def relation(base_bytes, expanded_bytes):
    gap = abs(base_bytes-expanded_bytes)/max(base_bytes, expanded_bytes)
    if base_bytes == expanded_bytes: label = 'exact_same_cr'
    elif gap <= .01: label = 'approx_same_cr'
    elif expanded_bytes < base_bytes: label = 'smaller_file'
    else: label = 'larger_file'
    return label, gap

def compare(panel, e_pool, expanded_pool, anchor, goal, reference, direct_base=None):
    target = direct_base['_utility'] if direct_base is not None else anchor['_utility']
    if goal == 'budget':
        base = budget_pick(e_pool, anchor['_bytes'])
        added = budget_pick(expanded_pool, anchor['_bytes'])
        assert base['_bytes'] <= anchor['_bytes'] and added['_bytes'] <= anchor['_bytes']
        assert added['_utility'] >= base['_utility']-TOL
    else:
        base = direct_base if direct_base is not None else quality_pick(e_pool, target)
        added = quality_pick(expanded_pool, target)
        assert added['_bytes'] <= base['_bytes']
        assert min(base['_utility'], added['_utility']) >= target-TOL
    delta = added['_utility']-base['_utility']
    better, tied = delta > TOL, abs(delta) <= TOL
    smaller = added['_bytes'] < base['_bytes']
    rel, gap = relation(base['_bytes'], added['_bytes'])
    if goal == 'budget':
        outcome = ('task_better' if better else 'same_task_smaller_file' if smaller else 'same_task_same_file')
    else:
        outcome = ('smaller_file_at_common_target' if smaller else
                   'same_bytes_better_task' if better else 'same_bytes_same_task')
    row = dict(dataset=panel[0], backend=panel[1], L=panel[2], consumer=panel[3],
        primary=bo(anchor['primary']), source_split='VAL', interpretation='same_input_file_instance',
        input_windows=int(anchor['n_windows']), raw_bytes=int(anchor['raw_bytes']),
        goal=goal, reference=reference, anchor_id=anchor['condition_id'],
        anchor_epsilon=anchor['epsilon'], anchor_bytes=anchor['_bytes'],
        anchor_score=float(anchor['score']), anchor_utility=anchor['_utility'],
        target_utility=target if goal=='quality' else '', budget_bytes=anchor['_bytes'] if goal=='budget' else '',
        direct_match_to_dense_actual_utility=direct_base is not None,
        quality_comparison_tolerance=TOL, e_pool_count=len(e_pool), expanded_pool_count=len(expanded_pool))
    for label, r in [('base',base),('expanded',added)]:
        row.update({f'{label}_{k}':r[k] for k in ['condition_id','family','epsilon','rho','tau','origin','stream_path','stream_sha256','reconstruction_sha256']})
        row.update({f'{label}_configuration':config(r), f'{label}_bytes':r['_bytes'],
            f'{label}_CR':int(r['raw_bytes'])/r['_bytes'],f'{label}_score':float(r['score']),
            f'{label}_utility':r['_utility'],f'{label}_uses_R':float(r['rho'])>=0 and r['family']!='lossless',
            f'{label}_uses_A':float(r['tau'])>=0 and r['family']!='lossless'})
    row.update(delta_utility=delta, task_better=better, task_tied=tied, task_lower=delta < -TOL,
        smaller_file=smaller,same_task_smaller_file=tied and smaller,
        cost_relation=rel, byte_gap_fraction=gap,exact_same_cr=base['_bytes']==added['_bytes'],
        approximate_same_cr=base['_bytes']!=added['_bytes'] and gap <= .01,
        byte_savings_fraction=1-added['_bytes']/base['_bytes'],cr_ratio=base['_bytes']/added['_bytes'],
        expanded_no_more_bytes=added['_bytes']<=base['_bytes'],
        expanded_vs_base_zero_tolerance_noninferior=delta>=-TOL,
        pareto_dominates_base=added['_bytes']<=base['_bytes'] and delta>=-TOL and (smaller or better),
        both_meet_common_quality_target=(min(base['_utility'],added['_utility'])>=target-TOL) if goal=='quality' else '',
        both_within_budget=(max(base['_bytes'],added['_bytes'])<=anchor['_bytes']) if goal=='budget' else '',
        same_reconstruction=base['reconstruction_sha256']==added['reconstruction_sha256'],
        outcome=outcome,inference='descriptive_exact_measured_finite_pool; no CI or p-value')
    return row

def aggregate(rows):
    out=[]
    keys=sorted({(r['dataset'],r['primary'],r['goal']) for r in rows})
    for dataset, primary, goal in keys:
        rr=[r for r in rows if (r['dataset'],r['primary'],r['goal'])==(dataset,primary,goal)]
        out.append(dict(dataset=dataset,primary=primary,goal=goal,comparisons=len(rr),
            outcome_counts=dict(sorted(Counter(r['outcome'] for r in rr).items())),
            task_better=sum(r['task_better'] for r in rr),task_tied=sum(r['task_tied'] for r in rr),
            task_lower=sum(r['task_lower'] for r in rr),smaller_file=sum(r['smaller_file'] for r in rr),
            same_task_smaller_file=sum(r['same_task_smaller_file'] for r in rr),
            pareto_dominates_base=sum(r['pareto_dominates_base'] for r in rr),
            selected_family_counts=dict(sorted(Counter(r['expanded_family'] for r in rr).items())),
            exact_or_approx_same_cr_task_better=sum(r['task_better'] and r['cost_relation'] in {'exact_same_cr','approx_same_cr'} for r in rr)))
    return out

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with SOURCE.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        fields=list(reader.fieldnames)
        source_rows=list(reader)
    assert len(source_rows)==5828
    source_sha=digest(SOURCE)
    assert source_sha=='30849b87a4f7897786937ba09b701e22641596bf4a1eb483cc2b0d725f82da1a'
    rows=[]
    condition_rows={}
    panels=defaultdict(list)
    for raw in source_rows:
        r=dict(raw)
        assert r['split']=='VAL' and r['family'] in FAMILIES and bo(r['numerical_valid'])
        assert int(r['enabled_numerical_pass'])==int(r['n_windows'])
        r['_bytes']=int(r['full_bytes']);r['_utility']=float(r['mean_utility'])
        assert math.isfinite(r['_utility']) and math.isfinite(float(r['score']))
        expected=float(r['score'])*(1 if bo(r['higher_is_better']) else -1)
        assert abs(r['_utility']-expected)<TOL
        panels[(r['dataset'],r['backend'],r['L'],r['consumer'])].append(r)
        if r['condition_id'] in condition_rows:
            old=condition_rows[r['condition_id']]
            assert all(old[k]==r[k] for k in ['full_bytes','raw_bytes','n_windows','stream_sha256','reconstruction_sha256'])
        else: condition_rows[r['condition_id']]=r
        rows.append(r)
    assert len(condition_rows)==2914 and len(panels)==20
    assert set(Counter(r['condition_id'] for r in rows).values())=={2}
    evidence=[]
    for cid,r in sorted(condition_rows.items()):
        p=local(r['stream_path'])
        assert p.is_file() and p.stat().st_size==r['_bytes'],cid
        evidence.append(dict(condition_id=cid,path=p.as_posix(),actual_bytes=p.stat().st_size,declared_bytes=r['_bytes'],
            matches=True,declared_stream_sha256=r['stream_sha256'],hash_recomputed=False))
    candidates=[]
    for r in sorted(rows,key=lambda x:(x['dataset'],x['backend'],x['consumer'],x['condition_id'])):
        base=r['origin']!='byte_calibration'
        item={k:r[k] for k in fields}
        item.update(source_csv=SOURCE.as_posix(),source_csv_sha256=source_sha,source_split=r['split'],
            analysis_role='same_input_file_measured_candidate',unified_base_grid=base,
            e_pool_member=base and in_e(r),expanded_pool_member=base and r['family']!='native_E',
            native_reference_member=base and r['family']=='native_E',supplement_only=not base)
        candidates.append(item)
    write_csv('all_candidates.csv',candidates)
    write_csv('extra_24_candidates_supplement.csv',[r for r in candidates if r['supplement_only']])
    write_csv('stream_size_checks.csv',evidence)
    coverage=[];frontiers=[];anchors=[];raw_targets=[];grid_budgets=[];direct_matches=[];grid_direct=[]
    for panel,rr in sorted(panels.items()):
        base=[r for r in rr if r['origin']!='byte_calibration']
        assert dict(Counter(r['family'] for r in base))==BASE_COUNTS,(panel,Counter(r['family'] for r in base))
        assert len({(r['raw_bytes'],r['n_windows'],r['split']) for r in rr})==1
        e_pool=[r for r in base if in_e(r)]
        expanded_pool=[r for r in base if r['family']!='native_E']
        assert len(e_pool)==145 and len(expanded_pool)==280
        assert {ckey(r) for r in e_pool} <= {ckey(r) for r in expanded_pool}
        e_grid=[r for r in e_pool if r['family']=='E']
        assert len(e_grid)==144 and len({float(r['epsilon']) for r in e_grid})==144
        coverage.append(dict(dataset=panel[0],backend=panel[1],L=panel[2],consumer=panel[3],primary=bo(rr[0]['primary']),
            source_split='VAL',n_windows=int(rr[0]['n_windows']),raw_bytes=int(rr[0]['raw_bytes']),
            existing_conditions=len(rr),base_conditions=len(base),e_pool_count=len(e_pool),expanded_pool_count=len(expanded_pool),
            native_reference_count=9,extra_conditions=len(rr)-len(base),all_files_present_and_bytes_matched=True,
            enabled_numerical_windows_passed=True,e_pool_subset_expanded=True,
            unique_E_grid_budget_count=len({r['_bytes'] for r in e_grid})))
        for name,pool in [('dense_E',e_pool),('expanded',expanded_pool)]:
            for r,ties,is_rep in frontier(pool):
                f={k:r[k] for k in fields}
                f.update(pool=name,source_split='VAL',quality_tolerance=TOL,point_tie_configurations=ties,
                    representative_at_point=is_rep,all_point_ties_preserved=True,
                    outside_dense_E_dominance_envelope=not any(e['_bytes']<=r['_bytes'] and e['_utility']>=r['_utility']-TOL for e in e_pool))
                frontiers.append(f)
        for epsilon in [1.0,.25,.0625]:
            aa=[r for r in e_grid if float(r['epsilon'])==epsilon]
            assert len(aa)==1
            for goal in ['budget','quality']:
                anchors.append(compare(panel,e_pool,expanded_pool,aa[0],goal,'fixed_E_anchor'))
            direct_matches.append(compare(panel,e_pool,expanded_pool,aa[0],'quality',
                'direct_match_selected_dense_actual_utility_for_fixed_E_anchor',
                direct_base=quality_pick(e_pool,aa[0]['_utility'])))
        raw=[r for r in e_pool if r['family']=='lossless']
        assert len(raw)==1
        row=compare(panel,e_pool,expanded_pool,raw[0],'quality','lossless_task_score_as_Raw_reference')
        row['reference_is_theoretical_quality_upper_bound']=False
        raw_targets.append(row)
        direct_row=compare(panel,e_pool,expanded_pool,raw[0],'quality',
            'direct_match_selected_dense_actual_utility_for_Raw_reference',
            direct_base=quality_pick(e_pool,raw[0]['_utility']))
        direct_row['reference_is_theoretical_quality_upper_bound']=False
        direct_matches.append(direct_row)
        for e in sorted(e_grid,key=lambda r:(float(r['epsilon']),ckey(r))):
            grid_budgets.append(compare(panel,e_pool,expanded_pool,e,'budget','each_measured_dense_E_budget'))
            grid_direct.append(compare(panel,e_pool,expanded_pool,e,'quality',
                'direct_match_dense_optimum_actual_utility_at_each_measured_E_quality_target',
                direct_base=quality_pick(e_pool,e['_utility'])))
    assert len(anchors)==120 and len(raw_targets)==20 and len(grid_budgets)==2880
    assert len(direct_matches)==80 and len(grid_direct)==2880
    assert all(r['expanded_vs_base_zero_tolerance_noninferior'] and r['expanded_no_more_bytes'] for r in direct_matches+grid_direct)
    write_csv('coverage.csv',coverage)
    write_csv('pareto_frontiers.csv',frontiers)
    write_csv('anchor_comparisons_120.csv',anchors)
    write_csv('raw_quality_comparisons_20.csv',raw_targets)
    write_csv('dense_E_grid_budget_comparisons_2880.csv',grid_budgets)
    write_csv('direct_quality_matches.csv',direct_matches)
    write_csv('dense_E_grid_direct_quality_matches_2880.csv',grid_direct)
    write_csv('anchor_outcome_counts.csv',[{**r,'outcome_counts':json.dumps(r['outcome_counts'],sort_keys=True),'selected_family_counts':json.dumps(r['selected_family_counts'],sort_keys=True)} for r in aggregate(anchors)])
    summary={
        'schema':'jointzip.same-file-nested-pool-reanalysis.v1','analysis_date':'2026-11-19',
        'passed':True,'errors':[],'source_csv':SOURCE.as_posix(),'source_csv_sha256':source_sha,
        'source_split_name':'VAL','interpretation':'Same input file search; historical split name is retained solely for provenance.',
        'source_unique_conditions':len(condition_rows),'source_metric_rows':len(rows),'base_unique_conditions':2890,
        'supplement_only_unique_conditions':24,'panels':10,'consumer_panels':20,
        'main_pool_definition':{'dense_E':'144 base E + shared lossless =145','expanded':'all 144 base E +27 ER+27 EA+81 ERA+shared lossless =280','native':'9 separate reference points'},
        'scope':'Finite-pool optimum on each existing entire input file; common E/R/A across all windows in that file; not per-window independent files.',
        'accounting':'Actual complete stream byte lengths verified with stat, including existing decoder metadata; no average per-window byte estimates.',
        'stream_checks':{'count':len(evidence),'all_match':True,'sha_recomputed':False,'reason':'Original CSV/source hashes retained; this analysis verifies actual byte lengths, not a repeat full scientific artifact audit.'},
        'selection':{'tolerance':TOL,'budget':'max utility within anchor bytes; quality ties choose minimum bytes, then E-pool membership, then condition_id',
            'quality':'minimum bytes satisfying reference utility with zero substantive margin; at same bytes maximize utility, ties prefer E-pool then condition_id',
            'quality_claim':'Common reference target attained by both; expanded need not match any incidental utility overshoot of dense_E. Pairwise utility difference is always reported.',
            'frontier':'All cost/utility-tied configurations retained within 1e-12 utility comparison tolerance; original precision preserved.',
            'inference':'Descriptive same-file finite measured pools only; no CI, p-value, or revised old TEST confirmation claim.'},
        'anchor_counts':aggregate(anchors),'raw_reference_counts':aggregate(raw_targets),
        'direct_anchor_quality_counts':aggregate([r for r in direct_matches if 'fixed_E_anchor' in r['reference']]),
        'direct_Raw_reference_quality_counts':aggregate([r for r in direct_matches if 'Raw_reference' in r['reference']]),
        'dense_E_grid_direct_quality_counts':aggregate(grid_direct),
        'direct_quality_note':'Both direct tables first select the minimum-byte dense E pool optimum meeting the reference target, then require expanded utility >= that chosen dense actual utility with numerical tolerance only. The full-grid references are the 144 measured E candidate utility targets, but the baseline is always optimized over the entire dense E pool, never merely the reference candidate.',
        'dense_E_grid_budget_counts':aggregate(grid_budgets),
        'grid_note':'2880 rows are 144 measured E-budget requests per consumer panel; duplicate byte budgets and reused configurations are not independent replications.',
        'frontier_counts':[dict(dataset=k[0],backend=k[1],consumer=k[2],pool=k[3],configuration_rows=v)
            for k,v in sorted(Counter((r['dataset'],r['backend'],r['consumer'],r['pool']) for r in frontiers).items())],
        'new_frontier_representative_counts':[dict(dataset=k[0],backend=k[1],consumer=k[2],representative_points=v)
            for k,v in sorted(Counter((r['dataset'],r['backend'],r['consumer']) for r in frontiers
                if r['pool']=='expanded' and r['representative_at_point'] and r['outside_dense_E_dominance_envelope']).items())],
        'dataset_key_results':{},
    }
    for ds in sorted({r['dataset'] for r in anchors}):
        rr=[r for r in anchors if r['dataset']==ds and r['primary']]
        positive=[r for r in rr if r['task_better'] or r['smaller_file']]
        summary['dataset_key_results'][ds]={
            'primary_anchor_rows':len(rr),'positive_descriptive_rows':len(positive),
            'positive_rows':[ {k:r[k] for k in ['backend','anchor_epsilon','goal','base_configuration','expanded_configuration','base_bytes','expanded_bytes','base_score','expanded_score','delta_utility','byte_savings_fraction','cost_relation','outcome']} for r in positive],
            'raw_reference_rows':[{k:r[k] for k in ['backend','consumer','primary','anchor_score','base_configuration','expanded_configuration','base_bytes','expanded_bytes','base_score','expanded_score','byte_savings_fraction','outcome']} for r in raw_targets if r['dataset']==ds]
            ,'direct_Raw_reference_rows':[{k:r[k] for k in ['backend','consumer','primary','anchor_score','target_utility','base_configuration','expanded_configuration','base_bytes','expanded_bytes','base_score','expanded_score','byte_savings_fraction','outcome']} for r in direct_matches if r['dataset']==ds and 'Raw_reference' in r['reference']]
        }
    summary['output_csv_hashes']={p.name:digest(p) for p in sorted(OUT.glob('*.csv'))}
    summary['script_sha256']=digest(Path(__file__))
    (OUT/'SUMMARY.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'passed':True,'output':OUT.as_posix(),'conditions':2914,'base':2890,'anchor_rows':120,'raw_rows':20,'grid_rows':2880,'frontier_rows':len(frontiers),'summary_sha256':digest(OUT/'SUMMARY.json')},ensure_ascii=False))
    for r in summary['anchor_counts']: print(json.dumps(r,ensure_ascii=False))

if __name__=='__main__': main()
