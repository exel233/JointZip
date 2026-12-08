"""Checkpointed new experiment: small VAL pilot, frozen search, held-out evaluation."""
from __future__ import annotations
import argparse
import copy
import fcntl
import json
import math
import os
from pathlib import Path
import time
import traceback
from . import runtime as rt
from . import compression as cp
from . import protocol


def stage(name, **details):
    value=dict(phase=name,updated_utc=rt.now(),**details)
    rt.write(rt.RUN/'STATUS.json',value)
    print(json.dumps(value),flush=True)


def commit(path,value):
    if Path(path).exists():
        if rt.read(path)!=value:
            raise RuntimeError('Committed decision differs: '+str(path))
    else:
        rt.write(path,value)
    return value


def costs(metadata,specs,split,workers,binding,out_root=None,cache_root=None):
    cp.compress(metadata,specs,split,workers,binding,out_root,cache_root)
    return cp.assemble(metadata,specs,split,binding,out_root)


def score(cost_rows,split,binding,gate=None,indices=None,out_root=None):
    from . import data_consumers as dc
    import numpy as np
    output={}
    out_root=rt.RESULTS if out_root is None else Path(out_root)
    for c in cost_rows:
        cid=c['condition_id']
        path=out_root/'consumers'/split/(cid+'.json')
        ix=None if indices is None else indices[c['dataset']]
        expected=dict(protocol_sha256=binding,reconstruction_sha256=c['reconstruction_sha256'],
            scoring_gate_sha256=rt.digest(gate) if gate else None,indices=ix,
            input_binding_sha256=rt.sha(rt.DATA/('TEST_BINDING.json' if split=='test' else 'PREPARATION.json')))
        if path.exists():
            saved=rt.read(path)
            if saved['binding']!=expected:
                raise RuntimeError('Consumer binding mismatch: '+cid)
            value=saved['evaluation']
        else:
            if rt.sha(c['reconstruction_path'])!=c['reconstruction_sha256']:
                raise RuntimeError('Changed reconstruction before scoring')
            value=dc.evaluate(rt.DATA,c['dataset'],split,np.load(c['reconstruction_path'],allow_pickle=False),
                allow_test=split=='test',scoring_gate=(rt.RUN/'TEST_SCORING_GATE.json') if gate else None,indices=ix)
            rt.write(path,dict(binding=expected,evaluation=value))
        output[cid]=value
        print(json.dumps(dict(stage='consumer',split=split,condition=cid)),flush=True)
    return output


def raw_score(metadata,split,binding,gate=None,indices=None,out_root=None):
    from . import data_consumers as dc
    import numpy as np
    output={}
    out_root=rt.RESULTS if out_root is None else Path(out_root)
    for d,m in metadata.items():
        ix=None if indices is None else indices[d]
        source=cp.input_values(metadata,d,split)
        # Pilot metadata already holds exactly the selected rows.
        value=dc.evaluate(rt.DATA,d,split,np.asarray(source),allow_test=split=='test',
            scoring_gate=(rt.RUN/'TEST_SCORING_GATE.json') if gate else None,indices=ix)
        rt.write(out_root/'consumers'/split/('raw_'+d+'.json'),dict(protocol_sha256=binding,evaluation=value))
        output[d]=value
    return output


def _trim_context(entry,indices):
    context=entry.get('normalization_context')
    if context:
        context['window_record_ids']=[context['window_record_ids'][i] for i in indices]
        used=set(context['window_record_ids'])
        context['records']=[r for r in context['records'] if r['id'] in used]


def pilot(workers):
    from . import data_consumers as dc
    import numpy as np
    prep=dc.prepare(rt.DATA,include_test=False)
    metadata=copy.deepcopy(prep['datasets'])
    indices={}
    for d,m in metadata.items():
        x=cp.input_values(metadata,d,'val')
        count=min(len(x),16 if ('Weak' in d or 'weak' in d) else 8)
        ix=np.linspace(0,len(x)-1,count,dtype=int).tolist()
        indices[d]=ix
        path=rt.DATA/'pilot'/(d+'_val.npy')
        rt.save_npy(path,np.asarray(x[ix]))
        m['splits']['val']['values_path']=str(path)
        m['n_val']=count
        _trim_context(m['splits']['val'],ix)
    specs=protocol.pilot_roster(metadata)
    binding=rt.digest(dict(metadata=metadata,specs=specs,
        producers={str(p):rt.sha(p) for p in [Path(cp.__file__),Path(dc.__file__),Path(rt.__file__)]}))
    root=rt.RESULTS/'pilot'/binding[:16]
    stage('pilot_VAL',conditions=len(specs),indices=indices,output=str(root))
    started=time.monotonic()
    rows=costs(metadata,specs,'val',workers,binding,root,rt.WORK/'pilot_cache')
    evaluations=score(rows,'val',binding,indices=indices,out_root=root)
    raw=raw_score(metadata,'val',binding,indices=indices,out_root=root)
    errors=[]
    for c in rows:
        if c['family']!='native_E' and not c['numerical_valid']:
            errors.append('enabled constraint invalid: '+c['condition_id'])
        if Path(c['stream_path']).stat().st_size!=c['full_bytes']:
            errors.append('stored byte mismatch')
        if c['family']=='lossless':
            actual={m['consumer']:m for m in evaluations[c['condition_id']]['metrics']}
            for m in raw[c['dataset']]['metrics']:
                other=actual[m['consumer']]
                if other['unit_ids']!=m['unit_ids'] or other['utility']!=m['utility']:
                    errors.append('lossless raw consumer mismatch: '+c['condition_id'])
    rt.write(root/'COSTS.json',rows)
    rt.write(root/'EVALUATIONS.json',evaluations)
    summary=[]
    byid={r['condition_id']:r for r in rows}
    for base in rows:
        if base['family']!='E' or base['epsilon'] not in protocol.ANCHORS:
            continue
        for metric in evaluations[base['condition_id']]['metrics']:
            q=float(np.mean(metric['utility']))
            for c in rows:
                if (c['dataset'],c['backend'],c['L'])!=(base['dataset'],base['backend'],base['L']):
                    continue
                if not c['numerical_valid'] or c['family']=='native_E':
                    continue
                got=next(m for m in evaluations[c['condition_id']]['metrics'] if m['consumer']==metric['consumer'])
                summary.append(dict(anchor_id=base['condition_id'],candidate_id=c['condition_id'],
                    dataset=c['dataset'],backend=c['backend'],consumer=metric['consumer'],
                    anchor_bytes=base['full_bytes'],candidate_bytes=c['full_bytes'],
                    utility_gain=float(np.mean(got['utility']))-q,
                    relative_bytes_gap=abs(c['full_bytes']-base['full_bytes'])/max(c['full_bytes'],base['full_bytes']),
                    within_budget=c['full_bytes']<=base['full_bytes']))
    rt.write(root/'ALL_PILOT_COMPARISONS.json',summary)
    seconds=time.monotonic()-started
    total_bytes=sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
    receipt=dict(passed=not errors,errors=errors,conditions=len(specs),
        windows=sum(c['n_windows'] for c in rows),seconds=seconds,output=str(root),
        output_bytes=total_bytes,indices=indices,binding=binding,
        costs_sha256=rt.sha(root/'COSTS.json'),evaluations_sha256=rt.sha(root/'EVALUATIONS.json'),
        comparisons_sha256=rt.sha(root/'ALL_PILOT_COMPARISONS.json'),
        scientific_inference='TRAIN/VAL feasibility pilot only; no TEST accessed; no significance or final benefit claim',
        formal_grid_changed_by_quality=False,completed_utc=rt.now())
    rt.write(rt.RUN/'PILOT_COMPLETE.json',receipt)
    stage('pilot_complete',passed=receipt['passed'],conditions=len(specs),seconds=seconds)
    if errors:
        raise RuntimeError('Pilot checks failed: '+repr(errors))
    return prep,receipt


def _calibrate(prep,plan,test_costs,all_specs,workers,binding):
    """Cost-only calibration for preselected R/A, never evaluates a TEST consumer."""
    refs={s['condition_id']:s for s in all_specs}
    observed={c['condition_id']:c for c in test_costs}
    decisions=[]
    # API uses anchor_id/selected_id, and calibration is only attached to budget rows.
    requests={}
    for row in plan['comparisons']:
        if (row.get('goal')!='budget' or not row.get('selected_id') or not row.get('primary')
                or row.get('anchor_family')!='E' or row.get('pool') not in ('E','joint')):
            continue
        selected=refs[row['selected_id']]
        if selected['family']=='lossless':
            continue
        if not row.get('anchor_id') or row['anchor_id'] not in observed:
            continue
        key=(row['anchor_id'],row['selected_id'])
        requests.setdefault(key,dict(anchor=row['anchor_id'],selected=row['selected_id'],spec=selected,
            ids={row['selected_id']},lower=max(min(protocol.E_GRID),selected['epsilon']/2),upper=min(max(protocol.E_GRID),selected['epsilon']*2)))
    per_panel={}
    for round_index in range(5):
        proposals={}
        for key,req in sorted(requests.items()):
            anchor=observed[req['anchor']]
            known=[observed[c] for c in req['ids']]
            valid=[c for c in known if c['numerical_valid']]
            if any(abs(c['full_bytes']-anchor['full_bytes'])/max(c['full_bytes'],anchor['full_bytes'])<=.01 for c in valid):
                continue
            base=req['spec']
            panel=(base['dataset'],base['backend'],base['L'])
            if round_index==0:
                eps=[req['lower'],req['upper']]
            else:
                ordered=sorted(valid,key=lambda c:c['epsilon'])
                brackets=[(a,b) for a,b in zip(ordered,ordered[1:])
                    if (a['full_bytes']-anchor['full_bytes'])*(b['full_bytes']-anchor['full_bytes'])<0]
                brackets.sort(key=lambda pair:(math.log(pair[1]['epsilon']/pair[0]['epsilon']),pair[0]['epsilon']))
                eps=[math.sqrt(brackets[0][0]['epsilon']*brackets[0][1]['epsilon'])] if brackets else []
            for e in eps:
                s=cp.spec(base['dataset'],base['backend'],base['L'],base['family'],e,base['rho'],base['tau'],origin='byte_calibration')
                cid=s['condition_id']
                if cid in observed:
                    req['ids'].add(cid)
                elif cid in proposals:
                    req['ids'].add(cid)
                elif per_panel.get(panel,0)<40:
                    proposals[cid]=s
                    req['ids'].add(cid)
                    per_panel[panel]=per_panel.get(panel,0)+1
        new=list(proposals.values())
        commit(rt.RUN/'calibration'/f'round_{round_index}.json',dict(round=round_index,specs=new,task_scores_used=False))
        if not new:
            # Existing endpoint files may have just joined a request. A later
            # bounded round can now bisect that measured bracket.
            continue
        stage('TEST_byte_calibration',round=round_index,new_conditions=len(new))
        rows=costs(prep['datasets'],new,'test',workers,binding)
        test_costs.extend(rows)
        observed.update({c['condition_id']:c for c in rows})
        refs.update(proposals)
        decisions.extend(new)
    for row in plan['comparisons']:
        key=(row['anchor_id'],row.get('selected_id'))
        if (row.get('goal')!='budget' or key not in requests or not row.get('primary')
                or row.get('anchor_family')!='E' or row.get('pool') not in ('E','joint')):
            continue
        req=requests[key]
        anchor=observed[req['anchor']]
        eligible=[observed[i] for i in req['ids'] if observed[i]['numerical_valid']]
        eligible.sort(key=lambda c:(abs(c['full_bytes']-anchor['full_bytes'])/max(c['full_bytes'],anchor['full_bytes']),c['full_bytes']>anchor['full_bytes'],c['condition_id']))
        if eligible:
            chosen=eligible[0]
            row['calibrated_condition_id']=chosen['condition_id']
            row['calibration']=dict(task_scores_used=False,mode='TEST_bytes_only_fixed_VAL_R_A',
                original_VAL_id=row['selected_id'],candidate_ids=sorted(req['ids']),
                relative_bytes_gap=abs(chosen['full_bytes']-anchor['full_bytes'])/max(chosen['full_bytes'],anchor['full_bytes']))
    return plan,test_costs,decisions


def integrity(prep,test_costs,test_evals,raw,expected_ids):
    errors=[]
    ids={c['condition_id'] for c in test_costs}
    missing=sorted(set(expected_ids)-ids)
    if len(ids)!=len(test_costs): errors.append('duplicate TEST costs')
    if set(test_evals)!=ids: errors.append('TEST consumer roster differs')
    for c in test_costs:
        for k,h in [('stream_path','stream_sha256'),('reconstruction_path','reconstruction_sha256')]:
            if rt.sha(c[k])!=c[h]: errors.append('changed '+c[k])
        if Path(c['stream_path']).stat().st_size!=c['full_bytes']: errors.append('bytes mismatch')
        if c['family']!='native_E' and not c['numerical_valid']: errors.append('constraint invalid')
        if c['raw_bytes']!=c['n_windows']*prep['datasets'][c['dataset']]['length']*4: errors.append('denominator mismatch')
        got=test_evals[c['condition_id']]['metrics']
        if len(got)!=2: errors.append('expected two consumers')
        if c['family']=='lossless':
            for m in got:
                ref=next(q for q in raw[c['dataset']]['metrics'] if q['consumer']==m['consumer'])
                if m['utility']!=ref['utility'] or m['unit_ids']!=ref['unit_ids']: errors.append('lossless metric mismatch')
    return dict(passed=not errors and not missing,errors=errors,missing=missing,unexpected=[],
        conditions=len(ids),consumer_metrics=sum(len(v['metrics']) for v in test_evals.values()),reviewed_utc=rt.now())


def verify_test_binding(prep,binding):
    """Check heldout arrays AND labels, plus original-source identities."""
    path=rt.DATA/'TEST_BINDING.json'
    if rt.sha(path)!=prep['test_binding']['sha256']:
        raise RuntimeError('TEST binding file changed')
    saved=rt.read(path)
    if saved['freeze_token']!=binding or saved['preparation_sha256']!=rt.sha(rt.DATA/'PREPARATION.json'):
        raise RuntimeError('TEST binding protocol/preparation identity differs')
    checked={}
    for d,m in prep['datasets'].items():
        entry=m['splits']['test']
        artifacts=list(entry['artifacts'])+list(entry.get('sources',[]))
        artifacts += [a['source'] for a in entry.get('annotation_format_audits',[])]
        for a in artifacts:
            source=rt.DATA/a['path']
            if source.stat().st_size!=a['bytes'] or rt.sha(source)!=a['sha256']:
                raise RuntimeError('Changed heldout artifact: '+str(source))
            checked[str(source)]=a['sha256']
    return dict(passed=True,protocol_sha256=binding,test_binding_sha256=rt.sha(path),artifacts=checked)


def run(workers):
    from . import data_consumers as dc
    from . import analysis
    p=protocol.verify()
    binding=rt.sha(rt.RUN/'PROTOCOL.json')
    prep=p['preparation']
    specs=p['base_conditions']
    stage('formal_VAL_grid',conditions=len(specs))
    val_costs=costs(prep['datasets'],specs,'val',workers,binding)
    commit(rt.RESULTS/'VAL_COSTS.json',val_costs)
    stage('formal_VAL_scoring')
    val_evals=score(val_costs,'val',binding)
    raw_val=raw_score(prep['datasets'],'val',binding)
    preprocessing=dc.evaluate_preprocessing(rt.DATA,'val')
    rt.write(rt.RESULTS/'PREPROCESSING_VAL.json',preprocessing)
    rt.write(rt.RESULTS/'VAL_EVALUATIONS.json',val_evals)
    plan=analysis.make_plan(val_costs,val_evals,prep['datasets'],anchors=protocol.ANCHORS)
    commit(rt.RUN/'VAL_SELECTION_PLAN.json',plan)
    stage('bind_heldout_TEST',selected=len(plan['selected_condition_ids']))
    prepared=dc.prepare(rt.DATA,include_test=True,freeze_token=binding)
    # The data module returns augmented metadata; the protocol's TRAIN/VAL manifest remains immutable.
    prep=prepared
    rt.write(rt.RUN/'TEST_PREPARATION.json',prep)
    commit(rt.RUN/'TEST_INPUT_INTEGRITY.json',verify_test_binding(prep,binding))
    selected=set(plan['selected_condition_ids'])
    selected.update(c['condition_id'] for c in val_costs if c['family']=='lossless')
    selected.update(r['anchor_id'] for r in plan['comparisons'] if r.get('anchor_id'))
    test_specs=[s for s in specs if s['condition_id'] in selected]
    stage('selected_TEST_encoding',conditions=len(test_specs))
    test_costs=costs(prep['datasets'],test_specs,'test',workers,binding)
    plan,test_costs,extra=_calibrate(prep,copy.deepcopy(plan),test_costs,specs,workers,binding)
    # Encode and score calibration points on actual VAL as well. These scores do not change frozen R/A or TEST-byte decisions.
    if extra:
        extra_val=costs(prep['datasets'],extra,'val',workers,binding)
        extra_val_evals=score(extra_val,'val',binding)
        rt.write(rt.RESULTS/'CALIBRATION_VAL_COSTS.json',extra_val)
        rt.write(rt.RESULTS/'CALIBRATION_VAL_EVALUATIONS.json',extra_val_evals)
    else:
        extra_val=[]
        extra_val_evals={}
    commit(rt.RUN/'SELECTION_PLAN.json',plan)
    commit(rt.RESULTS/'TEST_COSTS.json',test_costs)
    gate=dict(freeze_token=binding,selection_frozen=True,selection_plan_sha256=rt.sha(rt.RUN/'SELECTION_PLAN.json'),
        selected_condition_ids=sorted({c['condition_id'] for c in test_costs}),test_task_scores_used_for_selection=False)
    commit(rt.RUN/'TEST_SCORING_GATE.json',gate)
    verify_test_binding(prep,binding)
    stage('heldout_TEST_scoring',conditions=len(test_costs))
    test_evals=score(test_costs,'test',binding,gate)
    raw=raw_score(prep['datasets'],'test',binding,gate)
    preprocessing+=dc.evaluate_preprocessing(rt.DATA,'test',scoring_gate=rt.RUN/'TEST_SCORING_GATE.json')
    rt.write(rt.RESULTS/'PREPROCESSING_COMPARISONS.json',preprocessing)
    rt.write(rt.RESULTS/'TEST_EVALUATIONS.json',test_evals)
    rt.write(rt.RESULTS/'RAW_TEST_EVALUATIONS.json',raw)
    checks=integrity(prep,test_costs,test_evals,raw,selected)
    verify_test_binding(prep,binding)
    rt.write(rt.RUN/'INTEGRITY_CLOSEOUT.json',checks)
    if not checks['passed']: raise RuntimeError('Integrity closeout failed')
    stage('report')
    report_path=rt.ROOT/'docs/vldb/ERA_JOINT_SEARCH_RESULTS_20261117_ZH.md'
    result=analysis.report(plan,test_costs,test_evals,prep['datasets'],rt.RESULTS/'tables',report_path,
        raw_evaluations=raw,val_costs=list({c['condition_id']:c for c in val_costs+extra_val}.values()),
        val_evaluations={**val_evals,**extra_val_evals},preprocessing_rows=preprocessing,
        provenance=dict(protocol_sha256=binding,selection_plan_sha256=gate['selection_plan_sha256'],
            test_scoring_gate_sha256=rt.sha(rt.RUN/'TEST_SCORING_GATE.json'),
            development_limitations=[
                'MIT-BIH VAL类别N/S/V/F为114/1/13/0；S仅1、F缺席，不能据此作稳定稀有类别结论；患者拆分与均匀抽样未根据质量改变。',
                'BIDMC TRAIN/VAL在历史实验中已使用；CapnoBase仅作外部TEST，胸阻抗到CO2及人群变化属于域迁移。',
                'WeakShape/WeakPeriod为预先构造的结构机制，IID为均值分类的结构阴性对照；不能将机制结果推广为任意任务收益。'],
            val_costs=str(rt.RESULTS/'VAL_COSTS.json'),val_evaluations=str(rt.RESULTS/'VAL_EVALUATIONS.json'),
            actual_test_conditions=len(test_costs),formal_VAL_conditions=len(specs)))
    rt.write(rt.RUN/'ANALYSIS_CLOSEOUT.json',result)
    if not result.get('passed',False): raise RuntimeError('Analysis closeout failed')
    protocol.verify()
    files=[report_path]+[f for f in (rt.RESULTS/'tables').rglob('*') if f.is_file()]
    rt.write(rt.RUN/'DELIVERABLE_MANIFEST.json',dict(files={str(f):rt.sha(f) for f in files},protocol_sha256=binding))
    rt.write(rt.RUN/'COMPLETE.json',dict(complete=True,protocol_sha256=binding,
        integrity_sha256=rt.sha(rt.RUN/'INTEGRITY_CLOSEOUT.json'),analysis_sha256=rt.sha(rt.RUN/'ANALYSIS_CLOSEOUT.json'),
        report_path=str(report_path),report_sha256=rt.sha(report_path),
        deliverable_manifest_sha256=rt.sha(rt.RUN/'DELIVERABLE_MANIFEST.json'),
        completed_utc=rt.now(),user_delivery_complete=False))
    stage('complete')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=['prepare','pilot','run'],default='run')
    parser.add_argument('--workers',type=int,choices=range(1,5),default=4)
    args=parser.parse_args()
    rt.setup()
    for folder in (rt.RUN,rt.RESULTS,rt.WORK,rt.DATA): folder.mkdir(parents=True,exist_ok=True)
    rt.space_check()
    with (rt.RUN/'RUN.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        driver=dict(pid=os.getpid(),parent_pid=os.getppid(),active=True,phase=args.phase,workers=args.workers,
            started_utc=rt.now(),external=str(rt.EXTERNAL))
        rt.write(rt.RUN/'DRIVER.json',driver)
        try:
            if args.phase=='prepare':
                from . import data_consumers as dc
                stage('prepare_TRAIN_VAL')
                dc.prepare(rt.DATA,include_test=False)
                stage('prepared_TRAIN_VAL')
            elif args.phase=='pilot': pilot(args.workers)
            else: run(args.workers)
        except BaseException:
            failure=dict(phase=args.phase,traceback=traceback.format_exc(),utc=rt.now(),pid=os.getpid())
            rt.write(rt.RUN/'failures'/f'{time.time_ns()}.json',failure)
            rt.write(rt.RUN/'FAILED.json',failure)
            raise
        finally:
            driver.update(active=False,finished_utc=rt.now())
            rt.write(rt.RUN/'DRIVER.json',driver)


if __name__=='__main__': main()
