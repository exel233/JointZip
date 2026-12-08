"""Prospective, bounded joint hyperparameter search; historical runs are read-only."""
from __future__ import annotations
import math
from pathlib import Path
from . import runtime as rt
from . import compression as cp

ANCHORS = [1., .25, .0625]
E_GRID = [2.**j for j in (-12,-10,-8,-6,-4,-2,0,1,2)]
R_GRID = [-1., .9, .99, .999]
A_GRID = [-1., .1, .02, .002]
DOCUMENT = 'docs/vldb/ERA_JOINT_SEARCH_PROTOCOL_20261117_ZH.md'


def dense_e_grid():
    """144 deterministic log-space points including all nine coarse points."""
    out = set(E_GRID)
    i = 1
    while len(out) < len(E_GRID)*len(R_GRID)*len(A_GRID):
        j, v, scale = i, 0., .5
        while j:
            v += (j % 2)*scale
            j //= 2
            scale /= 2
        out.add(2.**(-12.+14.*v))
        i += 1
    return sorted(out)


def family(rho, tau):
    return 'ERA' if rho >= 0 and tau >= 0 else ('ER' if rho >= 0 else ('EA' if tau >= 0 else 'E'))


def roster(metadata):
    specs = []
    for d, m in metadata.items():
        for b in cp.BACKENDS:
            for L in m['L_values']:
                for e in E_GRID:
                    for r in R_GRID:
                        for a in A_GRID:
                            specs.append(cp.spec(d,b,L,family(r,a),e,r,a,origin='joint_grid'))
                    specs.append(cp.spec(d,b,L,'native_E',e,origin='native_grid'))
                for e in dense_e_grid():
                    if e not in E_GRID:
                        specs.append(cp.spec(d,b,L,'E',e,origin='dense_E_control'))
                specs.append(cp.spec(d,b,L,'lossless',0.,origin='lossless'))
    assert len({s['condition_id'] for s in specs}) == len(specs)
    return specs


def pilot_roster(metadata):
    specs = []
    for d,m in metadata.items():
        for b in cp.BACKENDS:
            for L in m['L_values']:
                for e in [2.,1.,.5,.25,.0625]:
                    for r in [-1.,.99]:
                        for a in [-1.,.02]:
                            specs.append(cp.spec(d,b,L,family(r,a),e,r,a,origin='pilot'))
                for e in [1.,.25]:
                    specs.append(cp.spec(d,b,L,'ERA',e,.999,.002,origin='pilot'))
                    specs.append(cp.spec(d,b,L,'ER',e,.9,-1.,origin='pilot'))
                for e in ANCHORS:
                    specs.append(cp.spec(d,b,L,'native_E',e,origin='pilot'))
                specs.append(cp.spec(d,b,L,'lossless',0.,origin='pilot'))
    return specs


def policy():
    from . import analysis
    return dict(schema='jointzip.era-joint-search.20261117.v1', anchors=ANCHORS,
        E_grid=E_GRID,R_grid=R_GRID,A_grid=A_GRID,dense_E_grid=dense_e_grid(),
        joint_candidates_per_panel=144,dense_E_candidates_per_panel=144,
        native_candidates_per_panel=9,lossless_per_panel=1,
        workers=4,threads_per_worker=1,seed=20261117,
        purpose='Task-aware outer hyperparameter configuration; unchanged codec and inner search. Not evidence of task-agnostic selection.',
        pilot='TRAIN/VAL only, all fixed datasets retained irrespective of outcome; pilot quality never changes formal grid or hypotheses.',
        validation='VAL-only score and hyperparameter selection; TEST scored only after fixed selection and any byte-only calibration.',
        test_access='New MITBIH heldout patients and new synthetic seeds; CapnoBase external evaluation only, BIDMC TRAIN/VAL development reused and explicitly disclosed.',
        same_budget='VAL <= anchor full bytes. Freeze selected rho/tau. Optional TEST byte-only calibration of epsilon within a factor two, never using TEST task scores.',
        calibration=dict(max_rounds=5,max_extra_per_panel=40,epsilon_min=2.**-12,epsilon_max=4.,
            eligible='Primary consumer, framework E anchors, pools joint and dense E only; at most six requests/panel and six extra probes/request, <=36 points within the40-point cap',
            initial_probe='epsilon/2 and epsilon*2 clipped to global domain; joint and denseE treated identically',
            subsequent='geometric midpoint of narrowest measured epsilon interval whose full bytes bracket anchor budget',
            decision='closest valid measured complete-file bytes; no interpolation or padding; record unmatched if pair gap >1%',
            quality_comparisons='No calibration, preserve VAL selected configuration exactly'),
        quality='Select minimal bytes with VAL mean utility >= anchor mean minus predeclared task margin. TEST paired noninferiority required.',
        statistics=dict(bootstrap=5000,seed=20261117,alpha=.05,
            units='patients for physiological records; independent records for synthetic',
            primary='joint versus denseE within the same predeclared framework-E anchor, one primary consumer per dataset/backend/anchor',
            multiplicity='Holm separately for primary budget improvement and quality noninferiority; quality uses max p of joint-v-denseE, joint-v-anchor and denseE-v-anchor NI intersection; all other contrasts explicitly secondary',
            same_CR='Exact requires equal complete bytes; approximate pairwise gap <=1%; others budget comparisons'),
        accounting='Actual independently decoded complete JZF1 bytes including normalization and record map; input float32 bytes only. Fixed task dictionaries and queries disclosed separately.',
        storage=dict(C_min_GiB=8,D_min_GiB=2,external=str(rt.EXTERNAL),scratch='/dev/shm/jointzip_era_joint_20261117'),
        no_historical_mutation=True,no_paper_edits=True,no_memory_edits=True,
        no_speed_claim=True,no_universal_optimality=True,analysis_policy=analysis.policy())


def _artifacts(root, exclude_test=True):
    paths = []
    for p in Path(root).rglob('*'):
        if not p.is_file() or p.suffix in ('.tmp','.partial'):
            continue
        rel=p.relative_to(root)
        # Prospective TEST policies ARE scientific inputs. Exclude only actual
        # materialized TEST arrays/receipts, never a policy merely named TEST.
        if exclude_test and (p.name=='TEST_BINDING.json' or
                (rel.parts[0]=='prepared' and '_test_' in p.name.lower())):
            continue
        paths.append(p)
    return {str(p.relative_to(root)).replace('\\','/'):rt.sha(p) for p in sorted(paths)}


def freeze(preparation, pilot_receipt):
    path = rt.RUN/'PROTOCOL.json'
    if path.exists():
        return verify()
    if not pilot_receipt.get('passed'):
        raise RuntimeError('Pilot has not passed implementation checks')
    if pilot_receipt!=rt.read(rt.RUN/'PILOT_COMPLETE.json'):
        raise RuntimeError('Pilot receipt argument differs from committed pilot')
    from . import data_consumers as dc
    if preparation['consumer_source_sha256']!=rt.sha(dc.__file__):
        raise RuntimeError('Development preparation metadata source is not final')
    value = dict(policy=policy(),preparation=preparation,base_conditions=roster(preparation['datasets']),
        producer_sha256=rt.producer_files(),environment=rt.environment(),
        document_sha256=rt.sha(rt.ROOT/DOCUMENT),data_design_sha256=rt.sha(Path(__file__).parent/'DATA_DESIGN_ZH.md'),
        input_sha256=_artifacts(rt.DATA),pilot_sha256=rt.sha(rt.RUN/'PILOT_COMPLETE.json'),
        prelaunch_review_sha256=rt.sha(rt.RUN/'PRELAUNCH_REVIEW.json'),frozen_utc=rt.now())
    review=rt.read(rt.RUN/'PRELAUNCH_REVIEW.json')
    if not review.get('passed'):
        raise RuntimeError('Independent prelaunch review has not passed')
    rt.write(path,value)
    rt.write(rt.RUN/'PROTOCOL.sha256.json',dict(sha256=rt.sha(path),frozen_utc=value['frozen_utc']))
    return value


def verify():
    p=rt.read(rt.RUN/'PROTOCOL.json')
    if rt.sha(rt.RUN/'PROTOCOL.json')!=rt.read(rt.RUN/'PROTOCOL.sha256.json')['sha256']:
        raise RuntimeError('Protocol file changed')
    if p['policy']!=policy() or p['producer_sha256']!=rt.producer_files() or p['environment']!=rt.environment():
        raise RuntimeError('Frozen policy, producers or environment changed')
    if p['document_sha256']!=rt.sha(rt.ROOT/DOCUMENT):
        raise RuntimeError('Frozen protocol document changed')
    if p['data_design_sha256']!=rt.sha(Path(__file__).parent/'DATA_DESIGN_ZH.md'):
        raise RuntimeError('Frozen data design changed')
    for key,name in [('pilot_sha256','PILOT_COMPLETE.json'),('prelaunch_review_sha256','PRELAUNCH_REVIEW.json')]:
        if rt.sha(rt.RUN/name)!=p[key] or not rt.read(rt.RUN/name).get('passed'):
            raise RuntimeError('Frozen successful prelaunch evidence changed: '+name)
    for rel,h in p['input_sha256'].items():
        if rt.sha(rt.DATA/rel)!=h:
            raise RuntimeError('Frozen TRAIN/VAL input changed: '+rel)
    return p
