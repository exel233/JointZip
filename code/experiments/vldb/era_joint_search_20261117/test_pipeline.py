"""Synthetic orchestration regressions; never call a codec or read scientific data."""
from __future__ import annotations

import copy
from contextlib import ExitStack, contextmanager
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import analysis, compression as cp, pipeline, protocol, runtime as rt


def fake_cost(s, byte_count, valid=True, split='TEST'):
    return dict(s, split=split, full_bytes=int(byte_count), raw_bytes=4096,
                n_windows=16, numerical_valid=bool(valid), CR=4096/byte_count)


def fake_evaluation(cid, utility=.75, split='VAL'):
    return dict(dataset='Fixture', split=split, metrics=[dict(
        condition_id=cid, consumer='accuracy', metric='accuracy', primary=True,
        unit_ids=['u0','u1','u2'], utility=[utility]*3, higher_is_better=True,
        noninferiority_margin=.01)])


class PipelineTests(unittest.TestCase):
    def setUp(self):
        parent=rt.EXTERNAL/'work'/'review_tests'
        parent.mkdir(parents=True,exist_ok=True)
        self.temporary=tempfile.TemporaryDirectory(prefix='orchestration_',dir=parent)
        self.root=Path(self.temporary.name)
        self.run_patch=patch.object(rt,'RUN',self.root/'run')
        self.run_patch.start()
        self.anchor=cp.spec('Fixture','sz3',16,'E',.25)
        self.selected=cp.spec('Fixture','sz3',16,'ERA',1.,.99,.02)

    def tearDown(self):
        self.run_patch.stop()
        self.temporary.cleanup()

    def plan(self):
        return {'comparisons':[dict(anchor_id=self.anchor['condition_id'],
            selected_id=self.selected['condition_id'],goal='budget',consumer=c,
            primary=True,anchor_family='E',pool='joint')
            for c in ('first','second')]}

    @staticmethod
    def encode_fixture(metadata,specs,split,workers,binding,*args,**kwargs):
        if split!='test':
            raise AssertionError('Calibration fixture must only encode byte-only TEST')
        return [fake_cost(s,round(800.-400.*math.log2(s['epsilon']))) for s in specs]

    def calibrate(self,plan,rows,specs):
        with patch.object(pipeline,'costs',side_effect=self.encode_fixture) as costs, \
             patch.object(pipeline,'score',side_effect=AssertionError('TEST score accessed')), \
             patch.object(pipeline,'raw_score',side_effect=AssertionError('Raw TEST score accessed')), \
             patch.object(pipeline,'stage'):
            result=pipeline._calibrate({'datasets':{}},copy.deepcopy(plan),copy.deepcopy(rows),
                                      copy.deepcopy(specs),4,'synthetic-review-binding')
            return result,costs.call_count

    def test_explicit_grid_and_equal_candidate_pools(self):
        specs=protocol.roster({'Fixture':{'L_values':[16]}})
        self.assertEqual(len(specs),578)
        self.assertEqual(len({s['condition_id'] for s in specs}),578)
        rows=[fake_cost(s,1000,split='VAL') for s in specs if s['backend']=='sz3']
        self.assertEqual(len(analysis._pool(rows,'joint')),145)
        self.assertEqual(len(analysis._pool(rows,'E')),145)
        self.assertFalse(any(s['origin']=='dense_E_control' for s in analysis._pool(rows,'joint')))
        self.assertEqual(len(protocol.dense_e_grid()),144)
        self.assertTrue(set(protocol.E_GRID).issubset(protocol.dense_e_grid()))

    def test_invalid_native_and_missing_anchor_remain_explicit(self):
        native=cp.spec('Fixture','sz3',16,'native_E',.25)
        rows=[fake_cost(self.anchor,1000,split='VAL'),fake_cost(native,900,False,'VAL')]
        evaluations={r['condition_id']:fake_evaluation(r['condition_id']) for r in rows}
        plan=analysis.make_plan(rows,evaluations,{'Fixture':{'noninferiority_margins':{'accuracy':.01}}},
                                anchors=[.25,1.],pools=['E','native_E','joint'])
        invalid=[r for r in plan['comparisons'] if r['anchor_family']=='native_E' and r['anchor_epsilon']==.25]
        missing=[r for r in plan['comparisons'] if r['anchor_epsilon']==1.]
        self.assertTrue(invalid and all(r['status']=='native_anchor_invalid' for r in invalid))
        self.assertTrue(missing and all(r['status']=='missing_anchor' for r in missing))
        self.assertIn(native['condition_id'],plan['selected_condition_ids'])
        self.assertNotIn(native['condition_id'],[r.get('selected_id') for r in plan['comparisons']])

    def test_calibration_deduplicates_shared_requests_and_replays_checkpoints(self):
        rows=[fake_cost(self.anchor,1000),fake_cost(self.selected,800)]
        # This lower endpoint already belongs to the original VAL grid but has
        # not yet been TEST-encoded. It must appear exactly once in TEST.
        lower=cp.spec('Fixture','sz3',16,'ERA',.5,.99,.02)
        specs=[self.anchor,self.selected,lower]
        first,ncalls=self.calibrate(self.plan(),rows,specs)
        second,ncalls_again=self.calibrate(self.plan(),rows,specs)
        self.assertEqual(first,second)
        self.assertEqual(ncalls,ncalls_again)
        plan,observed,extra=first
        self.assertEqual(len(observed),len({r['condition_id'] for r in observed}))
        self.assertEqual(len(extra),3)
        self.assertEqual(sum(r['condition_id']==lower['condition_id'] for r in observed),1)
        self.assertEqual(plan['comparisons'][0]['calibrated_condition_id'],plan['comparisons'][1]['calibrated_condition_id'])
        self.assertTrue(all(r['rho']==.99 and r['tau']==.02 for r in extra))
        self.assertTrue(all(.5<=r['epsilon']<=2. for r in extra))
        self.assertLessEqual(plan['comparisons'][0]['calibration']['relative_bytes_gap'],.01)

    def test_existing_endpoint_observations_still_allow_midpoint_refinement(self):
        lower=cp.spec('Fixture','sz3',16,'ERA',.5,.99,.02)
        upper=cp.spec('Fixture','sz3',16,'ERA',2.,.99,.02)
        rows=[fake_cost(self.anchor,1000),fake_cost(self.selected,800),
              fake_cost(lower,1200),fake_cost(upper,400)]
        (plan,observed,extra),_=self.calibrate(self.plan(),rows,[self.anchor,self.selected,lower,upper])
        self.assertTrue(extra,'Known endpoints must not terminate before using their available bracket')
        self.assertLessEqual(plan['comparisons'][0]['calibration']['relative_bytes_gap'],.01)

    def test_missing_anchor_does_not_create_calibration_requests(self):
        plan={'comparisons':[dict(anchor_id=None,selected_id=None,goal='budget')]}
        (result,rows,extra),calls=self.calibrate(plan,[],[])
        self.assertEqual(calls,0)
        self.assertEqual(extra,[])
        self.assertEqual(result,plan)

    def test_committed_decision_rejects_mutation(self):
        path=self.root/'decision.json'
        pipeline.commit(path,{'fixed':[1,2]})
        pipeline.commit(path,{'fixed':[1,2]})
        with self.assertRaises(RuntimeError):
            pipeline.commit(path,{'fixed':[1,3]})

    @contextmanager
    def frozen_fixture(self):
        original_sha=rt.sha
        data=self.root/'data'
        data.mkdir()
        (data/'TRAIN_fixture.bin').write_bytes(b'fixed-train-input')
        document=self.root/protocol.DOCUMENT
        document.parent.mkdir(parents=True)
        document.write_text('synthetic protocol fixture',encoding='utf-8')
        pilot={'passed':True,'scope':'synthetic test'}
        rt.write(rt.RUN/'PILOT_COMPLETE.json',pilot)
        rt.write(rt.RUN/'PRELAUNCH_REVIEW.json',{'passed':True})
        def fixture_sha(path):
            return 'synthetic-design-sha' if Path(path).name=='DATA_DESIGN_ZH.md' else original_sha(path)
        with ExitStack() as stack:
            for target,name,value in [(rt,'ROOT',self.root),(rt,'DATA',data)]:
                stack.enter_context(patch.object(target,name,value))
            stack.enter_context(patch.object(rt,'sha',side_effect=fixture_sha))
            stack.enter_context(patch.object(rt,'producer_files',return_value={}))
            stack.enter_context(patch.object(rt,'environment',return_value={}))
            stack.enter_context(patch.object(protocol,'policy',return_value={}))
            stack.enter_context(patch.object(protocol,'roster',return_value=[]))
            yield pilot,data

    def test_protocol_binds_successful_review_pilot_and_train_bytes(self):
        with self.frozen_fixture() as (pilot,data):
            preparation={'datasets':{},'consumer_source_sha256':rt.sha(Path(__file__).parent/'data_consumers.py')}
            protocol.freeze(preparation,pilot)
            protocol.verify()
            rt.write(rt.RUN/'PRELAUNCH_REVIEW.json',{'passed':False})
            with self.assertRaises(RuntimeError): protocol.verify()
            rt.write(rt.RUN/'PRELAUNCH_REVIEW.json',{'passed':True})
            protocol.verify()
            rt.write(rt.RUN/'PILOT_COMPLETE.json',dict(pilot,changed=True))
            with self.assertRaises(RuntimeError): protocol.verify()
            rt.write(rt.RUN/'PILOT_COMPLETE.json',pilot)
            protocol.verify()
            (data/'TRAIN_fixture.bin').write_bytes(b'changed-train-input')
            with self.assertRaises(RuntimeError): protocol.verify()

    def test_protocol_rejects_uncommitted_pilot_argument(self):
        with self.frozen_fixture() as (pilot,data):
            with self.assertRaises(RuntimeError):
                preparation={'datasets':{},'consumer_source_sha256':rt.sha(Path(__file__).parent/'data_consumers.py')}
                protocol.freeze(preparation,dict(pilot,uncommitted=True))

    def test_protocol_rejects_stale_development_source_identity(self):
        with self.frozen_fixture() as (pilot,data):
            with self.assertRaises(RuntimeError):
                protocol.freeze({'datasets':{},'consumer_source_sha256':'0'*64},pilot)

    def test_test_selection_policy_is_frozen_while_test_arrays_are_excluded(self):
        data=self.root/'artifact_fixture'
        (data/'preparation').mkdir(parents=True)
        (data/'prepared').mkdir()
        policy_path=data/'preparation'/'CAPNOBASE_EXTERNAL_TEST_POLICY.json'
        policy_path.write_text('{"fixed_records":[1,2]}',encoding='utf-8')
        (data/'prepared'/'Fixture_test_values.npy').write_bytes(b'not-scientific-test-array')
        (data/'prepared'/'Fixture_train_values.npy').write_bytes(b'not-scientific-train-array')
        bound=protocol._artifacts(data)
        self.assertIn('preparation/CAPNOBASE_EXTERNAL_TEST_POLICY.json',bound)
        self.assertIn('prepared/Fixture_train_values.npy',bound)
        self.assertNotIn('prepared/Fixture_test_values.npy',bound)

    def test_score_and_raw_score_use_verifiable_test_gate_file(self):
        rt.setup()
        import numpy as np
        from . import data_consumers as dc
        data=self.root/'gate_data'
        data.mkdir()
        token='0'*64
        rt.write(data/'TEST_BINDING.json',{'freeze_token':token})
        rt.write(rt.RUN/'SELECTION_PLAN.json',{'fixed':True})
        gate={'freeze_token':token,'selection_frozen':True,
              'selection_plan_sha256':rt.sha(rt.RUN/'SELECTION_PLAN.json')}
        rt.write(rt.RUN/'TEST_SCORING_GATE.json',gate)
        values=data/'test_fixture.npy'
        np.save(values,np.zeros((3,8),dtype=np.float32),allow_pickle=False)
        cost=dict(condition_id='fixture',dataset='Fixture',
                  reconstruction_path=str(values),reconstruction_sha256=rt.sha(values))
        def checked_evaluate(data_root,dataset,split,reconstruction,**kwargs):
            self.assertEqual(split,'test')
            self.assertTrue(kwargs['allow_test'])
            checked=dc._gate(data_root,kwargs['scoring_gate'])
            self.assertEqual(checked,gate)
            return fake_evaluation('fixture',split='TEST')
        with patch.object(rt,'DATA',data),patch.object(dc,'evaluate',side_effect=checked_evaluate) as consumer:
            pipeline.score([cost],'test',token,gate,out_root=self.root/'results')
            pipeline.score([cost],'test',token,gate,out_root=self.root/'results')
            self.assertEqual(consumer.call_count,1,'Checkpoint resume must reuse a bound saved consumer')
            metadata={'Fixture':{'splits':{'test':{'values_path':str(values)}}}}
            pipeline.raw_score(metadata,'test',token,gate,out_root=self.root/'results')
            self.assertEqual(consumer.call_count,2)
            rt.write(data/'TEST_BINDING.json',{'freeze_token':token,'changed':True})
            with self.assertRaises(RuntimeError):
                pipeline.score([cost],'test',token,gate,out_root=self.root/'results')
            self.assertEqual(consumer.call_count,2,'Changed input binding must fail before using or recomputing scores')
            rt.write(data/'TEST_BINDING.json',{'freeze_token':token})
        rt.write(rt.RUN/'SELECTION_PLAN.json',{'changed':True})
        with self.assertRaises(RuntimeError):
            dc._gate(data,rt.RUN/'TEST_SCORING_GATE.json')

    def test_test_binding_rejects_modified_labels_values_and_original_sources(self):
        data=self.root/'heldout_fixture'
        data.mkdir()
        token='1'*64
        rt.write(data/'PREPARATION.json',{'synthetic_fixture':True})
        paths={name:data/name for name in ('labels.bin','values.bin','original.bin','annotation_source.bin')}
        for path in paths.values(): path.write_bytes(b'fixed000')
        def artifact(path):
            return {'path':path.name,'bytes':path.stat().st_size,'sha256':rt.sha(path)}
        entry={'artifacts':[artifact(paths['labels.bin']),artifact(paths['values.bin'])],
               'sources':[artifact(paths['original.bin'])],
               'annotation_format_audits':[{'source':artifact(paths['annotation_source.bin'])}]}
        saved={'freeze_token':token,'preparation_sha256':rt.sha(data/'PREPARATION.json'),
               'datasets':{'Fixture':entry}}
        rt.write(data/'TEST_BINDING.json',saved)
        preparation={'test_binding':artifact(data/'TEST_BINDING.json'),
                     'datasets':{'Fixture':{'splits':{'test':entry}}}}
        with patch.object(rt,'DATA',data):
            checked=pipeline.verify_test_binding(preparation,token)
            self.assertTrue(checked['passed'])
            self.assertEqual(len(checked['artifacts']),4)
            for name,path in paths.items():
                with self.subTest(artifact=name):
                    path.write_bytes(b'other111')  # Same length; hash must detect it.
                    with self.assertRaises(RuntimeError):
                        pipeline.verify_test_binding(preparation,token)
                    path.write_bytes(b'fixed000')
                    pipeline.verify_test_binding(preparation,token)
            with self.assertRaises(RuntimeError):
                pipeline.verify_test_binding(preparation,'2'*64)
            rt.write(data/'TEST_BINDING.json',dict(saved,unexpected=True))
            with self.assertRaises(RuntimeError):
                pipeline.verify_test_binding(preparation,token)


if __name__=='__main__':
    unittest.main(verbosity=2)
