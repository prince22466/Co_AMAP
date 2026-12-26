"""Small deterministic tests; no building simulator, training or labels."""
import json
import os
import numpy as np
from pathlib import Path
import unittest
import sys
import types

ROOT=Path(os.environ.get('V75_V74_NOTEBOOK', Path(__file__).resolve().parents[2] / 'submissions' / 'submission-nb - Version 74.ipynb'))

def load():
    nb=json.loads(ROOT.read_bytes())
    # The code cell only defines functions/classes, final relay is separate.
    # No externally visible communication, no simulator launch.
    mod=types.ModuleType('v75_scaling_test')
    sys.modules[mod.__name__]=mod
    stub=types.ModuleType('kaggle_evaluation')
    stub.smart_buildings_inference_server=types.SimpleNamespace(Policy=object)
    sys.modules['kaggle_evaluation']=stub
    code=next(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code' and 'class V72TrajectoryBackend' in ''.join(c['source']))
    exec(compile(code,'<V74 exact>', 'exec'),mod.__dict__)
    exec(compile(Path(__file__).with_name('scaling.py').read_text(),'<V75 scaling>','exec'),mod.__dict__)
    return mod

M=load()
ART=M.V72_ARTIFACT['base_filter']

def fixture(R,N,slot):
    X=np.ones((R,len(M.ROOM_FEATURES)),np.float32)
    G=np.ones(len(M.GLOBAL_FEATURES),np.float32)
    G[0]=N; G[4]=slot/12.; G[5]=0; G[9]=R
    X[:,M.ROOM_FEATURES.index('innovation_kW')]=np.linspace(-.2,.3,R)
    X[:,M.ROOM_FEATURES.index('innovation_centered_kW')]=np.linspace(-.1,.2,R)
    X[:,M.ROOM_FEATURES.index('area_cells')]=np.linspace(10,30,R)
    return X,G

class ScalingTests(unittest.TestCase):
    def test_roomwise_transition_dense_parity(self):
        for R,N0,N1 in [(1,0,20),(4,1,0),(4,6,12),(8,15,11),(12,32,28)]:
            p=M.initial_dist(R,N0)
            feature=M.FilterFeatures();X,G=fixture(R,N0,30)
            e,s,c,_,_=feature.step(X,G,raw_schedule=(True,True))
            like=M.observation_likelihood(ART['event_model'],e,s,N0,N1,float(ART['likelihood_strength']))
            for l in (None,like):
                a,ok=M.transition_joint(p,N0,N1,c,ART['transition_model'],l)
                b,okay=M.v75_stream_transition(p,N0,N1,c,ART['transition_model'],l)
                self.assertEqual(ok,okay)
                np.testing.assert_allclose(a,b,rtol=1.e-10,atol=1.e-12)
                np.testing.assert_allclose(a.sum(1),1.,atol=1.e-9)
                self.assertAlmostEqual(float((b@np.arange(N1+1)).sum()),N1,places=7)
            a=M.future_summary(b,c,ART['future_model']);q=M.v75_stream_future(b,c,ART['future_model'])
            for x,y in zip(a,q):np.testing.assert_allclose(x,y,rtol=1.e-10,atol=1.e-12)

    def test_dense_policy_enable_disable_exact(self):
        dense=M.V72TrajectoryBackend(M.V72_ARTIFACT)
        scaled=M.V75ScalingBackend(M.V72_ARTIFACT)
        M.V75_STREAM_ENABLED=True
        for slot,N in enumerate([0,5,4,0,6,6,2]):
            X,G=fixture(4,N,slot)
            a=dense.step(X,G,raw_schedule=(True,True));b=scaled.step(X,G,raw_schedule=(True,True))
            self.assertEqual(a.keys(),b.keys())
            for key in ('supported','threshold','opening_deployment_enabled'):self.assertEqual(a[key],b[key])
            for key in ('room_supported','admit_vacant','expected_count_now','admission_score','vacancy_now','vacancy_action'):np.testing.assert_array_equal(a[key],b[key])
        # Disable the new gate on an oversized frame; original dense path
        # can make its original cold-start prediction. Use mock parent method
        # to check call identity without allocating a dense resource fixture.
        from unittest.mock import patch
        M.V75_STREAM_ENABLED=False
        X,G=fixture(16,101,12)
        with patch.object(M.V72TrajectoryBackend,'step',return_value={'baseline':True}) as fn:
            self.assertEqual(scaled.step(X,G,raw_schedule=(True,True)),{'baseline':True})
            fn.assert_called_once()
        M.V75_STREAM_ENABLED=True

    def test_scaled_resource_guard_diagnostic_only(self):
        M.V75_STREAM_DIAGNOSTIC_ENABLED=True
        self.addCleanup(setattr,M,'V75_STREAM_DIAGNOSTIC_ENABLED',False)
        m=M.V75ScalingBackend(M.V72_ARTIFACT)
        R,N=16,101
        steady=types.SimpleNamespace(prev_total=N,older_total=N)
        ready,d=M.resource_envelope(steady,R,N)
        self.assertFalse(ready)
        ready,d=M.v75_stream_envelope(steady,R,N)
        self.assertTrue(ready)
        self.assertLessEqual(d['estimated_peak_working_bytes'],M.FINAL_RESOURCE_LIMITS['estimated_peak_working_bytes'])
        self.assertLessEqual(d['estimated_signed_conditioning_work'],M.FINAL_RESOURCE_LIMITS['estimated_signed_conditioning_work'])
        X,G=fixture(R,N,0)
        out=m.step(X,G,raw_schedule=(True,True))
        self.assertFalse(out['supported']);self.assertFalse(out['room_supported'].any());self.assertFalse(out['admit_vacant'].any())
        self.assertFalse(out['count_prediction']['supported'])
        diag=out['v75_scaled_prediction']
        self.assertTrue(diag['supported']);self.assertFalse(diag['admission_authorized'])
        self.assertAlmostEqual(float(diag['expected_count_now'].sum()),N,places=7)
        # Second consecutive frame verifies actual causal transition, not just
        # initial uniform allocation. No controller permission can leak.
        X,G=fixture(R,N,1)
        out=m.step(X,G,raw_schedule=(True,True));self.assertFalse(out['supported'])
        diag=out['v75_scaled_prediction'];self.assertTrue(diag['supported'])
        self.assertAlmostEqual(float(diag['expected_count_now'].sum()),N,places=7)
        # Third frame uses actual lag revision and observation likelihood,
        # still diagnostic only. Duplicate and changed public mapping reset
        # lag state before the next prediction.
        X,G=fixture(R,N,2)
        out=m.step(X,G,raw_schedule=(True,True));self.assertFalse(out['supported'])
        self.assertTrue(out['v75_scaled_prediction']['supported'])
        self.assertIsNotNone(m._scaled.older_total)
        out=m.step(X,G,raw_schedule=(True,True))
        self.assertTrue(out['v75_scaled_prediction']['supported'])
        self.assertIsNone(m._scaled.older_total)
        # Very large workload still abstains; no dense or scaled allocation.
        X,G=fixture(16,1000,3);out=m.step(X,G,raw_schedule=(True,True))
        self.assertFalse(out['v75_scaled_prediction']['supported']);self.assertFalse(out['admit_vacant'].any())
        # Returning to small aggregate cold-starts old observer.
        X,G=fixture(R,3,4);out=m.step(X,G,raw_schedule=(True,True))
        self.assertTrue(out['supported']);self.assertNotIn('v75_scaled_prediction',out)

    def test_default_native_fallback_and_malformed_input(self):
        M.V75_STREAM_ENABLED=True
        M.V75_STREAM_DIAGNOSTIC_ENABLED=False
        m=M.V75ScalingBackend(M.V72_ARTIFACT)
        dense=M.V72TrajectoryBackend(M.V72_ARTIFACT)
        X,G=fixture(16,101,0)
        from unittest.mock import patch
        with patch.object(M.V75ScaledDiagnostic,'step_prepared',side_effect=AssertionError('diagnostic should not run by default')):
            p=m.step(X,G,raw_schedule=(True,True))
        self.assertEqual(p['resource_diagnostic']['reason'],'numerical_resource_envelope')
        self.assertFalse(p['supported']);self.assertFalse(p['room_supported'].any())
        self.assertEqual(p['v75_scaled_prediction']['reason'],'scaled_diagnostic_disabled')
        for slot,N in enumerate([0,-1,.4,np.nan,np.inf,2],1):
            X,G=fixture(16,N,slot)
            a=dense.step(X,G,raw_schedule=(True,True));b=m.step(X,G,raw_schedule=(True,True))
            self.assertEqual(a.keys(),b.keys())
            self.assertEqual(a['supported'],b['supported'])
            np.testing.assert_array_equal(a['admit_vacant'],b['admit_vacant'])
            np.testing.assert_array_equal(a['expected_count_now'],b['expected_count_now'])
        # Invalid shapes preserve the predecessor exception contract rather
        # than starting an alternative predictor.
        X,G=fixture(4,101,7)
        for x,g in ((X[:,:1],G),(X,G[:1])):
            for instance in (M.V72TrajectoryBackend(M.V72_ARTIFACT),M.V75ScalingBackend(M.V72_ARTIFACT)):
                with self.assertRaises((IndexError,ValueError,TypeError)):
                    instance.step(x,g,raw_schedule=(True,True))

if __name__=='__main__':unittest.main(verbosity=2)
