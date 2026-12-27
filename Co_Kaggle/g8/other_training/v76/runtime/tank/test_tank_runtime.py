"""Tiny transaction tests at the public gateway (no physics or training)."""
import copy
import os
import json
from pathlib import Path
import sys
import unittest
import tempfile
from unittest.mock import patch
import numpy as np

HERE = Path(__file__).resolve().parent
VROOT = HERE.parents[1]
TEMP = tempfile.TemporaryDirectory()
PARENT = Path(os.environ['V76_BASE_NOTEBOOK']).resolve()
DERIVED = Path(TEMP.name)/'tank-test-only.ipynb'
N = json.loads(PARENT.read_text())
from patch_tank import patch_source
N['cells'][1]['source']=patch_source(''.join(N['cells'][1]['source'])).splitlines(keepends=True)
DERIVED.write_text(json.dumps(N))
os.environ['V76_NOTEBOOK']=str(DERIVED)
sys.path[:0]=[str(VROOT),str(VROOT.parent/'v75')]
import test_snapshot as old
g=old.g

class TankRuntimeTests(unittest.TestCase):
    def test_constants_immutable_online_state_isolated(self):
        with patch.object(g,'metadata',side_effect=old.metadata),g.gateway(DERIVED,'immutable') as gw:
            _,_,a,b=old.seed(gw)
            t=a._v72_model.model
            q=copy.deepcopy(t)
            self.assertIsNot(t,q)
            self.assertIsNot(t.base,q.base)
            self.assertIsNot(t.rf,q.rf)
            self.assertIs(t.art,q.art)
            self.assertIs(t.base.art,q.base.art)
            self.assertIs(t.art['base_filter'],t.base.art)
            self.assertIsNot(t.art,gw[2].V72_ARTIFACT)
            with self.assertRaises(TypeError):q.art['base_filter']['format']='oops'
            with self.assertRaises(TypeError):q.art._data={}
            with self.assertRaises(TypeError):del q.art._data
            with self.assertRaises(TypeError):q.art['reliability_feature_names'][0]='oops'
            w=q.art['reliability_model']['coef']
            np.testing.assert_array_equal(w,gw[2].V72_ARTIFACT['reliability_model']['coef'])
            with self.assertRaises(ValueError):w.flat[0]=1.
            with self.assertRaises(ValueError):w.flags.writeable=True
            w.shape=(w.size,1)
            self.assertEqual(t.art['reliability_model']['coef'].shape,(1,w.size))
            # Ensure no mutable posterior or event histories were memo-shared.
            t.base.p_lag=np.array([[.25,.75]])
            t.base.features.ef.past.append((np.array([3.]),))
            q=copy.deepcopy(t)
            q.base.p_lag[0,0]=1.
            q.base.features.ef.past[-1][0][0]=42.
            self.assertEqual(t.base.p_lag[0,0],.25)
            self.assertEqual(t.base.features.ef.past[-1][0][0],3.)
    def test_ring_rollover_rejection_and_independent_snapshots(self):
        # Exercising the numerical filter directly, not a simulator execution.
        with g.gateway(PARENT,'oldring') as ao,g.gateway(DERIVED,'newring') as bo:
            oldmod,newmod=ao[2],bo[2]
            def init(mod):
                h=mod.V72TrajectoryHistory()
                dist=np.broadcast_to(np.array([[.25,.5,.25],[.25,.5,.25]],np.float32),(288,2,3)).copy()
                day=(dist,np.full(288,2,np.int32),np.ones(288,bool))
                for x in day:x.setflags(write=False)
                h._completed[0]=[day];h._start(2,3,0)
                return h
            a,b=init(oldmod),init(newmod)
            p=np.array([[.25,.5,.25],[.25,.5,.25]],np.float32)
            def advance(a,b,p,s):
                (x,u),(y,v)=a._future_and_advance(p,2,s),b._future_and_advance(p,2,s)
                self.assertEqual(u,v);np.testing.assert_array_equal(x,y)
                for k in ('_sum_all','_sum24','_sum72'):
                    np.testing.assert_array_equal(getattr(a,k),getattr(b,k))
                self.assertEqual(a.retained_bytes(),b.retained_bytes())
            for s in range(75):advance(a,b,p,s)
            for i in range(72):np.testing.assert_array_equal(a._ring[i],b._ring[i])
            aa,bb=copy.deepcopy(a),copy.deepcopy(b)
            self.assertIsNot(b._ring,bb._ring);self.assertIsNot(b._ring._rows,bb._ring._rows)
            self.assertTrue(all(x is y and isinstance(x,bytes) for x,y in zip(b._ring._rows,bb._ring._rows)))
            with self.assertRaises(ValueError):bb._ring[3].flags.writeable=True
            before=b._ring[3].copy()
            advance(aa,bb,np.array([[.5,0,.5],[1,0,0]],np.float32),75)
            np.testing.assert_array_equal(before,b._ring[3]);self.assertFalse(np.array_equal(before,bb._ring[3]))
            self.assertEqual(b._prefix_count,75);self.assertEqual(bb._prefix_count,76)
            m=newmod.V72TrajectoryFinalReliabilityInference(newmod.V72_ARTIFACT)
            m.trajectory_history=b
            with patch.object(type(b._ring),'__deepcopy__',side_effect=MemoryError):
                q=copy.deepcopy(m)
                self.assertIsNone(q.trajectory_history)
                self.assertIs(b,m.trajectory_history)
    def test_old_allocation_fault_and_rollback_cases(self):
        import io
        suite=unittest.defaultTestLoader.loadTestsFromTestCase(old.SnapshotTests)
        s=io.StringIO();r=unittest.TextTestRunner(stream=s,verbosity=2).run(suite)
        self.assertTrue(r.wasSuccessful(),s.getvalue())
        self.assertEqual(r.testsRun,6)
    def test_parent_healthy_and_forced_rollback_actions(self):
        def reject(s,b,obs,a,native):return native,None,None
        for fail in ('reject','accept','native'):
            with self.subTest(fail=fail),patch.object(g,'metadata',side_effect=old.metadata),g.gateway(PARENT,'parent') as a,g.gateway(DERIVED,'candidate') as b:
                from contextlib import ExitStack
                with ExitStack() as st:
                    if fail != 'native':
                        def accept(s,b,obs,a,native):return native,s.reference,False
                        for gw in (a,b):st.enter_context(patch.object(gw[2].V71TankSafety,'decide',reject if fail=='reject' else accept))
                    ea,aa,ta,_=old.inject(a,None);eb,bb,tb,_=old.inject(b,None)
                    self.assertFalse(ea or eb);g.parity(aa,bb);self.assertEqual(ta,tb)
                    if fail != 'native':self.assertEqual(len(tb),2 if fail=='reject' else 1)
                for k in range(102,110):
                    g.parity(g.call(a,g.obs(k,people=2.)),g.call(b,g.obs(k,people=2.)))
                self.assertEqual(a[0]._policy.storage_safety.report(),b[0]._policy.storage_safety.report())
if __name__=='__main__':unittest.main(verbosity=2)
