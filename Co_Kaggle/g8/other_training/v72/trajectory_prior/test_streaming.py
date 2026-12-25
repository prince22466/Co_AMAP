"""Synthetic runtime contract, factor and streaming checks (no real traces)."""
import copy,itertools,json,os,sys,unittest
from pathlib import Path
import numpy as np
from numpy.testing import assert_allclose
HERE=Path(__file__).resolve().parent
for p in (HERE.parent/'source',HERE.parent/'integration',HERE.parent):sys.path.insert(0,str(p))
from trajectory_prior.streaming import (V72TrajectoryHistory,v72_trajectory_joint_map,
                                        v72_trajectory_condition_factor)
from trajectory_prior.runtime import V72TrajectoryBackend
from occupancy_model_v72_final_guarded import V72FinalReliabilityInference
P0=np.ones((2,1))
A1=np.array([[.25,.75],[.75,.25]])
P1=v72_trajectory_condition_factor(A1,np.zeros_like(A1))

def sample(i,m,head=1,key=('room-a','room-b'),factor=True):
    n=i%288
    p,a=(P1,A1) if head else (P0,P0)
    return m.step(p,a if factor else None,head,n/12,(i//288)%7,key)

class StreamingTests(unittest.TestCase):
    def test_exact_factor_and_map(self):
        a=np.array([[.4,.4,.2,.1],[.5,.3,.2,0],[.7,0.,.2,.1]])
        d=np.linspace(-.9,.9,a.size).reshape(a.shape)
        q=v72_trajectory_condition_factor(a,d)
        b=a*np.exp(d); combos=[(k,np.prod(b[np.arange(3),k])) for k in itertools.product(range(4),repeat=3) if sum(k)==3]
        ref=np.zeros_like(a);total=sum(w for _,w in combos)
        for k,w in combos:ref[np.arange(3),k]+=w/total
        assert_allclose(q,ref,atol=1.e-12)
        self.assertEqual(v72_trajectory_joint_map(q).sum(),3)
        self.assertEqual(q[1,3],0.)

    def test_first_day_partial_slot_and_future(self):
        m=V72TrajectoryHistory()
        for i in range(72,289):
            r=sample(i,m);self.assertFalse(r['current']['correction_applied'])
            self.assertFalse(r['future_60min']['supported'])
        for i in range(289,366):r=sample(i,m)
        self.assertTrue(r['current']['correction_applied'])
        self.assertTrue(r['future_60min']['supported'])
        self.assertFalse(r['future_60min']['conditioned_on_future_total'])
        self.assertEqual(r['future_60min']['interval_minutes'],(55,60))
        self.assertFalse(m._completed[0][0][2][:71].any())
        self.assertEqual(r['current']['map_count'].sum(),1)

    def test_reset_gap_room_order_bad_total_factor(self):
        m=V72TrajectoryHistory()
        for i in range(2*288):r=sample(i,m,head=int(i%11>3))
        self.assertTrue(m._completed[0])
        r=sample(2*288+3,m);self.assertEqual(r['matching_history_days'],0)
        self.assertFalse(r['future_60min']['supported'])
        r=sample(2*288+4,m,key=('room-b','room-a'));self.assertEqual(r['matching_history_days'],0)
        r=m.step(P1,A1,1.3,1.,2,('room-b','room-a'))
        self.assertFalse(r['supported']);self.assertEqual(m.retained_bytes(),0)
        r=sample(123,m,factor=False);assert_allclose(r['current']['distribution'],P1)
        self.assertFalse(r['current']['correction_applied'])

    def test_rollback_copies_no_future_leak(self):
        m=V72TrajectoryHistory()
        for i in range(1,386):r=sample(i,m,int(i%45<20))
        a=copy.deepcopy(m);b=copy.deepcopy(m)
        self.assertIs(a._completed[0][0][0],b._completed[0][0][0])
        self.assertFalse(a._completed[0][0][0].flags.writeable)
        self.assertIsNot(a._current_p,b._current_p)
        self.assertIsNot(a._ring,b._ring)
        q=sample(386,a);r=sample(386,b)
        assert_allclose(q['current']['distribution'],r['current']['distribution'])
        self.assertEqual(q['future_60min']['supported'],r['future_60min']['supported'])
        if q['future_60min']['supported']:assert_allclose(q['future_60min']['distribution'],r['future_60min']['distribution'])
        # Later branch observations cannot change earlier returned arrays.
        original=q['current']['distribution'].copy();sample(387,a,0)
        assert_allclose(q['current']['distribution'],original)
        self.assertNotEqual(a._last_tick,b._last_tick)
        for i in range(387,577):r=sample(i,b)
        self.assertLess(b.retained_bytes(),32*1024*1024)

    def test_midnight_and_dynamic_support(self):
        m=V72TrajectoryHistory()
        for i in range(1,566):r=sample(i,m)
        self.assertFalse(r['future_60min']['supported']) # observed slot 276
        self.assertEqual(r['future_60min']['reason'],'forecast_crosses_local_midnight')
        a=np.array([[.4,.4,.1,.1],[.2,.3,.4,.1]])
        p=v72_trajectory_condition_factor(a,np.zeros_like(a))
        r=m.step(p,a,3,566%288/12,1,('room-a','room-b'))
        self.assertEqual(r['current']['map_count'].sum(),3)
        self.assertEqual(r['current']['distribution'].shape,(2,4))

if __name__=='__main__':unittest.main(verbosity=2)
