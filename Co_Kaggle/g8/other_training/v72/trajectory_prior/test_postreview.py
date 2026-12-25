"""Post-review adversarial tests of the exact standalone organizer entrypoint.

Uses fictional observations, the embedded model and real adapter. No held-out
labels, retraining or controller-score inference. Set CO_AMAP_REPO and
V72_FIXTURE_NOTEBOOK to the candidate notebook; V72_MODEL_ARTIFACT to restored
frozen model and V72_MODEL_SOURCE_DIR to V72/source.
"""
import copy,json,os,sys,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from numpy.testing import assert_array_equal
HERE=Path(__file__).resolve().parent
for p in (HERE.parent/'source',HERE.parent/'integration',HERE.parent):sys.path.insert(0,str(p))
from test_gateway_fixture import gateway,call,obs
from test_guarded_backend_parity import frame


def same_old(a,b):
    """All legacy outputs, including vocabulary and diagnostics, stay exact."""
    keys=set(a)-{'count_prediction'};assert keys==set(b)-{'count_prediction'}
    for key in keys:
        x,y=a[key],b[key]
        if isinstance(x,np.ndarray):assert_array_equal(x,y,err_msg=key)
        else:assert x==y,(key,x,y)


def same_action(a,b):
    assert_array_equal(a['continuous_action'],b['continuous_action'])
    assert_array_equal(a['discrete_action'],b['discrete_action'])

class ReviewTests(unittest.TestCase):
    def run_gateway(self,failure=None):
        rows=[]
        with gateway('review_injected_shadow_'+str(failure)) as g:
            for i in range(7):
                x=obs(i,people=3.,room1=294.8+.02*i,room2=295.1-.01*i,water=345.)
                if i==3 and failure is not None:
                    with patch.object(g[2].V72TrajectoryHistory,'step',side_effect=failure('injected shadow-only fault')):
                        action=call(g,x)
                else:action=call(g,x,i==0)
                p=g[0]._policy;a=p.actor;last=a._v72_last
                rows.append(dict(action=action,prediction=copy.deepcopy(last['prediction']),
                                 ready=last['ready'],learned_supported=last['learned_supported'],
                                 reason=last['reason'],history_len=len(a._v72_history),
                                 vacancy=last['vacant'].copy(),new=p.get_occupancy_prediction()))
            # Returned arrays are copies, not aliases into selected state.
            q=p.get_occupancy_prediction();q['current']['distribution'][:]=0.
            self.assertTrue((p.get_occupancy_prediction()['current']['distribution'].sum(1)>0).all())
        return rows

    def test_gateway_shadow_exception_preserves_exact_observer_admission_actions(self):
        baseline=self.run_gateway()
        for exc in (ValueError,TypeError,ArithmeticError,MemoryError,RuntimeError,AssertionError):
            fault=self.run_gateway(exc)
            for i,(a,b) in enumerate(zip(baseline,fault)):
                same_action(a['action'],b['action']);same_old(a['prediction'],b['prediction'])
                for key in ('ready','learned_supported','reason','history_len'):self.assertEqual(a[key],b[key],(exc,i,key))
                assert_array_equal(a['vacancy'],b['vacancy'])
                if i==3:
                    self.assertFalse(b['new']['supported'])
                    self.assertEqual(b['new']['reason'],'shadow_prediction_exception')
                    self.assertEqual(b['new']['error_type'],exc.__name__)
                elif i>3:self.assertTrue(b['new']['supported'])

    def test_public_bare_clock_gap_duplicate_mapping_and_room_count(self):
        with gateway('review_direct_mapping') as g:
            art=g[2].V72_ARTIFACT;factory=lambda:g[2].V72Backend(art)
            m=factory();names=tuple('abcde')
            for i in range(5):
                x,G=frame(i,R=5,N=3);m.step(x,G,raw_schedule=(True,True),room_ids=names)
            # Verified same-size room permutation is a new positional state.
            x,G=frame(5,R=5,N=3);x=x[::-1].copy();names=names[::-1]
            result=m.step(x,G,raw_schedule=(True,True),room_ids=names)
            fresh=factory().step(x,G,raw_schedule=(True,True),room_ids=names)
            same_old(result,fresh);assert_array_equal(result['count_prediction']['current']['distribution'],fresh['count_prediction']['current']['distribution'])
            # Different room count is legitimate and cannot broadcast old lag.
            x,G=frame(6,R=4,N=2);names=tuple('abcd');result=m.step(x,G,raw_schedule=(True,True),room_ids=names)
            same_old(result,factory().step(x,G,raw_schedule=(True,True),room_ids=names))
            for i in (7,8):
                x,G=frame(i,R=4,N=3);m.step(x,G,raw_schedule=(True,True),room_ids=names)
            # Gap and duplicate both recold the original state BEFORE it runs.
            for i in (11,11):
                x,G=frame(i,R=4,N=3);result=m.step(x,G,raw_schedule=(True,True),room_ids=names)
                same_old(result,factory().step(x,G,raw_schedule=(True,True),room_ids=names))
                self.assertFalse(result['count_prediction']['current']['correction_applied'])
            # Bare API can explicitly reset, including whole-week ambiguous gap.
            x,G=frame(12,R=4,N=3);result=m.step(x,G,raw_schedule=(True,True),room_ids=names,reset=True)
            same_old(result,factory().step(x,G,raw_schedule=(True,True),room_ids=names))

    def test_invalid_ids_shadow_abstain_without_observer_side_effect(self):
        with gateway('review_bad_identity') as g:
            art=g[2].V72_ARTIFACT;good=g[2].V72Backend(art);bad=g[2].V72Backend(art);names=tuple('abcde')
            cases=[names,names,names,('a','a','c','d','e'),('x',),('a','b',None,'d','e'),('a','b',np.nan,'d','e'),('a','b',np.inf,'d','e'),('a','b','','d','e'), 'abcde',names]
            for i,ids in enumerate(cases):
                x,G=frame(i,R=5,N=3)
                a=good.step(x,G,raw_schedule=(True,True),room_ids=names)
                b=bad.step(x,G,raw_schedule=(True,True),room_ids=ids)
                if i==len(cases)-1:
                    fresh=g[2].V72Backend(art).step(x,G,raw_schedule=(True,True),room_ids=names)
                    same_old(fresh,b)
                    self.assertFalse(b['count_prediction']['current']['correction_applied'])
                else:
                    same_old(a,b)
                if ids!=names:
                    self.assertFalse(b['count_prediction']['supported']);self.assertEqual(b['count_prediction']['reason'],'invalid_room_identity')

    def test_off_grid_and_invalid_raw_clock_cannot_reuse_lag(self):
        with gateway('review_bad_clock') as g:
            art=g[2].V72_ARTIFACT;factory=lambda:g[2].V72Backend(art);m=factory()
            for i in range(5):
                x,G=frame(i,R=3,N=2);m.step(x,G,raw_schedule=(True,True))
            x,G=frame(5,R=3,N=2);G[4]+=0.02
            a=m.step(x,G,raw_schedule=(True,True));same_old(a,factory().step(x,G,raw_schedule=(True,True)))
            self.assertFalse(a['count_prediction']['future_60min']['supported'])
            # The next valid five-minute-grid frame must also be fresh.
            x,G=frame(6,R=3,N=2);same_old(m.step(x,G,raw_schedule=(True,True)),factory().step(x,G,raw_schedule=(True,True)))
            x,G=frame(7,R=3,N=2);G[4]=np.nan;a=m.step(x,G,raw_schedule=(True,True))
            self.assertFalse(a['supported']);self.assertFalse(a['count_prediction']['supported'])
            x,G=frame(8,R=3,N=2);same_old(m.step(x,G,raw_schedule=(True,True)),factory().step(x,G,raw_schedule=(True,True)))

    def test_selected_gateway_rollback_with_real_streaming_bank(self):
        with gateway('review_real_rollback') as g:
            # Fill actual model history across midnight. Fixture weekday is
            # fixed, so start at local morning rather than forge a midnight.
            for i in range(5):call(g,obs(i,water=345.),i==0)
            policy=g[0]._policy;s=policy.storage_safety;actor=policy.actor
            backend=actor._v72_model.model;before=backend.trajectory_history._last_tick
            before_valid=backend.trajectory_history._current_valid.copy()
            def prepare(b,o,a):s.actual=345.;s.reference=340.;s.valid=True;s.rates=(2.,2.)
            with patch.object(s,'prepare',side_effect=prepare),patch.object(s,'supports_stock',return_value=True),patch.object(s,'decide',return_value=(None,None,None)):
                action=call(g,obs(5,water=345.))
            chosen=policy.actor;self.assertIsNot(chosen,actor)
            h=chosen._v72_model.model.trajectory_history
            self.assertEqual(h._last_tick,(before+1)%(7*288))
            self.assertEqual(h._current_valid.sum(),before_valid.sum()+1)
            self.assertEqual(policy.v72_diagnostics['decisions'],6)
            self.assertTrue(policy.get_occupancy_prediction()['current']['supported'])
            self.assertIsNot(h,backend.trajectory_history)
            self.assertIsNone(chosen._v72_gateway_observation)

    def test_shadow_copy_exception_cannot_abort_real_storage_rollback(self):
        def fixture(fault=False):
            with gateway('review_copy_failure_'+str(fault)) as g:
                for i in range(5):call(g,obs(i,water=345.),i==0)
                policy=g[0]._policy;s=policy.storage_safety;actor=policy.actor
                def prepare(b,o,a):s.actual=345.;s.reference=340.;s.valid=True;s.rates=(2.,2.)
                with patch.object(s,'prepare',side_effect=prepare),patch.object(s,'supports_stock',return_value=True),patch.object(s,'decide',return_value=(None,None,None)):
                    if fault:
                        with patch.object(g[2].V72TrajectoryHistory,'__deepcopy__',side_effect=MemoryError('shadow copy fault')):
                            action=call(g,obs(5,water=345.))
                    else:action=call(g,obs(5,water=345.))
                self.assertIsNot(policy.actor,actor)
                self.assertTrue(policy.actor._v72_last['learned_supported'])
                return action,copy.deepcopy(policy.actor._v72_last['prediction']),policy.get_occupancy_prediction()
        original=fixture();failure=fixture(True)
        same_action(original[0],failure[0]);same_old(original[1],failure[1]);self.assertTrue(failure[2]['supported'])

    def test_gateway_accessor_never_returns_stale_on_missing_or_new_scenario(self):
        with gateway('review_accessor_unavailable') as g:
            for i in range(5):call(g,obs(i),i==0)
            p=g[0]._policy;self.assertTrue(p.get_occupancy_prediction()['supported'])
            for i,count in enumerate((np.nan,-2.,1.4,np.inf),5):
                call(g,obs(i,people=count));cp=p.get_occupancy_prediction()
                self.assertTrue(cp is None or not cp['supported'])
                last=p.actor._v72_last
                self.assertTrue(last is None or not last['vacant'].any())
            # Missing physical room reading chooses parent fallback. No previous
            # occupancy object or history may survive as the selected output.
            call(g,obs(9,room1=np.nan));self.assertIsNone(p.get_occupancy_prediction())
            call(g,obs(10));cp=p.get_occupancy_prediction()
            self.assertTrue(cp is None or cp['matching_history_days']==0)
            call(g,obs(0),True);new=g[0]._policy
            self.assertIsNot(new,p);cp=new.get_occupancy_prediction()
            self.assertTrue(cp is None or cp['matching_history_days']==0)

    def test_weekend_and_week_boundary_is_contiguous(self):
        with gateway('review_weekday_wrap') as g:
            art=g[2].V72_ARTIFACT;m=g[2].V72Backend(art)
            # Last five-minute interval of Sunday is observed at Monday 00:00,
            # and the first Monday interval at Monday 00:05. Public clock wraps
            # weekly; same observer must survive a valid adjacent sequence.
            for t,day,slot in ((0,6,286),(1,6,287),(2,0,0),(3,0,1)):
                x,G=frame(t,R=2,N=2);G[4]=slot/12;G[5]=day
                p=m.step(x,G,raw_schedule=(True,True));self.assertTrue(p['supported'])
                self.assertEqual(p['count_prediction']['observed_slot'],(slot-1)%288)
            h=m.model.trajectory_history;self.assertEqual(len(h._completed[1]),1)
            self.assertEqual(h._completed[1][0][2].sum(),3)
            self.assertEqual(h._current_valid.sum(),1)
            self.assertEqual(h._group,0);self.assertEqual(h._last_tick,1)

if __name__=='__main__':unittest.main(verbosity=2)
