"""V75 advisory vacancy regression fixtures. No training or simulator run."""
from pathlib import Path
import os
import sys
import unittest
from unittest.mock import patch
import numpy as np

# Use the same organizer gateway fixture as the integrated tests.
import gateway_fixture as gateway
CANDIDATE = Path(os.environ['V75_FIXTURE_NOTEBOOK'])
BASE = Path(os.environ['V74_FIXTURE_NOTEBOOK'])


def fabricated_prediction():
    return dict(
        supported=True, admission_score=np.array([.95, .4, .4, .1, .95]),
        vacancy_now=np.array([.9, .4, .5, .2, .8]),
        vacancy_action=np.array([.9, .3, .7, .2, .8]), threshold=.935,
        admit_vacant=np.array([True, False, False, False, True]),
        room_supported=np.array([True, True, True, False, True]))


class HybridTests(unittest.TestCase):
    def test_support_no_admission_and_occupancy_majority(self):
        with gateway.gateway(CANDIDATE, 'evidence') as (_, _, mod):
            p = fabricated_prediction()
            valid, admitted, occupied = mod.v75_learned_evidence(p, np.ones(5,bool), 2., True, True, 5)
            np.testing.assert_array_equal(valid,[True,True,True,False,True])
            np.testing.assert_array_equal(admitted,[True,False,False,False,True])
            np.testing.assert_array_equal(occupied,[False,True,False,False,False])
            for bad in (None, dict(p,supported=False), dict(p,threshold=float('nan'))):
                result=mod.v75_learned_evidence(bad,np.ones(5,bool),2.,True,True,5)
                for x in result:self.assertFalse(x.any())
            # Not-in-service is not a valid no-admission: all support is false.
            result=mod.v75_learned_evidence(p,np.ones(5,bool),2.,True,False,5)
            self.assertFalse(result[0].any())
            # Contradictory all-room vacancy cannot qualify learned evidence.
            contradictory=dict(p,room_supported=np.ones(5,bool),admission_score=np.ones(5),
                               admit_vacant=np.ones(5,bool))
            for x in mod.v75_learned_evidence(contradictory,np.ones(5,bool),2.,True,True,5):
                self.assertFalse(x.any())

    def test_no_learned_only_and_native_fallback(self):
        with gateway.gateway(CANDIDATE, 'projection') as (_,_,mod):
            # native agreement; confirmed unsafe occupied; ambiguous; unsupported;
            # learned-only; known occupied but physically safe.
            base=np.array([True, True, True, True, False, True])
            support=np.array([True, True, True, False, True, True])
            admit=np.array([True, False, False, False, True, False])
            occupied=np.array([False, True, False, False, False, True])
            unsafe=np.array([False, True, True, True, True, False])
            selected,veto=mod.v75_select_native_vacancies(base,support,admit,occupied,unsafe)
            np.testing.assert_array_equal(selected,[True,False,True,True,False,True])
            np.testing.assert_array_equal(veto,[False,True,False,False,False,False])
            self.assertFalse((selected & ~base).any())

    def test_native_tracker_exact_lifecycle_gap_and_resource_independence(self):
        with gateway.gateway(CANDIDATE, 'native') as g:
            gateway.call(g,gateway.obs(160),True)
            actor=g[0]._policy.actor
            b=g[0]._policy.baseline
            mod=g[2]
            # Make the native headcount/innovation example explicit: a two-tick
            # delayed departure pulse in room 1.
            actor._v75_native_tracker=None;actor._v75_native_tick=None
            actor._v72_ready=False;actor._v72_prediction=None
            actor.tail_safe=True;actor.adaptive_materials=True
            actor.response.stable=np.ones(2,bool)
            native_function=actor._v75_native_vacancy
            with patch.object(actor,'_inferred_room_cap',return_value=1):
                actor.day_steps=83;actor._v72_call_tick=80
                got,why=native_function(b,True,2.,False,False,2)
                self.assertEqual(why,'service_gate');self.assertFalse(got.any())
                self.assertIsNone(actor._v75_native_tracker)
                oracle=mod.AdaptiveSafeOccupancy(2,room_cap=1,headcount_guard=True,adaptive=True)
                seq=[(2.,[0.,0.]),(1.,[0.,0.]),(1.,[-.14,0.]),(1.,[0.,0.])]
                for k,(people,innov) in enumerate(seq):
                    actor.day_steps=84+k;actor._v72_call_tick=81+k
                    actor.response.innovation=np.array(innov)
                    result,why=native_function(b,True,people,False,False,2)
                    np.testing.assert_array_equal(result,oracle.update(people,np.array(innov),np.ones(2,bool),room_cap=1))
                    self.assertEqual(why,'native_supported')
                np.testing.assert_array_equal(result,[True,False])
                # Noncontiguous ticks cannot reuse the previous vacant state.
                actor._v72_call_tick=90
                result,_=native_function(b,True,1.,False,False,2)
                self.assertFalse(result.any())
                # Incompatible mapping/observations reset native evidence.
                actor.response.innovation=np.array([np.nan,0.])
                actor._v72_call_tick=91
                result,why=native_function(b,True,1.,False,False,2)
                self.assertFalse(result.any());self.assertEqual(why,'native_unsupported')
                self.assertIsNone(actor._v75_native_tracker)

    def test_disabled_hybrid_actual_gateway_parity(self):
        with gateway.gateway(BASE,'baseline') as prior,gateway.gateway(CANDIDATE,'disabled') as new:
            new[2].V75_HYBRID_ENABLED=False
            new[2].V75_RESTORE_NATIVE_CLOSURE=False
            new[2].V75_STREAM_ENABLED=False
            new[2].V75_FEEDBACK_GUARD=False
            water=350.
            for tick in range(220):
                x=gateway.obs(tick,water=water)
                a=gateway.call(prior,x.copy(),tick==0)
                b=gateway.call(new,x.copy(),tick==0)
                gateway.parity(a,b)
                water=330.+20.*float(b['continuous_action'][3])
            self.assertFalse(hasattr(new[0]._policy,'v75_vacancy_statistics'))

    def test_advisory_ablation_keeps_native_and_no_nonservice_unsupported(self):
        with gateway.gateway(CANDIDATE,'nativeonly') as g:
            mod=g[2]
            gateway.call(g,gateway.obs(160),True)
            a=g[0]._policy.actor;b=g[0]._policy.baseline
            # Patch exact optional producer and native tracker boundary,
            # retaining V75's decision and diagnostic path.
            owning=next(k for k in type(a).__mro__ if '_v72_predict_vacant' in k.__dict__)
            parent=next(k for k in list(type(a).__mro__)[list(type(a).__mro__).index(owning)+1:]
                        if '_v72_predict_vacant' in k.__dict__)
            native=np.array([True,False]);false=np.zeros(2,dtype=bool);true=np.ones(2,dtype=bool)
            def underlying(*args):
                a._v72_last={'reason':'learned_direct','vacant':false.copy(),'learned_supported':True}
                return false
            with patch.object(parent,'_v72_predict_vacant',side_effect=underlying), \
                 patch.object(a,'_v75_native_vacancy',return_value=(native,'native_supported')), \
                 patch.object(mod,'v75_learned_evidence',return_value=(true,false,true)), \
                 patch.object(mod,'v75_coast_evidence',return_value=(true,false)), \
                 patch.object(mod,'V75_ADVISORY_ENABLED',False):
                a._v72_call_tick=161
                np.testing.assert_array_equal(a._v72_predict_vacant(b,True,True,1.,False,False,2), native)
                self.assertEqual(a._v75_vacancy_diag['native_vetoed_room_ticks'],0)
                self.assertEqual(a._v75_vacancy_diag['selected_room_ticks'],1)
            with patch.object(parent,'_v72_predict_vacant',side_effect=underlying), \
                 patch.object(a,'_v75_native_vacancy',return_value=(native,'native_supported')), \
                 patch.object(mod,'v75_learned_evidence',return_value=(true,false,true)), \
                 patch.object(mod,'v75_coast_evidence',return_value=(true,false)), \
                 patch.object(mod,'V75_ADVISORY_ENABLED',True), \
                 patch.object(mod,'v75_feedback_mask',return_value=true,create=True):
                a._v72_call_tick=162
                np.testing.assert_array_equal(a._v72_predict_vacant(b,True,True,1.,False,False,2), false)
                self.assertEqual(a._v75_vacancy_diag['native_vetoed_room_ticks'],1)
            with patch.object(parent,'_v72_predict_vacant',side_effect=underlying), \
                 patch.object(a,'_v75_native_vacancy',return_value=(native,'native_supported')), \
                 patch.object(mod,'v75_learned_evidence',return_value=(true,false,true)), \
                 patch.object(mod,'v75_coast_evidence',return_value=(true,false)), \
                 patch.object(mod,'v75_feedback_mask',return_value=false,create=True):
                a._v72_call_tick=163
                np.testing.assert_array_equal(a._v72_predict_vacant(b,True,True,1.,False,False,2), native)
                self.assertEqual(a._v75_vacancy_diag['native_retained_feedback_unsupported_room_ticks'],1)
            # Off-hours unsupported is not counted as failed prediction support.
            a._v72_call_tick=164
            a._v72_predict_vacant(b,False,False,0.,True,False,2)
            self.assertEqual(a._v75_vacancy_diag['learned_not_in_service_steps'],1)
            self.assertEqual(a._v75_vacancy_diag['learned_unsupported_room_ticks'],0)

    def test_enabled_gateway_actions_and_diagnostics(self):
        with gateway.gateway(CANDIDATE,'enabled') as g:
            water=350.
            for tick in range(260):
                # Fictional public measurements only. Large aggregate exercises
                # native capacity limits; no claim about real occupancy accuracy.
                x=gateway.obs(tick,water=water,people=120. if tick>=190 else None)
                action=gateway.call(g,x,tick==0)
                water=330.+20.*float(action['continuous_action'][3])
                q=getattr(g[0]._policy.actor,'_v72_last',None)
                if q is not None and 'v75_native_vacant' in q:
                    self.assertFalse((q['vacant'] & ~q['v75_native_vacant']).any())
            stats=g[0]._policy.v75_vacancy_statistics
            self.assertGreater(stats['native_gate_closed_steps'],0)
            self.assertGreater(stats['native_unsupported_steps'],0)
            self.assertIn('learned_not_in_service_steps',stats)
            self.assertGreaterEqual(stats['native_proposed_room_ticks'],stats['selected_room_ticks'])

    def test_optional_projection_exception_preserves_native(self):
        with gateway.gateway(CANDIDATE,'projection_fail') as g:
            gateway.call(g,gateway.obs(160),True)
            a=g[0]._policy.actor;b=g[0]._policy.baseline
            owning=next(k for k in type(a).__mro__ if '_v72_predict_vacant' in k.__dict__)
            parent=next(k for k in list(type(a).__mro__)[list(type(a).__mro__).index(owning)+1:]
                        if '_v72_predict_vacant' in k.__dict__)
            native=np.array([True,False])
            a._v72_call_tick=161
            with patch.object(parent,'_v72_predict_vacant',side_effect=ValueError('bad projection')), \
                 patch.object(a,'_v75_native_vacancy',return_value=(native,'native_supported')):
                selected=a._v72_predict_vacant(b,True,True,1.,False,False,2)
                np.testing.assert_array_equal(selected,native)
                self.assertEqual(a._v72_last['v75_learned_reason'],'v75_optional_projection_failed')
                self.assertEqual(a._v75_vacancy_diag['native_fallback_unsupported_room_ticks'],1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
