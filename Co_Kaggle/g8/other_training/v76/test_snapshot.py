"""Public fictional gateway, seeded supported storage surplus, injected allocation faults."""
import os,json,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import sys
# Reuse the published V75 organizer-gateway fixture without modifying it.
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v75"))
import gateway_fixture as g

ORIGINAL_METADATA=g.metadata
BASE=Path(os.environ['V75_PUBLISHED_NOTEBOOK'])
FIXED=Path(os.environ['V76_NOTEBOOK'])

def metadata():
    m=ORIGINAL_METADATA()
    m['action_normalization_metadata']={
        k:dict(min_native_value=l,max_native_value=h,min_normalized_value=-1,max_normalized_value=1)
        for k,l,h in [('supply_water_temperature_setpoint',310,350),('differential_pressure_setpoint',0,20),
                      ('reheat_valve_percentage_command',0,1),('supply_air_damper_percentage_command',0,1),
                      ('ahu_1_supply_air_temperature_setpoint',285,305)]}
    return m

def seed(gw):
    # A fictional gateway frame, followed by a seeded *supported* retained
    # state. This deliberately does not claim that a real simulator acquired it.
    g.call(gw,g.obs(100,people=2.),True)
    p=gw[0]._policy;s=p.storage_safety;a=p.actor;b=p.baseline
    a.instant_boiler=False
    s.rise[:]=[1.]*3;s.fall[:]=[1.]*3
    s.previous=dict(actual=350.,reference=349.9995,native=349.9995,issued=350.,
                    gap=.0005,modified=True,rates=(1.,1.))
    return p,s,a,b

def inject(gw,kind):
    p,s,a,b=seed(gw)
    trace=[]
    real_apply=type(a).apply
    original_prepare=type(s).prepare
    prepare_trace=[]
    def prepare(self,base,obs,actor):
        original_prepare(self,base,obs,actor)
        checked=self.supports_stock(base,actor) and self.actual-self.reference>self.EPS
        prepare_trace.append((checked,self.actual,self.reference))
    def apply(actor,base,obs,nominal):
        trace.append(float(obs[5]))
        return real_apply(actor,base,obs,nominal)
    fault=[]
    def fail_copy(self,memo):
        fault.append('copy')
        raise MemoryError('injected core learned copy')
    x=g.obs(101,people=2.)
    orig_array=np.array
    def fail_array(arg,*args,**kw):
        if arg is x and kw.get('copy') is True:
            fault.append('obs')
            raise MemoryError('injected virtual observation allocation')
        return orig_array(arg,*args,**kw)
    from contextlib import ExitStack
    with ExitStack() as stack:
        stack.enter_context(patch.object(type(a),'apply',apply))
        stack.enter_context(patch.object(type(s),'prepare',prepare))
        if kind=='copy':stack.enter_context(patch.object(type(a._v72_model),'__deepcopy__',fail_copy,create=True))
        if kind=='obs':stack.enter_context(patch.object(np,'array',fail_array))
        try:
            result=g.call(gw,x)
            escaped=False
        except MemoryError:
            escaped=True;result=None
    assert prepare_trace and prepare_trace[0][0],prepare_trace
    assert kind is None or fault==[kind],fault
    return escaped,result,trace,prepare_trace

class SnapshotTests(unittest.TestCase):
    def test_published_reproduces_core_copy_escape(self):
        for kind in ('copy','obs'):
            with self.subTest(kind=kind),patch.object(g,'metadata',side_effect=metadata),g.gateway(BASE,'original_failure_'+kind) as gw:
                escaped,_,trace,_=inject(gw,kind)
                self.assertTrue(escaped)
                self.assertEqual(trace,[])
    def test_published_control_reaches_virtual_path(self):
        with patch.object(g,'metadata',side_effect=metadata),g.gateway(BASE,'normal') as gw:
            escaped,_,trace,_=inject(gw,None)
            self.assertFalse(escaped)
            self.assertLess(trace[0],350.)
    def test_independent_disable_restores_published_failure_behavior(self):
        with patch.object(g,'metadata',side_effect=metadata),g.gateway(FIXED,'disabled') as gw:
            with patch.object(gw[2],'V76_SNAPSHOT_GUARD_ENABLED',False):
                escaped,_,trace,_=inject(gw,'copy')
            self.assertTrue(escaped)
            self.assertEqual(trace,[])
    def test_fixed_fallback_both_allocations(self):
        for kind in ('copy','obs'):
            with self.subTest(kind=kind),patch.object(g,'metadata',side_effect=metadata),g.gateway(FIXED,'fixed_'+kind) as gw:
                escaped,result,trace,prepare_trace=inject(gw,kind)
                self.assertFalse(escaped)
                self.assertEqual(trace,[350.])
                p=gw[0]._policy;s=p.storage_safety
                self.assertTrue(s.fault_latched)
                self.assertTrue(s.outstanding_unverified)
                self.assertEqual(s.unverified_steps,1)
                self.assertEqual(s.reference,s.actual)
                self.assertIsNone(s.rates)
                g.call(gw,g.obs(102,people=2.))
    def test_fixed_existing_rollback_parity(self):
        def reject(s,b,obs,a,native):
            # Force only the existing transaction rejection outcome, not the
            # branch under test or the gateway's actual physical dispatch.
            return native, None, None
        with patch.object(g,'metadata',side_effect=metadata),g.gateway(BASE,'rollback_ref') as old,g.gateway(FIXED,'rollback_new') as new:
            with patch.object(old[2].V71TankSafety,'decide',reject),patch.object(new[2].V71TankSafety,'decide',reject):
                ea,aa,ta,_=inject(old,None);eb,bb,tb,_=inject(new,None)
            self.assertFalse(ea or eb)
            g.parity(aa,bb);self.assertEqual(ta,tb)
            self.assertEqual(len(ta),2)
            self.assertLess(ta[0],350.)
            self.assertEqual(ta[1],350.)
    def test_fixed_ordinary_supported_path_parity(self):
        with patch.object(g,'metadata',side_effect=metadata),g.gateway(BASE,'normal_ref') as old,g.gateway(FIXED,'normal_new') as new:
            ea,aa,ta,_=inject(old,None);eb,bb,tb,_=inject(new,None)
            self.assertFalse(ea or eb)
            g.parity(aa,bb);self.assertEqual(ta,tb)
            for k in range(102,108):
                g.parity(g.call(old,g.obs(k,people=2.)),g.call(new,g.obs(k,people=2.)))
if __name__=='__main__':unittest.main(verbosity=2)
