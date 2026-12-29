"""Small deterministic tests: inverse physics, constraints, real V78 menu entry."""
import json
import math
from pathlib import Path
import sys
import types
import unittest

import numpy as np
from patch_equiv import patch_source

ROOT=Path(__file__).parent
ORIGINAL=next((base/path for base in (ROOT,*ROOT.parents) for path in (
    'v78-daily-2026-12-29/v78.ipynb',
    'submissions/submission-nb - Version 78.ipynb',
    'Co_Kaggle/g8/submissions/submission-nb - Version 78.ipynb',
) if (base/path).is_file()),None)
if ORIGINAL is None:
    raise FileNotFoundError('V78 submission notebook is required')

def load_module(name,src):
    m=types.ModuleType(name)
    sys.modules[name]=m
    m.smart_buildings_inference_server=types.SimpleNamespace(Policy=object)
    src=src.replace('from kaggle_evaluation import smart_buildings_inference_server',
                    '# local test policy base')
    exec(compile(src,name,'exec'),m.__dict__)
    return m

class TestInverse(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source=next("".join(c["source"]) for c in json.loads(ORIGINAL.read_text())["cells"]
                    if c["cell_type"]=="code" and "class TransferPolicy(" in "".join(c["source"]))
        cls.original=load_module("local_v78_equiv",source)
        cls.patched=load_module("local_v80_equiv",patch_source(source))

    def native(self):
        # SAT 291 K, room idle > 298 K, flow above the running floor.
        p=math.sqrt(5.*(float(np.float32(.2*1.3**2-1.))+1.))
        d=(np.array([.6,.8])*2-1).astype(np.float32).astype(float)*.5+.5
        ar=p*d
        return (291.,.62,p,d,ar,np.zeros_like(ar),"native")

    def options(self):
        return dict(air_scale=1.,min_peak=1.,min_damper=.1,max_recirc=.7,
                    max_air=5.,sat_grid=(287.,289.,291.,293.,296.,305.))

    def inverse(self,ref=None,idle=None,gain=None,demand=None,**override):
        return self.patched._v80_inverse_dry_rows(
            self.native() if ref is None else ref,
            np.array([298.,299.]) if idle is None else idle,
            np.array([.18,.21]) if gain is None else gain,
            np.array([-1.,-.8]) if demand is None else demand,
            298.,303.,**(dict(self.options(),**override)))

    def test_equivalent_and_lower_cost(self):
        native=self.native()
        rows=self.inverse()
        self.assertEqual(len(rows),2)
        sat0,rc0,pk0,dm0,ar0,vl0,_=native
        target=np.array([298.,299.]);gain=np.array([.18,.21])
        mixed=.62*298.+.38*303.
        t0=(target+gain*ar0*sat0)/(1+gain*ar0)
        proxy0=(ar0.sum()*pk0**2,ar0.sum()*(mixed-sat0))
        for sat,rc,p,dm,ar,vl,name in rows:
            self.assertTrue(np.allclose((target+gain*ar*sat)/(1+gain*ar),t0,atol=2e-6,rtol=0.))
            self.assertTrue(np.all((dm>=.1)&(dm<=1.)))
            self.assertTrue(np.all(vl==0.))
            self.assertTrue(ar.sum()<ar0.sum())
            self.assertTrue(ar.sum()*p**2<proxy0[0])
            self.assertTrue(ar.sum()*(mixed-sat)<proxy0[1])
            self.assertEqual(name,'equiv_cold_sat_less_air')
            self.assertAlmostEqual(rc,.62)
            # The entry point quantizes each emitted actuator to float32.
            ps=float(np.float32(.2*p*p-1.))
            ds=(np.asarray(2*dm-1,dtype=np.float32).astype(float)+1)*.5
            rs=(float(np.float32(2*rc-1.))+1)*.5
            ss=295+10*float(np.float32((sat-295.)/10.))
            actual_air=math.sqrt(5*(ps+1))*ds
            actual_supply=min(ss,rs*298.+(1-rs)*303.)
            actual=(target+gain*actual_air*actual_supply)/(1+gain*actual_air)
            self.assertTrue(np.allclose(actual,t0,rtol=0.,atol=2e-6))

    def test_abstain_reheat_or_heating(self):
        ref=list(self.native());ref[5]=np.array([0.,.01])
        self.assertEqual(self.inverse(ref=tuple(ref)),[])
        self.assertEqual(self.inverse(demand=np.array([-1.,.1])),[])
        self.assertEqual(self.inverse(demand=np.array([0.,0.])),[])

    def test_floor_cap_and_cold_limit(self):
        self.assertEqual(self.inverse(min_damper=.95),[])
        self.assertEqual(self.inverse(max_air=.001),[])
        self.assertEqual(self.inverse(min_peak=1.5),[])
        ref=list(self.native());ref[0]=285.
        self.assertEqual(self.inverse(ref=tuple(ref)),[])

    def test_dedup_at_next_cold_limit(self):
        ref=list(self.native());ref[0]=287.
        rows=self.inverse(ref=tuple(ref))
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0][0],285.)

    def menu(self,module,enable=None):
        """Exercise actual source menu with all alternatives scored by one proxy."""
        if enable is not None:
            module.V80_EQUIV_ENABLED=enable
        module._v73_tighten_band=lambda *a:(None,None)
        native=self.native();sat0,rc0,pk0,dm0,ar0,vl0,_=native
        gain=np.array([.18,.21]);sig=np.array([.02,.02]);mem=np.zeros(2)
        current=np.array([298.,298.]);idle=np.array([298.,299.])
        real_low,real_high=294.,300.
        margin=.035
        low=np.full(2,real_low+margin);high=np.full(2,real_high-margin)
        demand=np.array([-1.,-.8]);lower=(low-idle)/gain
        unit={'supply':0,'recirc':1,'pressure':2,'zones':[{'damper':3},{'damper':4}]}
        c=np.array([(sat0-295)/10,2*rc0-1,.2*pk0**2-1,
                    *(2*dm0-1)],dtype=np.float32)
        # Reconstruct the native command model exactly as the production menu does.
        sat0=295+10*float(c[0])
        pk0=math.sqrt(5*(float(c[2])+1))
        dm0=(c[3:].astype(float)+1)*.5
        ar0=pk0*dm0
        notes={}; captured={}
        def note(key,count=1):notes[key]=notes.get(key,0)+count
        def score(run,sat,rec,peak,air,valve,*args):
            captured['sat']=sat.tolist();captured['air']=air.tolist()
            values=air.sum(axis=1)
            return values,np.stack((values,np.zeros(len(values))),axis=1),np.zeros((len(values),2,1,2)),np.zeros((len(values),2,1,2))
        a=types.SimpleNamespace(
            baseline=types.SimpleNamespace(comfort=(real_low,real_high)),
            response=types.SimpleNamespace(gain=gain,sigma=sig,memory=mem),
            _v73_planning_intent={'urgency':np.zeros(2)},ctx_tank=350.,
            _emergency_risk=lambda *a:(False,False),_v73_note=note,
            areas={id(unit):np.array([.5,.5])},AIR=1.,WATER=1.,DISCHARGE=313.,
            base_margin=.015,sigma_mult=1.,_running_limits=lambda:None,
            _build_candidates=lambda *a: (np.zeros(0,dtype=bool),None,None,None,None,None,None,None),
            instant_boiler=False,MAX_FLOW_M3_S=5.,adaptive_hvac=False,hvac_id=None,
            _cur_ahu_idx=0,AIR_RHO_CP=1.,SAT_CANDIDATES=(287.,289.,291.,293.,296.,305.),
            _step_weights=lambda *a:(None,)*6,
            horizon=1,ctx_now=True,ctx_soon=True,_v74_rollout_score=score,min_gain_frac=0.)
        choice=module.AdaptiveBuildingActor._v74_compare_service(
            a,unit,303.,current,demand,lower,low,high,c,(ar0,ar0*sat0,vl0),slice(0,2))
        return choice,notes,captured

    def test_menu_disabled_parity_and_enabled_candidate(self):
        original=self.menu(self.original)
        disabled=self.menu(self.patched,False)
        self.assertEqual(original[1:],disabled[1:])
        self.assertEqual(original[0],disabled[0])
        enabled=self.menu(self.patched,True)
        self.assertGreater(enabled[1].get("v80_equiv_cold_proposals",0),0)
        self.assertIsNotNone(enabled[0])
        self.assertEqual(enabled[0][-1],"equiv_cold_sat_less_air")

if __name__=="__main__":
    unittest.main()
