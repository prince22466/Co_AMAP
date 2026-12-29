"""Small deterministic tests of V80 passive admission and command transaction."""
import ast, math, json, unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from patch_passive import PASSIVE_SOURCE

class Native:
    coast_enabled=True; mpc_enabled=True; ctx_now=True; ctx_soon=True; ctx_empty=False
    ctx_eod_off=False; holiday_mode=False; _v73_planner_blocked=False; _dayrx_failed=False
    _v73_planning_intent={}
    ctx_tank=330.; AIR=1.; horizon=3; base_margin=.02; sigma_mult=1.; min_gain_frac=.01
    def __init__(self):
        self.unit={'run':0,'pressure':0,'supply':1,'recirc':2,'zones':[{'damper':3},{'damper':4}]}
        self.slices={id(self.unit):slice(0,2)}
        self.areas={id(self.unit):np.full(2,.5)}
        self.baseline=SimpleNamespace(comfort=(294.,298.),_v73_complete_mapping=True)
        self.response=SimpleNamespace(gain=np.ones(2),memory=np.full(2,.5),sigma=np.full(2,.02),
                                      last=np.full(2,297.))
        self.result=(np.full(2,.5),np.full(2,145.),np.zeros(2))
        self._v77_history=SimpleNamespace(forecast=None)
        self.logs=[];self.emergency=False
        self.scores=np.array([.01,.001])
        self.resources=np.array([[.01,0.],[.001,0.]])
        self.cold=np.zeros((2,2,3,2));self.hot=self.cold.copy()
    def dispatch(self,*a,**kw):
        return self.result
    def _v73_note(self,k): self.logs.append(k)
    def _emergency_risk(self,*a):return self.emergency,False
    def _running_limits(self):return None
    def _step_weights(self,*a):return np.ones(3),np.ones(3),np.ones(4,bool),0.,0.,0.
    def _v74_rollout_score(self,*a):
        assert np.array_equal(a[0],[True,False])
        assert (a[4][1]==0.).all() and (a[5][1]==0.).all()
        return self.scores,self.resources,self.cold,self.hot

ROOT=Path(__file__).resolve().parent
path=next((base/p for base in (ROOT,*ROOT.parents) for p in (
    'v78-daily-2026-12-29/v78.ipynb',
    'submissions/submission-nb - Version 78.ipynb',
    'Co_Kaggle/g8/submissions/submission-nb - Version 78.ipynb',
) if (base/p).is_file()),None)
if path is None:
    raise FileNotFoundError('V78 submission notebook is required')
src=next(''.join(c['source']) for c in json.loads(path.read_text())['cells'] if c['cell_type']=='code' and 'class TransferPolicy(' in ''.join(c['source']))
coast=next(x for x in ast.parse(src).body if isinstance(x,ast.FunctionDef) and x.name=='v74_coast_support')
g={'np':np,'math':math,'AdaptiveBuildingActor':Native}
exec(compile(ast.Module(body=[coast],type_ignores=[]),'native','exec'),g)
exec(PASSIVE_SOURCE,g)
class TestPassive(unittest.TestCase):
    def setUp(self):
        self.actor=g['AdaptiveBuildingActor']()
        self.c=np.array([-.8,-.5,.4,0.,0.],dtype=np.float32)
        self.d=np.ones(1,dtype=np.int32)
        self.audit=[]
        g['V80_PASSIVE_ENABLED']=False
        g['V80_PASSIVE_AUDIT']=None
    def invoke(self,**kwargs):
        return self.actor.dispatch(self.actor.unit,300.,np.full(2,297.),np.full(2,-.08),
                                   np.full(2,-3.1),np.full(2,294.),np.full(2,298.),
                                   self.c,self.d,**kwargs)
    def test_disabled_native_exact(self):
        orig=self.c.copy()
        self.assertIs(self.invoke(),self.actor.result)
        np.testing.assert_array_equal(orig,self.c)
        self.assertEqual(self.d[0],1)
    def test_shadow(self):
        g['V80_PASSIVE_AUDIT']=lambda label,data:self.audit.append(label)
        self.assertIs(self.invoke(),self.actor.result)
        self.assertEqual(self.audit,['qualified']); self.assertEqual(self.d[0],1)
    def test_commit(self):
        g['V80_PASSIVE_ENABLED']=True
        a=self.invoke(); self.assertTrue(all((x==0.).all() for x in a))
        np.testing.assert_array_equal(self.c,[-1.,1.,1.,-1.,-1.])
        self.assertEqual(self.d[0],0)
    def test_guard(self):
        g['V80_PASSIVE_ENABLED']=True; self.actor.hot[1,0,0,0]=.01
        self.assertIs(self.invoke(),self.actor.result)
        self.assertIn('v80_passive_native_guard_reject',self.actor.logs)
    def test_uncertainty(self):
        g['V80_PASSIVE_ENABLED']=True; self.actor.response.sigma[:]=.8
        self.assertIs(self.invoke(),self.actor.result)
        self.assertIn('v80_passive_coast_envelope_reject',self.actor.logs)
    def test_emergency(self):
        g['V80_PASSIVE_ENABLED']=True; self.actor.emergency=True
        self.assertIs(self.invoke(),self.actor.result)
        self.assertIn('v80_passive_native_emergency',self.actor.logs)
    def test_veto(self):
        g['V80_PASSIVE_ENABLED']=True; self.actor._v73_planner_blocked=True
        self.assertIs(self.invoke(),self.actor.result)
        self.assertIn('v80_passive_context_veto',self.actor.logs)
    def test_gain(self):
        g['V80_PASSIVE_ENABLED']=True; self.actor.scores[1]=.00999
        self.assertIs(self.invoke(),self.actor.result)
        self.assertIn('v80_passive_gain_reject',self.actor.logs)
if __name__=='__main__':unittest.main()
