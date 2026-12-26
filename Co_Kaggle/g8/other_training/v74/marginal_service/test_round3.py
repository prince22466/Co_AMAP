"""Structural tests on canonical notebook entrypoint. Fake scorer only for guard unit tests."""
import json,unittest,types,sys
from pathlib import Path
import numpy as np
P=Path(__file__).parent

def load():
    cells=json.loads((P/'service.ipynb').read_text())['cells']
    s=''.join(cells[1]['source']).replace('from kaggle_evaluation import smart_buildings_inference_server','')
    ns={'smart_buildings_inference_server':types.SimpleNamespace(Policy=object)}
    exec(compile(s,'service.ipynb','exec'),ns)
    return ns
M=load()
A=M['AdaptiveBuildingActor']

class Mock:
    AIR=1.5;WATER=.4;DISCHARGE=318.;base_margin=.04;sigma_mult=.5;horizon=4;min_gain_frac=.001
    instant_boiler=True;ctx_tank=350.;ctx_now=True;ctx_soon=True;tail_safe=True;adaptive_hvac=False;MAX_FLOW_M3_S=10.;AIR_RHO_CP=1.2;SAT_CANDIDATES=(287.,289.,291.)
    def __init__(self):
        self.baseline=types.SimpleNamespace(comfort=(294.,298.))
        self.areas={};self.response=types.SimpleNamespace(gain=np.array([.15,.15]),sigma=np.array([.02,.02]),memory=np.array([.6,.6]))
        self._v73_planning_intent={'urgency':np.array([.5,.5])}
        self.notes={};self.reject=None;self.calls=0
    def _v73_note(self,k,n=1):self.notes[k]=self.notes.get(k,0)+n
    def _emergency_risk(self,*a):return False,False
    def _running_limits(self):return None
    def _step_weights(self,*args):return np.ones(5),np.ones(5),np.ones(5,bool),1.,1.,1.
    def _build_candidates(self,*args):return np.zeros(0,bool),[],[],[],[],[],[],[]
    def _v74_rollout_score(self,*args):
        self.calls+=1
        n=len(args[0]);cost=np.linspace(10.,1.,n);res=np.ones((n,2));cold=np.zeros((n,2,self.horizon,2));hot=cold.copy()
        if self.reject=='cold':cold[1:,:,:,1]=.001
        if self.reject=='hot':hot[1:,:,:,0]=.001
        if self.reject=='resources':res[1:,0]=2.
        if self.reject=='gain':cost[:]=10.
        if self.reject=='invalid':cost[0]=np.inf
        return cost,res,cold,hot

def example(fault=None,pressure_only=True):
    a=Mock();a.reject=fault;u={'run':0,'supply':0,'recirc':1,'pressure':2,'zones':[{'damper':3},{'damper':4}]};a.areas[id(u)]=np.ones(2)/2.
    # Pressure headroom (native peak 2, both dampers <= .5), equivalent
    # airflow should fit legal peak 1, no reheat => no possible warmer SAT.
    c=np.array([-1.,.4,-.2,0.,-.5],np.float32);d=np.ones(1,np.int32)
    peak=np.sqrt(5.*(float(c[2])+1.));air=(1.+c[3:].astype(float))/2.*peak*a.AIR
    x=np.array([297.,297.]);lo=np.array([294.04,294.04]);hi=np.array([297.96,297.96]);idle=x+.99
    lower=(lo-idle)/a.response.gain;demand=np.clip(0.,lower,(hi-idle)/a.response.gain)
    native=(air,air*285.,np.zeros(2))
    ans=A._v74_compare_service(a,u,240. if pressure_only else 290.,x,demand,lower,lo,hi,c,d,native,slice(None))
    return ans,a,air

class Tests(unittest.TestCase):
    def test_build_entrypoint(self):self.assertTrue(issubclass(M['TransferPolicy'],object))
    def test_service_equiv_fan(self):
        ans,a,air=example()
        self.assertIsNotNone(ans);self.assertEqual(ans[-1],'equiv_pressure')
        self.assertLess(ans[2],2.)
        np.testing.assert_allclose(ans[4],air,rtol=2e-7,atol=2e-7)
        np.testing.assert_array_equal(ans[5],np.zeros(2))
        self.assertEqual(a.calls,1)
    def test_service_equiv_warmer_sat_with_more_air(self):
        ans,a,air=example(pressure_only=False)
        self.assertIsNotNone(ans);self.assertEqual(ans[-1],'equiv_warm_sat_more_air')
        self.assertTrue(np.all(ans[4]>=air-2e-7))
        self.assertGreater(ans[-2],285.)
        old=(np.full(2,297.99)+a.response.gain*air*285.)/(1.+a.response.gain*air)
        heat=np.minimum(ans[5]*a.WATER*(350.-ans[-2]),ans[4]*(a.DISCHARGE-ans[-2]))
        new=(np.full(2,297.99)+a.response.gain*(ans[4]*ans[-2]+heat))/(1.+a.response.gain*ans[4])
        np.testing.assert_allclose(old,new,rtol=0.,atol=2e-6)
    def test_cold_veto(self):self.assertIsNone(example('cold')[0])
    def test_hot_veto(self):self.assertIsNone(example('hot')[0])
    def test_resource_veto(self):self.assertIsNone(example('resources')[0])
    def test_score_veto(self):self.assertIsNone(example('gain')[0])
    def test_invalid_native_abstains(self):self.assertIsNone(example('invalid')[0])
if __name__=='__main__':unittest.main()
