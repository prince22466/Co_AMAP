"""Small deterministic tests: causal lag, selection, bounded support and no false vacancy."""
import pathlib,unittest,types,numpy as np
P=pathlib.Path(__file__).with_name('feedback.py')
s=P.read_text().split('\nclass AdaptiveBuildingActor(AdaptiveBuildingActor):')[0]
ns={'np':np};exec(compile(s,str(P),'exec'),ns)
F=ns['V79Feedback']
def q(f,key=0):
    return {'key':key,'pred':np.array([[296.,296.],[296.,296.],[296.,296.]]),
            'valid':np.ones((3,2),bool),'outdoor':np.array([300.,300.]),'people':2,
            'signatures':[(1,b'a'),(1,b'b')],'groups':[slice(0,1),slice(1,2)]}
class Baseline:
    ahus=[{'supply':0,'pressure':1,'recirc':2,'run':0,'zones':[{'damper':3,'valve':4}]},
          {'supply':5,'pressure':6,'recirc':7,'run':1,'zones':[{'damper':8,'valve':9}]}]
action={'continuous_action':np.zeros(10,np.float32),'discrete_action':np.ones(2,np.int32)}
class Tests(unittest.TestCase):
    def begin(self,f,key,temp=(296.2,295.8),people=2,service=True):
        f.begin(key,np.array(temp),np.array([300.,300.]),people,service)
    def test_exact_lag_and_held_horizons(self):
        f=F(2);self.begin(f,0);f.queue=[q(f,0)]
        self.begin(f,1);self.assertEqual(f.observed,0)
        self.begin(f,2);self.assertEqual(f.observed,2)
        self.begin(f,3);self.assertEqual(f.observed,4)
        self.begin(f,4);self.assertEqual(f.observed,6)
        self.assertFalse(f.queue)
    def test_changed_AHU_invalidates_only_future_horizons(self):
        f=F(2);self.begin(f,0);r=q(f);r['signatures']=F.signatures(Baseline,action);f.staged=r
        f.confirm(Baseline,action);self.begin(f,1)
        a={**action,'continuous_action':action['continuous_action'].copy()};a['continuous_action'][3]=.1
        f.confirm(Baseline,a)
        self.assertTrue(f.queue[0]['valid'][0].all())
        self.assertFalse(f.queue[0]['valid'][1:,0].any())
        self.assertTrue(f.queue[0]['valid'][1:,1].all())
        self.begin(f,2);self.assertEqual(f.observed,2)
        self.begin(f,3);self.assertEqual(f.observed,3)
    def test_stage_rejects_mismatched_executed_command(self):
        f=F(2);self.begin(f,0);r=q(f);r['signatures']=F.signatures(Baseline,action);f.staged=r
        a={**action,'continuous_action':action['continuous_action'].copy()};a['continuous_action'][0]=.1
        f.confirm(Baseline,a);self.assertFalse(f.queue[0]['valid'][:,0].any());self.assertTrue(f.queue[0]['valid'][:,1].all())
    def test_gap_resets(self):
        f=F(2);self.begin(f,0);f.queue=[q(f)];self.begin(f,2);self.assertEqual(f.observed,0);self.assertFalse(f.queue)
    def test_service_inactive_clears(self):
        f=F(2);self.begin(f,0);f.queue=[q(f)];self.begin(f,1,service=False);self.assertFalse(f.queue);self.assertFalse(f.service)
    def test_headcount_changes_invalidate_multistep(self):
        f=F(2);self.begin(f,0);f.queue=[q(f)];self.begin(f,1);self.begin(f,2,people=3);self.assertEqual(f.observed,2);self.begin(f,3,people=3);self.assertEqual(f.observed,2)
    def test_min_evidence_and_signed_margins(self):
        f=F(2);f.residual[0,:11]=[.3,-.25];f._refresh(0);self.assertEqual(float(f.hot[0].sum()),0.)
        f.residual[0,11]=[.3,-.25];f._refresh(0)
        cold,hot=f.margins(0,3.,slice(None));np.testing.assert_allclose(cold,[0,.25]);np.testing.assert_allclose(hot,[.3,0])
        f.residual[0,:12]=[3,-3];f._refresh(0);cold,hot=f.margins(0,3.,slice(None));np.testing.assert_allclose(cold,[0,.75]);np.testing.assert_allclose(hot,[.75,0])
    def test_tighten_never_relaxes_or_changes_vacancy(self):
        f=F(2);f.service=True;f.hot[0]=[.2,.3];f.cold[0]=[.1,.2]
        a=types.SimpleNamespace(baseline=types.SimpleNamespace(_v73_complete_mapping=True),_v79_feedback=f,_v73_planner_blocked=False,_dayrx_failed=False)
        lo=np.array([294.04,290.5]);hi=np.array([296.96,300.5]);x=np.array([296.,297.])
        l,h=ns['_v79_tune_bands'](a,lo,hi,x,294.,297.)
        np.testing.assert_allclose(l,[294.1,290.5]);np.testing.assert_allclose(h,[296.8,300.5])
        l,h=ns['_v79_tune_bands'](a,lo,hi,np.array([293.,297.]),294.,297.)
        np.testing.assert_array_equal(l,lo);np.testing.assert_array_equal(h,hi)
    def test_cold_residual_does_not_create_heat_demand(self):
        f=F(2);f.service=True;f.cold[0]=[.7,.7]
        a=types.SimpleNamespace(baseline=types.SimpleNamespace(_v73_complete_mapping=True),
            _v79_feedback=f,_v73_planner_blocked=False,_dayrx_failed=False)
        lo=np.array([294.04,294.04]);hi=np.array([296.96,296.96]);idle=np.array([294.1,296.8])
        l,h=ns['_v79_tune_bands'](a,lo,hi,idle,294.,297.)
        self.assertTrue(np.all(l<=idle))
        self.assertTrue(np.all(l>=lo))
        self.assertTrue(a._v79_cooling_eligible)
    def test_native_mapping_and_safety_gate(self):
        f=F(2);f.service=True;f.hot[0]=[.3,.3]
        b=types.SimpleNamespace(_v73_complete_mapping=False)
        a=types.SimpleNamespace(baseline=b,_v79_feedback=f,_v73_planner_blocked=False,_dayrx_failed=False)
        lo=np.array([294.04,294.04]);hi=np.array([296.96,296.96]);idle=np.array([296.8,296.8])
        np.testing.assert_array_equal(ns['_v79_tune_bands'](a,lo,hi,idle,294.,297.)[1],hi)
        b._v73_complete_mapping=True;a._v73_planner_blocked=True
        np.testing.assert_array_equal(ns['_v79_tune_bands'](a,lo,hi,idle,294.,297.)[1],hi)
    def test_dry_coil_heating_not_admitted(self):
        f=F(2);self.begin(f,0)
        a=types.SimpleNamespace(response=types.SimpleNamespace(gain=np.ones(2),memory=np.array([.5,.5])),
            _advance=lambda x,free,gain,mem,air,intercept: ((free+gain*intercept)/(1.+gain*air),free))
        f.stage(a,Baseline,np.array([296.,296.]),np.array([296.,296.]),np.ones(2),np.array([300.,290.]),
            np.zeros(2),np.array([300.,300.]),2,action['continuous_action'],action['discrete_action'])
        self.assertFalse(f.staged['valid'][:,0].any())
        self.assertTrue(f.staged['valid'][:,1].all())
    def test_incremental_risk_only_when_supported(self):
        f=F(2);f.service=True;f.hot[0]=[.3,.3]
        a=types.SimpleNamespace(baseline=types.SimpleNamespace(_v73_complete_mapping=True),_v79_feedback=f,_v73_planner_blocked=False,_dayrx_failed=False,_v79_cooling_eligible=True,_v73_planning_intent={'urgency':np.array([1.,1.])})
        x=np.array([[296.9,297.2],[296.5,297.2]])
        r=ns['_v79_extra_risk'](a,x,0,slice(None),294.,297.,np.array([False,True]),1.)
        np.testing.assert_allclose(r,[.3,0.],atol=1e-8)
        self.assertEqual(ns['_v79_extra_risk'](a,x,3,slice(None),294.,297.,np.array([False,True]),1.),0.)
if __name__=='__main__':unittest.main()
