"""Pure deployment guard tests with no simulator truth; actual notebook replay separate."""
import ast,math,unittest,numpy as np
from pathlib import Path
import json
HERE=Path(__file__).resolve().parent
def namespace():
    p=ast.parse((HERE/'vacancy_overlay.py').read_text())
    f=[n for n in p.body if isinstance(n,ast.FunctionDef)]
    # Read the original V73 validator from the hash-pinned parent.
    from build_notebook import sha,PARENT
    parent=HERE/'submission-nb - Version 73.ipynb';assert sha(parent)==PARENT
    src=ast.parse(''.join(json.loads(parent.read_text())['cells'][1]['source']))
    f.extend(n for n in src.body if isinstance(n,ast.FunctionDef) and n.name=='_v73_validate_count_distribution')
    ns={'np':np,'math':math};exec(compile(ast.Module(body=f,type_ignores=[]),'<pure>', 'exec'),ns)
    return ns
ns=namespace()
coast=ns['v74_coast_support'];prob=ns['v74_probability_support'];project=ns['v74_projection']
class TestVacancy(unittest.TestCase):
    def test_hot_cold_and_sigma(self):
        q=coast([295]*4,[295]*4,[294.9,293.9,300.1,295],[.5]*4,[.05]*3+[1.],294.,300.,4)
        np.testing.assert_array_equal(q,[True,False,False,False])
    def test_next_coasting_bound(self):
        np.testing.assert_array_equal(coast([295,299],[295,299],[294.2,299.8],[.8,.8],[.05,.05],294,300,2),[False,False])
    def test_no_guarantee_on_missing(self):
        for k in (np.nan,np.inf,-np.inf):
            self.assertFalse(coast([295],[295],[k],[.5],[.05],294,300,1)[0])
        self.assertFalse(coast([295],[295],[295],[-.1],[.05],294,300,1)[0])
        self.assertFalse(coast([295],[295],[295],[.5],[-.1],294,300,1)[0])
        self.assertFalse(coast([295],[295],[295],[.5],[.05],300,294,1)[0])
    def test_room_local(self):
        np.testing.assert_array_equal(coast([295,np.nan],[295,295],[295,295],[.5,.5],[.05,.05],294,300,2),[True,False])
    def test_only_subset_admits(self):
        np.testing.assert_array_equal(project([1,0,1,1],[1,1,0,1],[1,1,1,0],[1,1,1,1]),[1,0,0,0])
        np.testing.assert_array_equal(project([1,1],[1,1],[1,1],[1,0]),[1,0])
    def pred(self):
        return dict(supported=True,vacancy_now=[.98,.02],vacancy_action=[.97,.03],
            count_prediction=dict(supported=True,observed_slot=11,current=dict(supported=True,
            count_values=[0,1],distribution=[[.98,.02],[.02,.98]],observed_aggregate=1,
            interval_minutes=[-5,0])))
    def test_probability_all_corroborating(self):
        p=self.pred()
        np.testing.assert_array_equal(prob(p,1,12,2,.95),[1,0])
        p['vacancy_action']=[.72,.03]
        np.testing.assert_array_equal(prob(p,1,12,2,.95),[0,0])
    def test_counterfactual_time_and_aggregate(self):
        p=self.pred()
        self.assertFalse(prob(p,1,13,2,.95).any())
        self.assertFalse(prob(p,2,12,2,.95).any())
        p['count_prediction']['current']['distribution']=[[.98,.02],[.98,.02]]
        self.assertFalse(prob(p,1,12,2,.95).any())
    def test_malformed_contract(self):
        for p in (None,{},self.pred()):
            if p==self.pred():p['vacancy_now']=[np.nan,.02]
            self.assertFalse(prob(p,1,12,2,.95).any())
        self.assertFalse(prob(self.pred(),1,12,2,None).any())
    def test_unlearned_threshold_disallows(self):
        self.assertFalse(prob(self.pred(),1,12,2,None).any())
        self.assertFalse(prob(self.pred(),1,12,2,1.001).any())
    def test_threshold_strictness(self):
        self.assertFalse(prob(self.pred(),1,12,2,float(np.nextafter(.97,1.)))[0])
        self.assertTrue(prob(self.pred(),1,12,2,.97)[0])
if __name__=='__main__':unittest.main(verbosity=2)
