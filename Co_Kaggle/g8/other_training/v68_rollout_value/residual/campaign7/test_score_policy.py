"""Mechanism tests only; synthetic inputs do not establish controller performance."""
import json, tempfile, unittest
from pathlib import Path
import numpy as np
from score_policy import (HERE,DIRS,RADII,digest,project,get_native,corrected,native_adjust,choose,disagreement)
from optimize_policy import (METRICS,SAFETY_FIELDS,SAFETY_WINDOWS,manifest_cases,phase_metadata,feasible_descent,
    policy_set,fit_gradient,line_design,line_select,qualifies,validate_receipt)
C6=HERE.parent/'campaign6'
def native_menu(case='c1',i=0):
    return dict(case=case,split='train',tick=i,ahu='1',candidate_indices=[0,1,2],costs=[1.,1.001,2.],
            phi=[[0.,0.],[-.5,-.5],[.5,.5]],native_index=0,min_gain_frac=.002,command_aliases=['a','b','c'])
def policy(which):
    ids=manifest_cases(which);axes=HERE/'frozen'/'axes.json'
    if which=='gradient':return policy_set(which,axes,.1,ids,lambda c,i:[('zero',[0,0]),*[(f'd{g}_{s}',sign*DIRS[g]) for g in range(2) for s,sign in [('minus',-1),('plus',1)]]])
    return policy_set(which,axes,.1,ids,lambda c,i:[('zero',[0,0]),('half',[.5,0]),('one',[1.,0.])])
def rec(pol,case,change,shas=None):
    rows=[]
    for i,aa in enumerate(pol['cases'][case]):
        name=aa['proposal_id'];v=np.array(change.get(name,[0.,0.,0.]))
        delta=np.r_[v,0.,0.,0.,0.];base=[1.,1.,0.,4.,5.,1,1]
        z={k:dict(n=20,occupied_room_steps=20,cold_room_steps=1,hot_room_steps=1,worst_cold_K=.5,worst_hot_K=.4) for k in SAFETY_WINDOWS}
        rows.append(dict(**aa,emitted_diff_window=0 if name=='zero' else 1,emitted_diff_after_window=0,
                 hook_switches=0 if name=='zero' else 1,window_actions_sha256=(shas or {}).get(name,('%064x'%i)),
                 outcome_end=dict(delta=delta.tolist(),incumbent=base,challenger=(base+delta).tolist(),relative_to_incumbent_total=2.),
                 safety=dict(incumbent=z,challenger=json.loads(json.dumps(z))),opening_tick=80))
    return dict(case=case,scenario=phase_metadata(pol['phase'])[case]['scenario'],phase=pol['phase'],
          axes_sha256=pol['axes_sha256'],policy_set_sha256='sig',window_start_tick=20,window_steps=24,
          full_end_tick=100,zero_nochange_ticks=80,rows=rows)
class PolicyTest(unittest.TestCase):
    def test_only_dev_source_pinned(self):
        m=json.loads((HERE/'frozen'/'axes.json').read_text());self.assertEqual(m['data_sha256'],json.loads((C6/'data/train/factual_features_manifest.json').read_text())['archive_sha256'])
        self.assertEqual(m['feature_implementation_sha256'],digest(HERE/'score_policy.py'))
        self.assertEqual(m['factual_rows'],8655);self.assertEqual(m['input_columns'],243)
        with np.load(C6/'data/train/factual_features_float64.npz',allow_pickle=False) as f:x=f['X'][:3]
        p=project(x,m);self.assertEqual(p.shape,(3,2));self.assertTrue(np.all(np.linalg.norm(p,axis=1)<=1.000000001))
    def test_native_tie_and_gain(self):
        self.assertEqual(get_native([0,5,4],[1.,.996,.996],.002),4)
        self.assertEqual(get_native([0,1],[1.,.999],.002),0)
        self.assertEqual(get_native([0,1],[1.,.997],.002),1)
    def test_zero_skips_feature_extraction(self):
        rows=[dict(incumbent_index=0,candidate_index=i,native_score=s) for i,s in enumerate([1.,2.])]
        self.assertEqual(choose(rows,[0,0],{},dict(menu_radius=.1),.002)[0],0)
        a=np.array([1.,np.inf]);self.assertIs(native_adjust(a,None,None,{'beta':[0.,0.]}),a)
        self.assertIs(native_adjust(a,None,None,{'beta':[1.,0.],'menu_radius':.1},True),a)
    def test_radius_native_units_reference_and_duplicate_spread(self):
        c=np.array([1.,1.01,2.]);z=np.array([[0,0],[-.6,0],[.5,.4]]);q=corrected([0,1,2],c,z,[1,0],.1)
        self.assertLess(q[1],c[1]);self.assertEqual(q[0],c[0]);self.assertTrue(np.allclose(corrected([0,1,2],3*c,z,[1,0],.1),3*q))
        with self.assertRaises(ValueError):corrected([0,1,2],c,z,[1,1],.1)
        with self.assertRaises(ValueError):corrected([0,1,2],c,z,[1,0],.2)
    def test_alias_and_outcome_proof_census(self):
        cases=list('abcd');rr=[native_menu(c,i) for c in cases for i in range(3)]
        for r in rr:r['command_aliases']=['same']*3
        d=disagreement(rr,cases);self.assertIsNone(d['menu_radius'])
        rr[0]['reward']=1
        with self.assertRaises(ValueError):disagreement(rr,cases)
    def test_constrained_descent(self):
        g=np.zeros((len(METRICS),2));g[0]=[1,.1];g[1]=[1,-.1]
        x,reason=feasible_descent(g);self.assertLess((g@x)[0],0);self.assertLess((g@x)[1],0)
        g[2]=[-1,0];x,reason=feasible_descent(g);self.assertIsNone(x)
    def test_no_result_on_unidentified_direction(self):
        p=policy('gradient');rr=[rec(p,c,{f'd{j}_{k}':v for j in range(2) for k,v in [('plus',[-.02,-.01,0]),('minus',[.02,.01,0])]},shas={k:'f'*64 for k in ('d0_plus','d0_minus','d1_plus','d1_minus')}) for c in p['cases']]
        self.assertIsNone(fit_gradient(p,'sig',rr)['beta'])
    def test_objective_from_measured_feedback_and_zero_control(self):
        p=policy('gradient');rr=[rec(p,c,{f'd{j}_{k}':v for j in range(2) for k,v in [('plus',[-.02,-.01,0]),('minus',[.02,.01,0])]}) for c in p['cases']]
        result=fit_gradient(p,'sig',rr);self.assertIsNotNone(result['beta']);self.assertLess(result['projected_change'][0],0)
        rr[0]['zero_nochange_ticks']-=1
        with self.assertRaises(ValueError):fit_gradient(p,'sig',rr)
    def test_gradient_no_material_headroom_stops_before_line_search(self):
        p=policy('gradient');rr=[rec(p,c,{f'd{j}_{k}':v for j in range(2) for k,v in
            [('plus',[-.00001,-.00001,0]),('minus',[.00001,.00001,0])]}) for c in p['cases']]
        self.assertIsNone(fit_gradient(p,'sig',rr)['beta'])
        rr[0]['rows'][0]['opening_tick']=None
        self.assertIn('unsupported',fit_gradient(p,'sig',rr)['reason'])

    def test_validation_requires_two_distinct_material_safe_layouts(self):
        p=policy('line');rr=[rec(p,c,{'half':[-.01,-.02,0],'one':[-.04,-.01,0]}) for c in p['cases']]
        self.assertEqual(line_select(p,'sig',rr)['arm'],'one')
        for q in rr[0]['rows'][1:]:q['safety']['challenger']['opening_first_hour']['worst_hot_K']+=.0002
        self.assertIsNone(line_select(p,'sig',rr)['beta'])
        with self.assertRaises(ValueError):line_select(p,'sig',[rr[0],rr[0]])
    def test_wrong_scenario_heldout_and_policy_hash_rejected(self):
        p=policy('gradient');c=manifest_cases('gradient')[0];r=rec(p,c,{})
        with self.assertRaises(ValueError):validate_receipt(r,p,'not-sig',c)
        r['scenario']='hidden_case/blind'
        with self.assertRaises(ValueError):validate_receipt(r,p,'sig',c)
if __name__=='__main__':unittest.main()
