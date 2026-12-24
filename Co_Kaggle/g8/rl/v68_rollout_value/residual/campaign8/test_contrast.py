"""Mechanism tests only; synthetic fixtures are not empirical HVAC evidence."""
from copy import deepcopy
from pathlib import Path
import tempfile,json,unittest
import numpy as np
from contrast_model import (HERE,OBSD,SPECS,case_weights,actual,transformations,basis,fit,prediction,
    historical_prior,load_prior,native_scale,error,support_bank,support)
from panel import read_pairs
from train_contrast import Trainer,learn_guard,material,strict_safe,choose
from evaluate_contrast import rank,report,accept
sys_path=HERE.parent/'campaign6'
# Reuse fixture generator from the already-tested causal schema, not its empirical data.
import sys
sys.path.insert(0,str(sys_path))
from test_value import row as feature_row
from dense_value import encode

def paired(i,j=0):
    a=feature_row(i,False);b=feature_row(i,True)
    # Genuine shared context, controlled action variation.
    rnd=np.random.default_rng(98+i*10+j)
    x=encode(a);z=encode(b);z[OBSD:]+=rnd.normal(0,.1,len(z)-OBSD)
    y=np.array([.001*(i%3-1),.002*(i%4-2),.0002*(j-1)])
    nraw=float((i+j)%3-1)*.001
    safety=dict(n=10,occupied_room_steps=20,cold_room_steps=0,hot_room_steps=0,worst_cold_K=0.,worst_hot_K=0.)
    d=np.r_[y,0.,0.,0.,0.];base=np.array([1.,1.,.1,10.,20.,0.,0.])
    receipt=dict(outcome_10=dict(n=10,incumbent=base.tolist(),challenger=(base+d).tolist(),delta=d.tolist(),relative_to_incumbent_total=2.1),
                 safety={r:{'full':dict(safety)} for r in ('incumbent','challenger')})
    return dict(case='c'+str(i),state_id='s'+str(i),split='train',layout='l'+str(i%4),weather='w'+str(i%3)+'_1',
                tick=i,ahu='1',incumbent_index=0,candidate_index=j+1,xa=x,xb=z,na=0.,nb=nraw,y=y,den=2.1,receipt=receipt)

class TestContrast(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rr=[paired(i,j) for i in range(12) for j in range(2)];cls.prior=load_prior();cls.geom=transformations(cls.rr)
    def test_pair_weights_equal_state_case(self):
        r=[dict(case='x',state_id='a'),dict(case='x',state_id='a'),dict(case='x',state_id='b'),dict(case='y',state_id='c')]
        np.testing.assert_allclose(case_weights(r),[.125,.125,.25,.5])
    def test_swapping_zero_and_transitive_potential(self):
        r=self.rr[3];a=r['xa'][None,:];b=r['xb'][None,:];c=a.copy();c[:,OBSD:]+=3.
        for typ in (False,True):
            x=basis(a,b,[0.],[.1],self.geom,typ)
            np.testing.assert_allclose(x,-basis(b,a,[.1],[0.],self.geom,typ),atol=1e-14)
            np.testing.assert_array_equal(basis(a,a,[0.],[0.],self.geom,typ),0.)
            np.testing.assert_allclose(x+basis(b,c,[.1],[.2],self.geom,typ),basis(a,c,[0.],[.2],self.geom,typ),atol=1e-14)
        for spec in (('direct','context',1.),('residual','context',1.)):
            m=fit(self.rr,self.geom,self.prior,spec);q=prediction([r],m,self.prior)
            swap=dict(r,xa=r['xb'],xb=r['xa'],na=r['nb'],nb=r['na'])
            np.testing.assert_allclose(q,-prediction([swap],m,self.prior),atol=1e-13)
    def test_no_blind_fit_even_unsupervised(self):
        rr=deepcopy(self.rr);rr[0]['split']='holdout'
        for f in (transformations,native_scale,support_bank):
            with self.assertRaises(ValueError):f(rr)
        with self.assertRaises(ValueError):fit(rr,self.geom,self.prior,SPECS[0])
    def test_changed_observation_rejected(self):
        r=self.rr[0];b=r['xb'].copy();b[0]+=1.
        with self.assertRaises(ValueError):basis(r['xa'][None,:],b[None,:],[0],[0],self.geom)
    def test_fitting_unaffected_by_measured_denominator_or_identity_values(self):
        rr=[dict(r,den=r['den']*1000.) for r in self.rr]
        t=fit(rr,transformations(rr),self.prior,SPECS[0]);m=fit(self.rr,self.geom,self.prior,SPECS[0])
        np.testing.assert_array_equal(t['coefficients'],m['coefficients'])
        r=self.rr[0]; z=dict(r,layout='not a building',weather='not a city',state_id='none',case='new')
        np.testing.assert_array_equal(prediction([z],m,self.prior),prediction([r],m,self.prior))
    def test_crossed_nested_sources_excluded(self):
        t=Trainer(self.rr,self.prior)
        for g,tr,va in t.splits(t.cases):
            for c in tr:
                self.assertNotEqual(t.cells[c][0],g[0]);self.assertNotEqual(t.cells[c][1],g[1])
            for gi,tr2,va2 in t.splits(tr):
                for c in tr2:
                    self.assertNotIn(t.cells[c][0],(gi[0],g[0]));self.assertNotIn(t.cells[c][1],(gi[1],g[1]))
    def test_zero_denominator_never_changes_absolute_learning(self):
        r=deepcopy(self.rr[:2]);r[0]['den']=0.
        e=error(r,actual(r),np.zeros_like(actual(r)))
        self.assertEqual(e['normalizable_pairs'],1);self.assertIsNotNone(e['normalized_total']);self.assertFalse(material(r[0]))
    def test_abstain_without_distinct_donor_layouts(self):
        r=[dict(x,layout='l') for x in self.rr[:3]]
        b=support_bank(r);self.assertIsNone(b['radius']);self.assertFalse(any(support(r,b)))
    def test_safety_and_hindsight_differ(self):
        r=deepcopy(self.rr[0]);r['y']=np.array([-.01,-.01,0.]);r['receipt']['outcome_10']['delta']=[-.01,-.01,0.,-.1,-.1,0.,0.]
        r['receipt']['safety']['challenger']['full']['worst_hot_K']=.01
        self.assertTrue(material(r));self.assertFalse(strict_safe(r));self.assertEqual(rank([r],np.array([0.]))['predicted_tie'],1)
        m=dict(selected=fit(self.rr,self.geom,self.prior,SPECS[0]),native_scale=0.,
               guard={'threshold':None},bank=support_bank(self.rr))
        q=report([r],m,self.prior);self.assertEqual(q['measured_selection']['hindsight_material_joint']['switches'],1)
        self.assertEqual(q['measured_selection']['hindsight_strict_material_joint']['switches'],0)
        self.assertEqual(q['measured_selection']['frozen_guard']['switches'],0)
    def test_nested_fit_smoke(self):
        t=Trainer(self.rr,self.prior);m,rep=t.train()
        self.assertEqual(rep['pairs'],24);self.assertEqual(len(rep['outer_folds']),12)
        self.assertTrue(m['selected']['spec'] in [list(x) for x in SPECS]);self.assertEqual(len(m['fit_cases']),12)
    def test_exact_paired_label_validator(self):
        a,b=feature_row(0),feature_row(0,True);base=[1.,1.,.1,10.,20.,0.,0.];delta=np.array([-.01,-.02,0.,-.1,-.2,0.,0.])
        for z,r in ((a,base),(b,np.array(base)+delta)):
            z['incumbent_index']=0;z['total_10']=list(r[:3]);z['immediate']=list(r[:3]);z['tail_10']=[0.]*3
        safe=dict(n=10,occupied_room_steps=20,cold_room_steps=0,hot_room_steps=0,worst_cold_K=0.,worst_hot_K=0.)
        x=dict(case=a['case'],layout=a['layout'],weather=a['weather'],state_id=a['state_id'],candidate_index=1,
            split='train',incumbent=a,challenger=b,incumbent_X=encode(a).tolist(),challenger_X=encode(b).tolist(),
            adv_10=(delta[:3]/2.1).tolist(),outcome_receipt=dict(outcome_10=dict(n=10,incumbent=base,
               challenger=(np.array(base)+delta).tolist(),delta=delta.tolist(),relative_to_incumbent_total=2.1),
               safety={k:{'full':dict(safe)} for k in ('incumbent','challenger')}))
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'pairs';p.write_text(json.dumps(x)+'\n');rr=read_pairs(p,'train');self.assertEqual(len(rr),1)
            x['challenger_X'][0]+=1.;p.write_text(json.dumps(x)+'\n')
            with self.assertRaises(ValueError):read_pairs(p,'train')
if __name__=='__main__':unittest.main()
