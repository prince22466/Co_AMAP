"""Small deterministic tests; fixtures are not empirical HVAC evidence."""
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
import numpy as np
from schema import (FEATURE_SCHEMA,GLOBAL_NAMES,BUILDING_ZONE_NAMES,FOCAL_ZONE_NAMES,CANDIDATE_NAMES)
from dense_value import (H,HEADS,EPS,FOCAL_ACTION,OBSD,encode,view,counts,summarize,weights,fit,
                         predict,values,mae,target,create_bank,support,digest)
from feature_archive import pack,load,ARRAYFILE,feature_names
from train_dense import Trainer,calibrate,putcal,learn_gate,apply_guard,good,state_pick
from evaluate_dense import rank_report,paired_report,verify_freeze

def row(i=0,alt=False):
    rnd=np.random.default_rng(i+122)
    obj=dict(FEATURE_SCHEMA,split='train',case='c'+str(i),state_id='s'+str(i),layout='layout'+str(i%4),
             weather='city'+str(i%3)+'_2',tick=i,ahu='1',role='alternative' if alt else 'native',
             candidate_index=int(alt),native_score=float(i),building_zone_count=3,focal_zone_count=2)
    g=rnd.normal(size=len(GLOBAL_NAMES));g[0]=110+i
    b=rnd.normal(size=(3,len(BUILDING_ZONE_NAMES)));b[:,BUILDING_ZONE_NAMES.index('focal_ahu')]=[1,0,1]
    z=rnd.normal(size=(2,len(FOCAL_ZONE_NAMES)));z[:,FOCAL_ACTION:]+=float(alt)
    a=rnd.normal(size=len(CANDIDATE_NAMES))+float(alt)
    obj.update(global_features=g.tolist(),building_zone_features=b.tolist(),focal_zone_features=z.tolist(),
               candidate_features=a.tolist(),immediate=[1.+i*.01,.03+i*.001,.1 if i%2 else 0.])
    for h,n in zip(H,[9,47,g[0]-1]):obj['tail_'+h]=(n*np.array(obj['immediate'])).tolist()
    return obj

def samples(n=8):
    rs=[row(i) for i in range(n)]
    return [summarize(r) for r in rs],np.stack([encode(r) for r in rs]),np.stack([target(r) for r in rs])

def pair(i=0,split='train'):
    x=np.array([[-.05,-.03,0.]]*3);y=np.array([[-.04,-.03,0.]]*3)
    safe=dict(cold_room_steps=5,hot_room_steps=6,worst_cold_K=.1,worst_hot_K=.2)
    receipt=dict(safety={r:{w:dict(safe) for w in ('full','opening_first_hour')} for r in ('incumbent','challenger')},next_opening={})
    for k,h in enumerate(H):receipt['outcome_'+h]=dict(delta=[*y[k],-.02,-.01,0,0],incumbent=[1.,1.,0.,1.,1.,5,6])
    return dict(case='p'+str(i),split=split,tick=i,ahu='1',layout='b'+str(i),weather='x_1',state_id='q'+str(i),candidate_index=0,
                supported=True,raw=x,cal=x,y=y,inc=np.ones((3,3)),den=np.full(3,2.),receipt=receipt,native_delta=.1,native=np.zeros(3))

class TestValue(unittest.TestCase):
    def test_exact_feature_contract_no_future(self):
        r=row();x=encode(r);a=deepcopy(r)
        a.update(case='different',layout='city-name',native_score=-123.,observed_sensor_next_K=[999.],
                 next_action='hidden',immediate=[777.]*3,normalizer={'end':1e5})
        self.assertTrue(np.array_equal(encode(a),x));self.assertEqual(len(x),len(feature_names()))
        b=row(0,True);self.assertFalse(np.array_equal(encode(b),x))
        np.testing.assert_array_equal(encode(b)[:OBSD],x[:OBSD])

    def test_permutation_and_schema_guard(self):
        r=row();s=deepcopy(r);s['building_zone_features']=s['building_zone_features'][::-1];s['focal_zone_features']=s['focal_zone_features'][::-1]
        np.testing.assert_allclose(encode(s),encode(r),rtol=1e-14,atol=1e-14)
        s['global_feature_names']=s['global_feature_names'][::-1]
        with self.assertRaises(ValueError):encode(s)

    def test_weights_and_aggregation(self):
        rs=[dict(case='a',tick=1),dict(case='a',tick=1),dict(case='a',tick=2),dict(case='b',tick=5)]
        np.testing.assert_allclose(weights(rs),[.125,.125,.25,.5])

    def test_masks_tail_length_zero(self):
        r,x,y=samples();y[0,2,:]=np.nan
        p=fit(r,x,y);a=predict(p,x)
        self.assertTrue(np.isfinite(a).all())
        m=mae(r,y,a);self.assertEqual(m['valid_normal_rows'],[8,8,7,8])
        x[0,0]=1;self.assertTrue(np.array_equal(predict(p,x[:1])[0,-1],np.zeros(3)))
        np.testing.assert_allclose(values(a),a[:,0:1]+a[:,1:]);self.assertEqual(counts(x)[1,1],9)

    def test_factual_comparators_identical_per_pair(self):
        r,x,y=samples();xx=np.stack([encode(row(1)),encode(row(1,True))])
        for feat,arch in [('clock','linear'),('observed','linear'),('clock','constant')]:
            p=fit(r,x,y,feat,arch,.3);v=predict(p,xx);np.testing.assert_allclose(v[0],v[1],rtol=0,atol=0)
        self.assertFalse(np.array_equal(xx[0],xx[1]))

    def test_no_blind_fit_scale_or_guard(self):
        r,x,y=samples();r[0]['split']='holdout'
        with self.assertRaises(ValueError):fit(r,x,y)
        with self.assertRaises(ValueError):calibrate([pair(1,'holdout')])
        with self.assertRaises(ValueError):learn_gate([pair(1,'holdout')],'10')

    def test_crossed_groups_and_nested_exclusions(self):
        r,x,y=samples(12);m=Trainer(r,x,y,[])
        for g,tr,va in m.splits(m.cases):
            self.assertTrue(set(tr).isdisjoint(va))
            for c in tr:
                self.assertNotEqual(g[0],m.cells[c][0]);self.assertNotEqual(g[1],m.cells[c][1])
            for gi,inner,_ in m.splits(tr):
                for c in inner:
                    self.assertNotIn(m.cells[c][0],(g[0],gi[0]));self.assertNotIn(m.cells[c][1],(g[1],gi[1]))

    def test_insufficient_layouts_or_distant_action_abstain(self):
        r,x,y=samples(6);p=fit(r,x,y)
        for t in r:t['layout']='single'
        b=create_bank(p,r,x);self.assertIsNone(b['radius']);self.assertFalse(support(p,b,x[0:1])[0]['within'])
        self.assertFalse(apply_guard([pair()],'end',dict(threshold=None))[0])

    def test_calibration_nonnegative_anchored(self):
        a,b=pair(1),pair(2);b['y']=-b['y']*3
        f=calibrate([a,b]);self.assertGreaterEqual(float(np.min(f['scales'])),0.)
        a['raw']=np.zeros((3,3));a['native_delta']=0.
        p=putcal([a],f)[0];np.testing.assert_array_equal(p['cal'],0.);np.testing.assert_array_equal(p['native'],0.)

    def test_signed_comparison_and_room_regression(self):
        r=pair();r['receipt']['safety']['challenger']['full']['hot_room_steps']+=1
        e=paired_report([r],'end',{'threshold':None});d=e['decisions']
        self.assertEqual(d['hindsight_material_joint']['switches'],1);self.assertEqual(d['hindsight_strict_material_joint']['switches'],0)
        self.assertGreater(d['emitted_v68']['mean_normalized_regret'],0.);self.assertEqual(d['factual_raw']['mean_normalized_regret'],0.)
        self.assertFalse(good([-.00001,-.00001,0.],1.))
        self.assertTrue(good([-.00001,-.00001,0.],.001))

    def test_full_no_switch_counts_all_states_and_ties(self):
        a,b=pair(0),pair(1);b['state_id']=a['state_id'];b['candidate_index']=2
        q=rank_report([a,b],2,[0.,0.],np.asarray([-.1,-.2]))
        self.assertEqual(q['predicted_tie'],3);self.assertEqual(q['equal_state_accuracy_half_credit_ties'],.5)
        self.assertEqual(sum(state_pick([a,b],[.1,-.2],[True,True])),1)

    def test_archive_roundtrip_and_tamper(self):
        r,x,y=samples(3);y[1,2]=np.nan
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);src=d/'src';src.write_text('fixture')
            info=pack(r,x,y,src,d);rr,xx,yy,_=load(d,'train')
            self.assertEqual(rr,r);self.assertEqual(yy.tobytes(),y.tobytes());self.assertEqual(xx.tobytes(),x.tobytes())
            self.assertEqual(info['canonical_factual_sha256'],digest(src))
            with self.assertRaises(ValueError):load(d,'holdout')
            (d/ARRAYFILE).write_bytes((d/ARRAYFILE).read_bytes()+b'x')
            with self.assertRaises(ValueError):load(d,'train')

    def test_freeze_wrong_model_rejected_before_blind(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);m=d/'m';p=d/'p';m.write_text('{}')
            p.write_text(json.dumps({'phase':'holdout','frozen_model_sha256':'invalid'}))
            with self.assertRaisesRegex(ValueError,'not tied'):verify_freeze(m,p)

if __name__=='__main__':unittest.main()
