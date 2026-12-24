import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import v73_model as m


class ModelTests(unittest.TestCase):
    def data(self):
        rng = np.random.default_rng(42)
        return (rng.normal(size=(7, len(m.ROOM_FEATURES))),
                rng.normal(size=(3, len(m.AHU_FEATURES))),
                rng.normal(size=len(m.PLANT_FEATURES)),
                np.array([0, 0, 0, 1, 1, 2, 2], dtype=np.int64))

    def test_exact_zero_heads(self):
        v = m.initial_theta(5)
        self.assertEqual(v.shape, (m.PARAM_COUNT,))
        self.assertFalse(v.flags.writeable)
        self.assertTrue(np.all(v[m.HEAD_MASK] == 0))
        self.assertGreater(np.linalg.norm(v[~m.HEAD_MASK]), 0)
        for q in m.forward(v, *self.data()).values():
            self.assertTrue(np.all(q == 0))

    def test_permutation_equivariance(self):
        R,A,P,ix=self.data()
        rng=np.random.default_rng(3);v=rng.normal(size=m.PARAM_COUNT)
        p=m.forward(v,R,A,P,ix)
        # Permute both room and AHU order, keeping only physical mapping.
        rooms=np.array([5,2,1,6,0,4,3]); ahus=np.array([2,0,1]); inv=np.argsort(ahus)
        q=m.forward(v,R[rooms],A[ahus],P,inv[ix[rooms]])
        np.testing.assert_allclose(q['room'],p['room'][rooms],atol=2e-15,rtol=0)
        np.testing.assert_allclose(q['ahu'],p['ahu'][ahus],atol=2e-15,rtol=0)
        np.testing.assert_allclose(q['plant'],p['plant'],atol=2e-15,rtol=0)
        np.testing.assert_allclose(q['resource'],p['resource'][ahus],atol=2e-15,rtol=0)

    def test_variable_geometry_and_output_bounds(self):
        rng=np.random.default_rng(4);v=rng.normal(size=m.PARAM_COUNT)
        R=np.zeros((1,len(m.ROOM_FEATURES)));A=np.zeros((1,len(m.AHU_FEATURES)));P=np.zeros(len(m.PLANT_FEATURES))
        p=m.forward(v,R,A,P,np.array([0]));self.assertEqual(p['room'].shape,(1,2))
        self.assertEqual(p['resource'].shape,(1,len(m.RESOURCE_FEATURES)))
        self.assertTrue(all(np.isfinite(q).all() and (np.abs(q)<=1).all() for q in p.values()))
        R,A,P,ix=self.data(); self.assertEqual(m.forward(v,R,A,P,ix)['room'].shape,(7,2))

    def test_bad_contract_rejected(self):
        R,A,P,ix=self.data();v=m.initial_theta()
        for bad in [ix.astype(float),np.array([0]*len(ix)),np.array([9]*len(ix))]:
            with self.assertRaises(ValueError):m.forward(v,R,A,P,bad)
        R[0,0]=np.nan
        with self.assertRaises(ValueError):m.forward(v,R,A,P,ix)
        with self.assertRaises(ValueError):m.validate_theta(np.zeros(m.PARAM_COUNT+1))

    def test_checkpoint_roundtrip_and_tamper(self):
        h='0'*64;v=m.initial_theta(13); c=m.checkpoint(v,parent_sha256=h,provenance={'training':'not trained'})
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'p.json';p.write_text(json.dumps(c)); w=m.load_checkpoint(p,parent_sha256=h)
            np.testing.assert_array_equal(v,w)
            c['theta'][0]+=1.; p.write_text(json.dumps(c))
            with self.assertRaises(ValueError):m.load_checkpoint(p,parent_sha256=h)
        with self.assertRaises(ValueError):m.load_checkpoint(m.checkpoint(v,parent_sha256=h),parent_sha256='1'*64)

    def test_zero_and_vacancy_target_identity(self):
        lo=np.array([294.04,290.5,294.08],dtype=np.float32)
        hi=np.array([296.96,300.5,296.92],dtype=np.float32)
        active=np.array([True,False,True]); out=m.bounded_targets(lo,hi,np.zeros((3,2)),294.,297.,active)
        self.assertEqual(out[0].tobytes(),lo.tobytes()); self.assertEqual(out[1].tobytes(),hi.tobytes())
        d=np.array([[1.,-1.],[1.,-1.],[-1.,1.]])
        a,b=m.bounded_targets(lo,hi,d,294.,297.,active)
        self.assertEqual(a[0],np.float32(295.5));self.assertEqual(b[0],np.float32(295.5))
        self.assertEqual(a[1].tobytes(),lo[1].tobytes());self.assertEqual(b[1].tobytes(),hi[1].tobytes())
        self.assertEqual(a[2],lo[2]);self.assertEqual(b[2],hi[2]) # no relaxation by default
        a,b=m.bounded_targets(lo,hi,d,294.,297.,active,allow_relaxation=True)
        self.assertEqual(a[2],294.);self.assertEqual(b[2],297.)
        self.assertTrue(np.all(a<=b))

    def test_preopening_tightening_only(self):
        lo=np.array([291.,295.,300.]);hi=np.array([299.,296.,301.]);d=np.array([[1.,-1.],[1.,-1.],[1.,-1.]])
        a,b=m.bounded_targets(lo,hi,d,294.,297.,np.ones(3,bool),preopening=True)
        np.testing.assert_array_equal(a,[294.,295.,300.]);np.testing.assert_array_equal(b,[297.,296.,300.])
        self.assertTrue(np.all(a>=lo));self.assertTrue(np.all(b<=hi));self.assertTrue(np.all(a<=b))

    def test_resource_mask_and_native_noop(self):
        cost=np.array([3.,2.,2.2,1.9,np.inf]); feat=np.zeros((5,len(m.RESOURCE_FEATURES))); feat[2,:]=-1.;feat[3,:]=-1.;feat[4,:]=-1.
        exist=np.array([True,True,True,False,True])
        self.assertEqual(m.choose_resource_candidate(cost,feat,np.zeros(feat.shape[1]),exist,1),1)
        self.assertEqual(m.choose_resource_candidate(cost,feat,np.ones(feat.shape[1]),exist,1),2)
        self.assertEqual(m.choose_resource_candidate(cost,feat,np.ones(feat.shape[1]),np.array([True,True,False,False,True]),1),1)
        # Native selection with gain floor is not accidentally undone by no-op.
        self.assertEqual(m.choose_resource_candidate(cost,feat,np.zeros(feat.shape[1]),exist,0),0)

    def test_not_bind_other_version(self):
        class Other:
            def __init__(self): pass
        with self.assertRaises(ValueError):m.set_controller_weights(Other,m.initial_theta())

if __name__ == '__main__':
    unittest.main()
