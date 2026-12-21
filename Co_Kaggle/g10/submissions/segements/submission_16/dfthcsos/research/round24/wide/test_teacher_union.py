import unittest
import numpy as np
from union_retract import retraction
from lcu_rotate import best_angle, objective2, rotate
from quantized_pursuit import PairBasis
from teacher_union import feature_pivots, global_projection_floor, group_pairing, group_pair_triplet, teacher_warm_fit


class TestUnion(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(71863)

    def test_exact_pivot_increment(self):
        f=self.rng.normal(size=(12,7))
        tt=self.rng.normal(size=(7,7)); t=tt+tt.T
        selected,gain,q=feature_pivots(f,t,5)
        prev=0.
        for k in range(1,len(selected)+1):
            z=q[:,:k]
            assert np.allclose(z.T@z,np.eye(k),atol=2e-14)
            new=np.linalg.norm(z.T@t@z)**2
            assert np.isclose(new-prev,gain[k-1],atol=2e-13)
            prev=new

    def test_retraction_gradient(self):
        pair=PairBasis(4)
        u=self.rng.normal(size=(6,4))
        w=self.rng.normal(size=(6,3))
        rr=self.rng.normal(size=(10,10)); t=rr+rr.T
        p,fg=retraction(u,w,pair,t)
        ds=self.rng.normal(size=p.shape)
        v,j=fg(p); h=1e-6
        numeric=(fg(p+h*ds)[0]-fg(p-h*ds)[0])/(2*h)
        assert np.isclose(numeric,j@ds,atol=2e-6,rtol=3e-8)

    def test_pairing_partition(self):
        x=self.rng.normal(size=(9,3,7))
        for mode in ["ordered","affinity","random"]:
            got=group_pairing(x,4,mode,5431)
            assert sorted(map(len,got))==[1,2,2,2,2]
            assert sorted(sum(got,[]))==list(range(9))

    def test_variable_group_partition(self):
        x=self.rng.normal(size=(11,3,7))
        got=group_pair_triplet(x,4)
        assert sorted(map(len,got))==[2,3,3,3]
        assert sorted(sum(got,[]))==list(range(11))

    def test_plane_search_and_offset_invariance(self):
        u=self.rng.normal(size=(10,2))
        a,b=u.T
        t=np.linspace(0,np.pi/2,1201)
        assert objective2(a,b,best_angle(a,b))<=min(objective2(a,b,v) for v in t)+1.e-10
        w=self.rng.normal(size=(2,7,5));offset=self.rng.normal(size=(2,5))
        wn,on,trail=rotate(w,offset,2,798)
        np.testing.assert_allclose(w@w.transpose(0,2,1),wn@wn.transpose(0,2,1),atol=2e-13)
        np.testing.assert_allclose((w@offset[...,None]),(wn@on[...,None]),atol=2e-13)
        np.testing.assert_allclose(np.sum(offset**2),np.sum(on**2),atol=2e-13)
        assert trail[-1]['lambda_h2']<=trail[0]['lambda_h2']

    def test_span_necessary_and_warm_fit(self):
        f=self.rng.normal(size=(2,3,12))
        teacher=(self.rng.normal(size=(2,2,3))@f)
        z=teacher.reshape(4,12)
        t=z.T@z
        g=[[0],[1]]
        w,trace,z0=teacher_warm_fit(t,f,g,teacher,2,3)
        assert np.linalg.norm(t-z0.T@z0)<2e-10
        assert len(trace)==4 and trace[0]<2e-10
        assert np.linalg.norm((w.transpose(0,2,1)@f).reshape(4,12)-z0)<2e-10
        off=np.linalg.svd(f.reshape(6,12),full_matrices=True)[2][9]
        shifted=t+np.outer(off,off)
        assert np.isclose(global_projection_floor(shifted,f),1,atol=2e-11)

if __name__=="__main__":
    unittest.main()
