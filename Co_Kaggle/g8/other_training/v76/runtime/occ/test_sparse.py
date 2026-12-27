"""Small numerically diverse signed-event cases and composite entry-point checks."""
import time, unittest
import numpy as np
from patch_sparse import patch_source
from test_transition import t,trans,m2
m3=t.load(patch_source(trans(t.patch_source(t.src))),'v76_compact_occ')
class CompactTests(unittest.TestCase):
 def test_varied_conditions(self):
    rng=np.random.default_rng(128);cases=0
    for R,Q,N in [(16,73,520),(20,61,610),(48,101,2208),(40,49,940)]:
        def gaussian(scale,mu):
            x=(np.arange(Q)-mu[:,None])/scale
            return np.exp(-.5*x*x)
        caseset=[rng.random((R,Q)),gaussian(2.4,rng.uniform(Q*.3,Q*.7,R)),gaussian(.31,rng.uniform(Q*.3,Q*.7,R))]
        sparse=np.zeros((R,Q));k=np.minimum(Q-3,(np.arange(R)*7)%Q)
        for j in (0,2):sparse[np.arange(R),k+j]=rng.uniform(.1,.9,R)
        caseset += [sparse, np.roll(sparse,1,1)]
        for a in caseset:
            x=m2.fast_condition(a,N);y=m3.fast_condition(a,N)
            self.assertEqual(x is None,y is None)
            if x is not None:
                np.testing.assert_array_equal(x>0,y>0)
                np.testing.assert_allclose(x,y,rtol=3e-11,atol=2e-13)
                np.testing.assert_allclose((y@np.arange(Q)).sum(),N,rtol=1e-8,atol=1e-8)
            cases+=1
    print('compact conditioning cases:',cases)
 def test_rare_and_impossible_fallback(self):
    R,Q,N=20,64,620
    a=np.zeros((R,Q));a[:,30]=.8;a[:,32]=.2
    for n in (N-1,N,N+1,1140):
        x=m2.fast_condition(a,n);y=m3.fast_condition(a,n)
        self.assertEqual(x is None,y is None)
        if x is not None:np.testing.assert_allclose(x,y,rtol=1e-12,atol=1e-13)
    # First attempt underflows at the far shoulder; the original tilted
    # fallback must still recover its feasible aggregate-conditioned mass.
    b=np.full((R,Q),1e-180);b[:,0]=1.
    self.assertIsNone(m3._v76_compact_signed_dp(b,N))
    x=m2.fast_condition(b,N);y=m3.fast_condition(b,N)
    self.assertEqual(x is None,y is None)
    if x is not None:np.testing.assert_allclose(x,y,rtol=1e-11,atol=1e-13)
 def test_composite(self):
    rng=np.random.default_rng(7)
    for R,A,B in ((16,44,45),(32,34,32),(52,51,52),(54,1,32),(52,51,1)):
        q=t.old.initial_dist(R,A);ct=rng.normal(size=(R,13)).astype(np.float32)
        model=t.old.V72_ARTIFACT['base_filter']['transition_model'];like=rng.random((R,A+B+1))
        times=[]
        for m in (t.old,t.new,m2,m3):
            s=time.perf_counter();v=m.v72_trajectory_capture_transition(q,A,B,ct,model,like);times.append(round(1000*(time.perf_counter()-s),2))
            if m is t.old:ref=v
            else:
                self.assertEqual(v[1],ref[1])
                for i in [0,2]:
                    if v[i] is None: self.assertIsNone(ref[i]);continue
                    np.testing.assert_array_equal(v[i]>0,ref[i]>0)
                    np.testing.assert_allclose(v[i],ref[i],rtol=3e-11,atol=2e-13)
        print(f'{R} rooms {A}->{B}, milliseconds, old, band, triangular+band, compact+prior:',times,flush=True)
if __name__=='__main__':unittest.main(verbosity=2)
