import unittest,numpy as np
import train as T
from resume_expanded import WindowStore
class StreamTests(unittest.TestCase):
    def test_batch_eager_parity(self):
        g=np.random.default_rng(42);e=[]
        for n,r in [(30,3),(40,2)]:
            x=g.normal(size=(n,r,7)).astype('float32');x[3,1,1]=np.nan;t=np.repeat(np.arange(T.W-1,n-12+1),r);ix=np.tile(np.arange(r),len(t)//r);e.append(dict(full=x,base=x,Ti=t,Ri=ix,target=np.zeros((len(t),36),np.float32),risk=np.ones((len(t),12),bool)))
        for style in ('gru','snapshot','calendar'):
            mu,sd=T.norm_fit(e,style);a,*_=T.prepare(e,style,mu,sd);b=WindowStore(e,style,mu,sd);idx=g.permutation(len(a));np.testing.assert_array_equal(b.batch(idx),a[idx])
if __name__=='__main__':unittest.main()
