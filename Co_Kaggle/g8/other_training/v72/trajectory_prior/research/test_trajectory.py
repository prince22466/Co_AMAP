import unittest,itertools
import numpy as np
from numpy.testing import assert_allclose as eq
from factor_dp import law,tilted,map_same_total
import trajectory as M
class Trajectory(unittest.TestCase):
 def test_factor_law_exact(self):
    a=np.array([[[.4,.4,.2,.1],[.5,.3,.2,0],[.7,0.,.2,.1]]]);N=3
    q,_=law(a,N);comb=[(k,np.prod([a[0,i,x] for i,x in enumerate(k)])) for k in itertools.product(range(N+1),repeat=3) if sum(k)==N]
    z=sum(v for _,v in comb);ref=np.zeros((3,N+1))
    for k,v in comb:
      for i,c in enumerate(k):ref[i,c]+=v/z
    eq(q[0],ref);self.assertIn(tuple(map_same_total(a,N)[0]),[k for k,v in comb if v==max(x for _,x in comb)])
 def test_old_capture_parity_and_zero_tilt(self):
    # Synthetic original-factor cache with changing count support; no external data.
    a=np.array([[[.4,.4,.2],[.5,.3,.2]]]);p,_=law(a,2)
    c={'p':p,'raw_factor':a,'factor_valid':np.ones(1,bool),'head':np.array([2]),'supported':np.ones((1,2),bool)}
    er,n=M.verify_capture(c);self.assertLess(er,1e-10)
    T,R,C=c['p'].shape;t={'delta':np.zeros((T,R,C,len(M.FEATURES))),'valid':c['factor_valid']}
    a=M.prediction(c,t);b=M.prediction(c,t,np.zeros(len(M.FEATURES)))
    self.assertTrue(np.array_equal(a['p'],c['p']));self.assertTrue(np.array_equal(a['p'],b['p']));eq(a['map'].sum(1),c['head'])
 def toy(self,T=1020,C=4):
    R=3;idx=np.arange(T)+72;slot=idx%288;day=(idx//288)%7
    h=(slot>=100)&(slot<180);p=np.zeros((T,R,C));p[...,0]=1
    room=(idx//288)%R
    p[np.arange(T)[h],room[h],0]=0;p[np.arange(T)[h],room[h],1]=1
    e={'slots':slot,'weekday':day}
    c={'p':p,'head':h.astype(int),'factor_valid':np.ones(T,bool),'supported':np.ones((T,R),bool)}
    return e,c
 def test_prefix_future_and_padding(self):
    e,c=self.toy();z=M.traces(e,c)
    for t in (330,660,887):
        ee={k:v[:t] for k,v in e.items()};cc={k:v[:t] for k,v in c.items()};r=M.traces(ee,cc)
        eq(z['delta'][:t],r['delta'],atol=1e-6);eq(z['seen'][:t],r['seen'])
        for n in z['future60']:eq(z['future60'][n][:t],r['future60'][n],atol=1e-6)
    cc=dict(c,p=np.pad(c['p'],((0,0),(0,0),(0,5))));r=M.traces(e,cc);eq(z['delta'],r['delta'][:,:,:4],atol=1e-6)
    for n in z['future60']:eq(z['future60'][n],r['future60'][n][:,:,:4],atol=1e-6)
 def test_similarity_only_prefix_and_local_day(self):
    e,c=self.toy();s=np.arange(288);q=c['p'][:288];h=c['head'][:288];d=M.completed_day(s,q,h,np.ones(288,bool))
    today=(d[0].copy(),d[1].copy(),d[2].copy());at=120
    r=M.weighted_profile(today,[d],5,'traj5',ahead=12)[0]
    newer=(today[0].copy(),today[1].copy(),today[2].copy());newer[0][at:]=np.roll(newer[0][at:],1,axis=1);newer[1][at+1:]=1-newer[1][at+1:]
    rr=M.weighted_profile(newer,[d],5,'traj5',ahead=12)[0]
    eq(r[:at+1],rr[:at+1],atol=1e-6)
    # Actual output traces separately censor future queries crossing midnight.
    z=M.traces(e,c);slot,_=M.clock(e)
    for p in z['future60'].values():eq(p[slot>275],0)
 def test_room_permutation(self):
    e,c=self.toy(T=660);p=M.traces(e,c);ix=[2,0,1];cc=dict(c,p=c['p'][:,ix],supported=c['supported'][:,ix]);q=M.traces(e,cc)
    eq(p['delta'][:,ix],q['delta'],atol=1e-6)
 def test_fit_positive_signal(self):
    T,R,N=80,2,1;a=np.full((T,R,N+1),.5);y=np.broadcast_to([1,0],(T,R)).copy();d=np.zeros((T,R,N+1,len(M.FEATURES)));d[:,0,1,0]=1;d[:,1,0,0]=1
    w,f=M.fit_mode([(N,a,d,y)],'clock5');self.assertGreater(w[0],0);self.assertLess(f['objective'],f['baseline']);self.assertLessEqual(w.sum(),1.500001)
if __name__=='__main__':unittest.main()
