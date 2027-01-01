"""Deterministic tests for causal alignment, excitation, covariance and features."""
import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'source_v12'))
import numpy as np
from physics import AlignedRLS,NativeResidualRLS,pulse_normalize,heat_normalize,native_standardized,model_blend_weight,model_core_phase,vacancy_streak
class Test(unittest.TestCase):
 def setUp(self):
  self.n=3;self.g=np.array([.25,.4,.75]);self.m=np.full(3,.53);self.est=AlignedRLS(self.g,self.m,np.full(3,.0015),np.full(3,.035))
 def args(self,tick,*,dq=0,skip=False,head=0):
  a=lambda v:np.full(3,v,float)
  last=a(296.);out=last.copy();slab=last.copy();prev=a(0.);q=a(0.);oa=a(.1 if dq else 0.);oi=oa*last+a(dq)
  d,_,_=self.est.predict_delta(self.est.theta,prev,q,oi,oa,last,out-last,slab-last)
  T=last+d;pi=oi+a(.4);pa=oa
  return (T,last,prev,q,oi,oa,pi,pa,out,slab,head,tick,skip,T+.02)
 def test_implicit_known_command(self):
  theta=self.est.theta.copy();T=np.full(3,296.);air=np.full(3,.2);q=np.zeros(3);i=air*T+2
  d,x,den=self.est.predict_delta(theta,np.zeros(3),q,i,air,T,q,q)
  np.testing.assert_allclose(d,theta[:,1]*2/(1.+theta[:,1]*air))
 def test_no_quiet_updates(self):
  P=self.est.P.copy()
  for k in range(10):self.est.observe(*self.args(k))
  np.testing.assert_equal(self.est.count,0.);np.testing.assert_equal(self.est.P,P);self.assertEqual(self.est.eligible,0)
 def test_skip_and_discontinuous_no_update(self):
  for k in (0,1,2,7,8,9):self.est.observe(*self.args(k,dq=.8,skip=True))
  np.testing.assert_equal(self.est.count,0.)
 def test_aggregate_event_blocks_update(self):
  for k in range(12):self.est.observe(*self.args(k,dq=.8,head=k))
  np.testing.assert_equal(self.est.count,0.)
 def test_excited_posterior_covariance(self):
  old=self.est.P.copy()
  for k in range(100):self.est.observe(*self.args(k,dq=(-1)**k*.8))
  self.assertTrue(np.all(self.est.count>20));self.assertTrue(np.all(self.est.exc>1))
  self.assertTrue(np.all(np.linalg.eigvalsh(self.est.P)>-1e-10))
  self.assertTrue(np.all(self.est.P[:,1,1]<old[:,1,1]))
 def test_risk_no_untrusted_shrink(self):
  native=np.array([.03,.04,.05]);margin=np.full(3,.06)
  a,b=self.est.risk(slice(None),8,native,margin)
  np.testing.assert_equal(a,native);np.testing.assert_equal(b,margin)
 def test_risk_trusted_is_bounded(self):
  self.est.trust[:]=True;self.est.noise[:]=.008**2;self.est.param_sigma[:]=.009
  n,m=self.est.risk(slice(None),8,np.full(3,.06),np.full(3,.07))
  self.assertTrue(np.all(m>=.018));self.assertTrue(np.all(m<.07));self.assertTrue(np.all(n>0))
  _,con=self.est.risk(slice(None),8,np.full(3,.06),np.full(3,.07),'conservative')
  self.assertTrue(np.all(con>=.07))
 def test_pulse_dimensionless(self):
  Z=np.zeros((3,33));Z[:,0]=np.array([.2,.1,.05]);rn=('gain_K_per_kW','prediction_sigma_K')
  X=np.c_[np.array([.2,.4,.8]),np.full(3,.02)]
  n=pulse_normalize(Z,X,rn,None)
  np.testing.assert_allclose(n[:,0],2.);self.assertEqual(n.shape,(3,45));self.assertTrue(np.isnan(n[:,-12:]).all())
 def test_heat_dimensionless(self):
  rn=('gain_K_per_kW','prediction_sigma_K');X=np.c_[np.array([.2,.4,.8]),np.full(3,.02)]
  Z=np.c_[np.array([.2,.1,.05]),np.full(3,.7)]
  n=heat_normalize(Z,['heat_residual_kw','effective_expected_count'],X,rn,None)
  np.testing.assert_allclose(n[:,0],2.);np.testing.assert_allclose(n[:,1],.7);self.assertEqual(n.shape,(3,14))
 def test_innovation_uses_prior_variance(self):
  for k in range(2):self.est.observe(*self.args(k,dq=.8))
  a=list(self.args(2,dq=.8));a[0]=a[0]+.08
  prior=self.est.P.copy();noise=self.est.noise.copy()
  last,prev,q,oi,oa,out,slab=a[1],a[2],a[3],a[4],a[5],a[8],a[9]
  d,x,den=self.est.predict_delta(self.est.theta,prev,q,oi,oa,last,out-last,slab-last)
  std=np.clip(np.sqrt(np.maximum(.006**2,noise+np.einsum('ni,nij,nj->n',x,prior,x)/den**2)),.006,.50)
  expect=np.clip((a[0]-last-d)/std,-12,12)
  self.est.observe(*a);np.testing.assert_allclose(self.est.feat[:,0],expect,rtol=1e-6,atol=1e-7)
 def test_native_residual_identifies_bias_only_on_excited_stable(self):
  r=NativeResidualRLS(3);T=np.full(3,296.);zero=np.zeros(3);out=T.copy();slab=T.copy()
  for k in range(150):
   q=np.full(3,(-1.)**k*.6);bias=.04*q
   r.observe(T,T,zero,zero,q,zero,out,slab,0,k,False,T-bias)
  self.assertTrue(np.all(r.count>100))
  self.assertTrue(np.all(r.err<r.native));self.assertTrue(np.all(r.trust))
  self.assertTrue(np.all(np.linalg.eigvalsh(r.P)>-1e-10))
  prev=r.beta.copy()
  for k in range(150,160):r.observe(T,T,zero,zero,zero,zero,out,slab,k,k,False,T+.2)
  np.testing.assert_equal(r.beta,prev)
 def test_variance_only_requires_native_coverage(self):
  r=NativeResidualRLS(3);r.count[:]=50;r.neval[:]=50;r.exc[:]=2
  r.native_noise[:]=.008**2;r.param_sigma[:]=.008
  n=np.full(3,.03);m=np.full(3,.04)
  r.native_coverage[:]=.70
  got,mar=r.risk(slice(None),8,n,m,'variance_only');np.testing.assert_equal(got,n);np.testing.assert_equal(mar,m)
  r.native_coverage[:]=.95
  got,mar=r.risk(slice(None),8,n,m,'variance_only');self.assertTrue(np.all(mar>=.018));self.assertTrue(np.all(mar<m))
 def test_native_feature_reconstruction_matches_training(self):
  T=np.array([296.01,297.09,294.33],np.float32);F=np.array([296.00,297.06,294.30],np.float32);s=np.array([.008,.015,.013],np.float32)
  p=np.array([1.,-.1,.5],np.float32);o=np.array([.2,.3,.1],np.float32)
  a=native_standardized(T,F,s,p,o)
  b=native_standardized((T-297.)+297.,(F-297.)+297.,s,p,o)
  np.testing.assert_equal(a,b)
 def test_blend_weights_causal_excitation(self):
  r=AlignedRLS(self.g,self.m,np.full(3,.0015),np.full(3,.035));r.count[:]=[0.,20.,80.];r.exc[:]=[0.,.75,3.]
  np.testing.assert_allclose(model_blend_weight(r,3,True),[.2,.475,.75])
  np.testing.assert_equal(model_blend_weight(None,3,True),np.zeros(3))
 def test_adaptive_covariance_changes_only_with_evidence(self):
  r=NativeResidualRLS(3);n=np.full(3,.01);m=np.full(3,.04)
  sigma,mar=r.risk(slice(None),8,n,m,'adaptive_cov');self.assertTrue(np.all(mar>=m))
  r.active_native_noise[:]=.008**2;r.param_sigma[:]=.008;r.count[:]=60;r.neval[:]=60;r.exc[:]=2.;r.active_native_coverage[:]=.95
  sigma,mar=r.risk(slice(None),8,n,m,'adaptive_cov');self.assertTrue(np.all(mar<m));self.assertTrue(np.all(mar>=.018))
  r.active_native_coverage[:]=.40
  _,mar=r.risk(slice(None),8,n,m,'adaptive_cov');self.assertTrue(np.all(mar>=m))
 def test_causal_phase_uses_observed_usage_not_building_id(self):
  self.assertFalse(model_core_phase(5,5,50,6.5,6.,True))
  self.assertTrue(model_core_phase(48,50,50,12.,6.,True))
  self.assertFalse(model_core_phase(20,50,50,15.,6.,True))
  self.assertFalse(model_core_phase(50,50,50,12.,6.,False))
  self.assertFalse(model_core_phase(float('nan'),50,50,12.,6.,True))
 def test_vacancy_streak_requires_independent_signals_and_resets(self):
  p=np.array([.02,.02,.1]);gap=np.array([14.,7.,14.]);count=np.zeros(3);h=np.array([.03,.03,.03]);f=np.array([[.03,.03,.1],[.05,.05,.1]])
  a=vacancy_streak(p,gap,count,h,f,np.zeros(3,int),'core');np.testing.assert_equal(a,[1,0,0])
  b=vacancy_streak(p,gap,count,h,f,a,'core');np.testing.assert_equal(b,[2,0,0])
  np.testing.assert_equal(vacancy_streak(p,gap,count,h,f,b,'close'),[0,0,0])
  f[1,0]=.2;np.testing.assert_equal(vacancy_streak(p,gap,count,h,f,b,'core'),[0,0,0])
if __name__=='__main__':unittest.main()
