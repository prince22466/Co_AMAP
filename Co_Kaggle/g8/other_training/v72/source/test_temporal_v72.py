"""Pure fictional recurrent gradient, causality and chunk-state checks."""
import unittest,numpy as np
import train_temporal_v72 as T
from occupancy_model_v72_temporal import V72TemporalAux,V72TemporalInference,V72_TEMPORAL_FORMAT,V72_TEMPORAL_DIM
from occupancy_model_v72 import V72FeatureBuilder,v72_dm_current
from spec import ROOM_FEATURES,GLOBAL_FEATURES
class TestTemporal(unittest.TestCase):
 def params(self):
  rng=np.random.default_rng(42);return {k:rng.normal(0,.05,s).astype(np.float32) for k,s in [('W1',(485,48)),('b1',(48,)),('W2',(48,24)),('b2',(24,)),('Wr',(24,5)),('br',(5,)),('Wg',(24,3)),('bg',(3,)),('Wt',(31,16)),('bt',(16,)),('Wgate',(31,16)),('bgate',(16,)),('Wout',(16,24))]}
 def data(self):
  rng=np.random.default_rng(3);x=rng.normal(size=(6,3,485)).astype(np.float32);aux=rng.normal(size=(6,3,7)).astype(np.float32);s=np.ones(6,bool);state=np.zeros((3,16),np.float32);n=np.array([[0,0,0],[4,0,1],[9,1,0],[0,2,0],[5,0,0],[2,1,0]],float);a=np.array([[1,0,0],[4,1,0],[9,0,0],[0,2,3],[5,1,0],[2,0,0]],float);N=n.sum(1);op=np.array([1.,0,0,0,0,0]);mask=N==0;tw=np.array([1.2,.8,.8,1,1,1.2]);return x,aux,s,state,n,a,N,op,mask,tw,np.ones((5,2))
 def test_no_future_and_chunk_carry(self):
  P=self.params();x,a,s,state,*_=self.data();r,g,h,_,_,final=T.seq(P,x,a,s,state);p,q,_,_,_,mid=T.seq(P,x[:3],a[:3],s[:3],state);q2,g2,_,_,_,_=T.seq(P,x[3:],a[3:],s[3:],mid);np.testing.assert_allclose(r,np.concatenate((p,q2)),rtol=0,atol=0);x2=x.copy();x2[3:]+=10;r2,_,_,_,_,_=T.seq(P,x2,a,s,state);np.testing.assert_equal(r[:3],r2[:3])
 def test_weighted_recurrent_gradient(self):
  P=self.params();data=self.data();L,_,gr,_,_,_=T.loss_grad(P,*data);self.assertTrue(all(np.isfinite(v).all() for v in gr.values()));self.assertGreater(float(np.linalg.norm(gr['Wgate'])),0);self.assertGreater(float(np.linalg.norm(gr['Wt'])),0)
  for k in ('Wt','Wgate','Wout'):
   i=np.unravel_index(np.argmax(np.abs(gr[k])),gr[k].shape);before=float(P[k][i]);eps=.002;P[k][i]=before+eps;lp=T.loss_grad(P,*data,grad=False)[0];P[k][i]=before-eps;lm=T.loss_grad(P,*data,grad=False)[0];P[k][i]=before;self.assertAlmostEqual(float(gr[k][i]),(lp-lm)/(2*eps),delta=1e-4)
 def test_aux_pulse_causal(self):
  b=V72TemporalAux();a=np.zeros((2,485),np.float32);a[:,43:86]=1.;x=a.copy();i=ROOM_FEATURES.index('innovation_centered_kW');r1=b.step(a,x);x[:,i]=1.;r2=b.step(a,x);x[:,i]=0.;r3=b.step(a,x);self.assertTrue(np.all(r1[:,2]==0) and np.all(r2[:,2]==0) and np.all(r3[:,2]==1));b.step(a,x,supported=False);self.assertTrue(np.all(b.step(a,x)[:,2]==0))
 def test_inference_runtime_matches_sequence(self):
  P=self.params();Tn,R=6,5;X=np.zeros((Tn,R,43),np.float32);G=np.zeros((Tn,18),np.float32);r={k:i for i,k in enumerate(ROOM_FEATURES)};g={k:i for i,k in enumerate(GLOBAL_FEATURES)}
  for k in ('measured_K','current_pred_K','idle_pred_K'):X[:,:,r[k]]=295.
  for k,v in [('gain_K_per_kW',.45),('prediction_sigma_K',.05),('outdoor_K',288.)]:X[:,:,r[k]]=v
  for k,v in [('clock_hour',14),('weekday',1),('measured_tank_K',335),('comfort_low_K',294),('comfort_high_K',297),('num_rooms',R)]:G[:,g[k]]=v
  G[:,g['headcount_gateway']]=[0,3,7,9,19,3];cal={k:{'a':1.,'b':0.} for k in ('vacant_now','vacant_action','vacant_joint','building_occupied_action','opening_within_30m')};art=dict(format=V72_TEMPORAL_FORMAT,temporal_state_dim=16,feature_width=485,params={k:v.tolist() for k,v in P.items()},mean=np.zeros(485),std=np.ones(485),calibration=cal,admission_threshold=.9,admission_score_mode='direct_joint');inf=V72TemporalInference(art);bf=V72FeatureBuilder();A=V72TemporalAux();xx=[];aa=[];ok=[];outs=[]
  for t in range(Tn):
   f,s,N=bf.one(X[t],G[t],raw_schedule=(1,1),reset=t==0);z=np.clip(f,-8,8);xx.append(z);aa.append(A.step(f,z,s));ok.append(s);outs.append(inf.step(X[t],G[t],raw_schedule=(1,1),reset=t==0));self.assertAlmostEqual(outs[-1]['expected_count_now'].sum(),G[t,g['headcount_gateway']],8)
  rr,gg,_,_,_,_=T.seq(P,np.asarray(xx),np.asarray(aa),np.asarray(ok),np.zeros((R,16),np.float32));np.testing.assert_allclose(np.stack([z['p_joint_vacant'] for z in outs]),T.v72_sigmoid(rr[:,:,2]),rtol=1e-7,atol=1e-7);self.assertFalse(inf.step(X[-1],G[-1],raw_schedule=None)['admit_vacant'].any());self.assertTrue(np.all(inf.state==0))
if __name__=='__main__':unittest.main()
