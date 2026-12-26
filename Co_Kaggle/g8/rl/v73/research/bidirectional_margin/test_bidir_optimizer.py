import copy, unittest
import numpy as np
import train_bidir_pilot as P
import v73_model as model
import v73_metrics as M
class OptimizerTests(unittest.TestCase):
 def test_latent_mask_and_orthogonal_mirrors(self):
  B=P.basis();d=P.directions();np.testing.assert_allclose(B.T@B,np.eye(P.DIM),atol=1.e-14);np.testing.assert_allclose(d@d.T,np.eye(P.DIRECTIONS)*P.DIM,atol=1.e-13)
  t=model.initial_theta(5);x=P.theta(np.ones(P.DIM),t,B);mask=np.any(B!=0,axis=1)
  np.testing.assert_array_equal(x[~mask],t[~mask]);self.assertEqual(mask.sum(),38)
  for n,s in model.PARAM_SLICES.items():
   if 'room_head.' not in n:np.testing.assert_array_equal(x[s],t[s])
 def test_actual_continuous_grad_direction(self):
  z=P.directions();truth=np.array([.7,-.4,.2,.1]);j=np.ravel(np.column_stack([z@truth*P.SIGMA,-z@truth*P.SIGMA]))
  dx,u=P.update(z,j);self.assertLess(float(dx@truth),0.);self.assertLessEqual(u['latent_rms_step'],P.PARAM_RMS_LIMIT+1e-14)
  dx,u=P.update(z,np.zeros(2*P.DIRECTIONS));self.assertFalse(np.any(dx))
 def row(self):
  q=M.tail_empty();q.update(occupied_room_steps=20,occupied_person_steps=20.)
  a={'split':'train','loss':.01,'energy':.004,'carbon':.005,'comfort':.001,'room_tail':copy.deepcopy(q),'opening_tail':copy.deepcopy(q),'by_room':{'x':copy.deepcopy(q)},'opening_by_room':{'x':copy.deepcopy(q)},'opening_windows':[{'day':'d','start_step':100,'actual_steps_recorded':12,'tail':copy.deepcopy(q),'by_room':{'x':copy.deepcopy(q)}}]}
  return a
 def test_objective_zero_and_signed_cost(self):
  b=self.row();q=P.objective({'c':copy.deepcopy(b)},{'c':b});self.assertEqual(q['objective'],0.)
  a=copy.deepcopy(b);a['energy']-=.001;a['carbon']-=.001;a['loss']-=.002
  q=P.objective({'c':a},{'c':b});self.assertLess(q['objective'],0.);self.assertLess(q['constraints']['mean_energy'],0.)
 def test_each_opening_room_nonregression_hidden_in_aggregate(self):
  b=self.row();a=copy.deepcopy(b)
  a['opening_windows'][0]['by_room']['x']['worst_hot_K']=.01
  a['opening_windows'][0]['by_room']['x']['hot_steps']=1
  a['opening_windows'][0]['by_room']['x']['degree_minutes']=.05
  failures=M.tails_no_worse(a,b);self.assertTrue(any(f['scope']=='opening:d:room:x' for f in failures))
  q=P.objective({'c':a},{'c':b});self.assertGreater(q['constraints']['worst_peak'],0.);self.assertGreater(q['constraints']['worst_adverse_rate'],0.);self.assertGreater(q['constraints']['worst_degree_rate'],0.)
  self.assertGreater(q['objective'],0.)
 def test_metadata_budget(self):
  self.assertEqual(P.MAX_TICKS,32256);self.assertEqual(len(P.CASES),4);self.assertEqual(P.STEPS,1152)
if __name__=='__main__':unittest.main()
