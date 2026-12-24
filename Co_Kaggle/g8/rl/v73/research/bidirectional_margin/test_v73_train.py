"""Optimizer pure arithmetic tests; no actual rollout or model fitting."""
import unittest
import numpy as np
import v73_model as m
import v73_train as t

class TrainingMathTests(unittest.TestCase):
    def test_equal_keys_average_ties(self):
        np.testing.assert_array_equal(t.centered_ranks([(0,)]*4),np.zeros(4))
        np.testing.assert_allclose(t.centered_ranks([(0,),(1,),(1,),(2,)]),[-.5,0.,0.,.5])

    def test_antithetic_direction_reproducible_mask(self):
        a=t.mirror_directions(7,2,m.HEAD_MASK);b=t.mirror_directions(7,2,m.HEAD_MASK)
        np.testing.assert_array_equal(a,b);self.assertFalse(np.any(a[:,~m.HEAD_MASK]))
        self.assertGreater(np.linalg.norm(a[:,m.HEAD_MASK]),0.)

    def test_descends_actual_rank_surrogate_and_bounds_step(self):
        theta=m.initial_theta(0);mask=m.HEAD_MASK;d=t.mirror_directions(2,2,mask);dimension=np.flatnonzero(mask)[0]
        # Synthetic rank fixture only: minimize first selected parameter.
        keys=[(float(theta[dimension]+s*.08*di[dimension]),) for di in d for s in (1.,-1.)]
        nxt,z=t.es_update(theta,d,keys,.08,.02,mask)
        self.assertLess(float(nxt[dimension]),float(theta[dimension]));np.testing.assert_array_equal(nxt[~mask],theta[~mask])
        self.assertLessEqual(z['actual_parameter_step_rms'],z['step_rms_limit']+2e-15)
        self.assertTrue(z['changed_parameter_count'])

    def test_zero_rank_difference_no_update(self):
        theta=m.initial_theta();mask=m.HEAD_MASK;d=t.mirror_directions(4,2,mask)
        x,z=t.es_update(theta,d,[(0,)]*4,.08,.01,mask);np.testing.assert_array_equal(x,theta);self.assertEqual(z['changed_parameter_count'],0)

    def test_safety_before_mean_loss(self):
        a=dict(storage_fail_cases=0,comfort_or_tail_fail_cases=0,worst_positive_room_peak_delta_K=0.,total_tail_failures=0,worsened_mean_energy_carbon_components=0,worsened_case_energy_carbon_components=0,mean_loss=.02,worst_actual_occupied_room_peak_K=.3)
        b={**a,'comfort_or_tail_fail_cases':1,'mean_loss':.001}
        self.assertLess(t.rank_key(a),t.rank_key(b))

if __name__=='__main__':unittest.main()
