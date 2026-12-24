import unittest
from compare_native import freeze_scale, weak_order

class Tests(unittest.TestCase):
    def test_scale_zero_anchor_nonnegative_and_no_blind(self):
        r=dict(split="train",_source="fresh_random",_label_sources={"10":"fresh_random"}, state_id="a",case="a",
               score_incumbent=1.,score_challenger=2.,adv_10=[.3,.3,.4])
        self.assertAlmostEqual(freeze_scale([r])["native_scales"]["10"]["scale"],1.)
        self.assertEqual(freeze_scale([dict(r,adv_10=[-.3,0.,0.])])["native_scales"]["10"]["scale"],0.)
        with self.assertRaises(ValueError):freeze_scale([dict(r,split="holdout")])
    def test_weak_order_ties_not_counted_as_wins(self):
        self.assertEqual(weak_order([0.,0.,1.],[0.,-.1,1.]),dict(correct=2,wrong=0,predicted_tie=1,equivalent_measured=0))

    def test_absolute_weighted_energy_differs_from_raw_kwh(self):
        from compare_native import comparisons
        y=[-.01,-.02,0.]
        r=dict(case="toy",state_id="toy:0",candidate_id=1,_label_sources={"10":"blind_random"},
               score_incumbent=1.,score_challenger=1.1,adv_10=y)
        detail=dict(state_id=r["state_id"],candidate_id=1,actual=y,mean=[-.01,-.02,0.],
                    choices={"stay":False,"choose":True})
        b=[.6,.3,.1,1.,2.,0.,0.];delta=y+[.1,-.05,0.,0.]
        outcome=dict(incumbent=b,delta=delta,relative_to_incumbent_total=1.)
        rec={("toy:0",1):{"outcome_10":outcome}}
        got=comparisons([r],[detail],1.,10,rec)
        self.assertAlmostEqual(got["normalized_total_mae"]["learned_total"],0.)
        choice=got["measured_choice_outcomes"]["choose"]
        self.assertAlmostEqual(choice["weighted_total_delta"],-.03)
        self.assertAlmostEqual(choice["electric_plus_gas_kwh_delta"],.05)
        self.assertAlmostEqual(got["measured_choice_outcomes"]["stay"]["electric_plus_gas_kwh_delta"],0.)
