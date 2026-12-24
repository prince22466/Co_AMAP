"""Small tests of native menu sampling, independent holds, and frozen preference probabilities."""
import unittest
import random
import numpy as np
from collect_active import unique_menu,choose_candidates,stable_choice_probabilities
from assemble_active import fresh_manifest,HERE


class ActiveTests(unittest.TestCase):
    def setUp(self):
        self.d=dict(best_idx=0,forecast_risk=False,costs=np.array([.50,.51,.56,.58,.52,.7,np.inf]),
                    labels=["p10","sat_293","sat_291","sync_heat_3.0","coast_off","edge_trim","bad"],
                    run0=np.array([1,1,1,1,0,1,1]),sat0=np.array([295.,293.,291.,305.,305.,295.,291.]),
                    recirc0=np.full(7,.7),peak0=np.ones(7),dampers=np.ones((7,2)),
                    valve0=np.arange(7)[:,None]*np.ones((7,2)))
    def test_native_minimum_and_random_holdout_invariant_to_any_learned_scores(self):
        menu,eligible=unique_menu(self.d)
        self.assertEqual(menu,[1,4,2,3,5])
        a,s=choose_candidates(self.d,menu,4,"random_coverage",random.Random(1),None)
        b,_=choose_candidates(self.d,menu,4,"random_coverage",random.Random(1),{j:-j for j in menu})
        self.assertEqual(a,b);self.assertEqual(a[0],1)
        self.assertEqual(s[1],"native_minimum")
        self.assertEqual(len(set(a)),4)
    def test_active_adds_frozen_preference_but_keeps_native_best(self):
        menu,_=unique_menu(self.d)
        out,src=choose_candidates(self.d,menu,4,"active_probability",random.Random(2),
                                   {1:-3,4:-1,2:0,3:1,5:4})
        self.assertEqual(out[:2],[1,5])
        self.assertEqual(src[5],"frozen_model_top_remaining")
        self.assertEqual(src[out[2]],"frozen_rank_disagreement")
        self.assertEqual(src[out[3]],"random_family_coverage")
    def test_probabilities_stable_including_incumbent(self):
        p,q=stable_choice_probabilities([1.,0.])
        self.assertAlmostEqual(sum(p)+q,1.)
        self.assertAlmostEqual(p[1],q)
        p,q=stable_choice_probabilities([1000.,-1000.])
        self.assertTrue(np.isfinite(p).all())
        self.assertEqual(p[0],1.)
    def test_manifest(self):
        rows=fresh_manifest(HERE/"manifest.tsv")
        self.assertEqual(len(rows),22)
        self.assertEqual(sum(r["split"]=="train" and r["source"]=="official_generated" for r in rows),4)
        self.assertEqual(sum(r["split"]=="holdout" and r["source"]=="official_generated" for r in rows),4)

if __name__=="__main__":
    unittest.main()
