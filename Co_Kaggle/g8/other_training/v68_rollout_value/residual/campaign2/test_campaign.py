"""Verify deterministic private sampling, proposed-action distinctness and panel split."""
import random
import unittest
import numpy as np

from collect_campaign import select_alternatives,enumerate_alternatives
from assemble_campaign import manifest,HERE


class CampaignTests(unittest.TestCase):
    def setUp(self):
        self.d=dict(best_idx=0,forecast_risk=False,costs=np.array([.5,.51,.56,.58,.52,.7,np.inf]),
                    labels=["p10","sat_293","sat_291","sync_heat_3.0","coast_off","edge_trim","bad"],
                    run0=np.array([1,1,1,1,0,1,1]),sat0=np.array([295.,293.,291.,305.,305.,295.,291.]),
                    recirc0=np.full(7,.7),peak0=np.ones(7),dampers=np.ones((7,2)),
                    valve0=np.arange(7)[:,None]*np.ones((7,2)))
    def test_stratified_without_outcomes_or_plant_rng(self):
        state=random.getstate()
        picked,eligible=select_alternatives(self.d,4,"case:10:2")
        self.assertEqual(picked,select_alternatives(self.d,4,"case:10:2")[0])
        self.assertEqual(random.getstate(),state)
        self.assertEqual(len(picked),4)
        self.assertEqual(set(eligible),{1,2,3,4,5})
        self.assertEqual(len(set(picked)&{1,2}),1)
        self.assertNotIn(6,picked)
    def test_duplicate_actions_not_selected_twice_and_no_emergency(self):
        for k in ("sat0","recirc0","peak0","dampers","valve0"):
            self.d[k][2]=self.d[k][1]
        selected,_=select_alternatives(self.d,6,"case:12:2")
        self.assertEqual(len(set(selected)&{1,2}),1)
        self.assertEqual(enumerate_alternatives(dict(self.d,forecast_risk=True)),[])
    def test_manifest(self):
        all_=manifest(HERE/"manifest.tsv")
        self.assertEqual(sum(r["split"]=="train" for r in all_),12)
        self.assertEqual(sum(r["split"]=="holdout" for r in all_),6)

if __name__=="__main__":
    unittest.main()
