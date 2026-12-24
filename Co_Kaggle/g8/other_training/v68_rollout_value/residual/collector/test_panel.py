"""Small tests of outcome-independent native sampling and panel split design."""
import unittest
from unittest.mock import patch
import numpy as np

from assemble import manifest,HERE
from collect_panel import select_alt,regime,distinct,family,ShortChildTrace


class PanelTests(unittest.TestCase):
    def setUp(self):
        self.d=dict(best_idx=0,forecast_risk=False,costs=np.array([.5,.51,.6,np.inf,.52]),
                    labels=["p10","sat_293","sync_heat_3.0","coast_off","sat_291"],
                    run0=np.ones(5,dtype=bool),sat0=np.array([295.,293.,305.,305.,291.]),
                    recirc0=np.full(5,.7),peak0=np.ones(5),dampers=np.ones((5,2)),
                    valve0=np.arange(5)[:,None]*np.ones((5,2)),demand=np.array([-2.,1.4]))

    def test_selects_least_sampled_family_then_original_finite_cost(self):
        self.assertEqual(select_alt(self.d,{}),1)
        self.assertEqual(select_alt(self.d,{"sat":1}),2)
        self.assertIsNone(select_alt(dict(self.d,forecast_risk=True),{}))
        self.assertEqual(family("sync_heat_6.5"),"sync_heat")

    def test_inactive_commands_and_regimes(self):
        self.assertFalse(distinct(dict(self.d,run0=np.zeros(5)),0,1))
        self.assertTrue(distinct(self.d,0,1))
        self.assertEqual(regime(self.d),"mixed")
        self.assertEqual(regime(dict(self.d,demand=np.array([-2.,0.]))),"cool-only")
        self.assertEqual(regime(dict(self.d,demand=np.array([2.,0.]))),"heat-only")
        self.assertEqual(regime(dict(self.d,demand=np.array([.001,0.]))),"neutral")

    def test_manifest(self):
        self.assertEqual(len(manifest(HERE/"panel.tsv")),8)

    def test_short_branch_boundary(self):
        class B:
            class args:
                horizon=2
            def __init__(self): self.finished=0
            def finish_child(self): self.finished+=1
        b=B()
        t=ShortChildTrace(b)
        t.append({"native":1})
        self.assertEqual(b.finished,0)
        t.append({"native":2})
        self.assertEqual(b.finished,1)


if __name__=="__main__":
    unittest.main()
