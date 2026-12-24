"""Small checks for causal array alignment, fresh split, and passive notebook insertion."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from collect_zones import STATE_FIELDS,ACTION_FIELDS,CORNER_FIELDS,rich_zone_features,save_zone_scores
from assemble_zones import verify_zone_rows,manifest_with_freshness,HERE


def fixture():
    n=2;nc=2
    actor=SimpleNamespace(ctx_hod=10.,ctx_people=20.,ctx_tank=340.,ctx_now=True,ctx_soon=True,ctx_weekday=True,end_steps=0)
    # Native first-step identity: Qnet=air*(supply-next)+reheat.
    forecast={k:np.zeros((nc,2,n)) for k in CORNER_FIELDS}
    for j in range(nc):
        forecast["next_K"][j]=[[293,294],[293.1,294.1]]
        forecast["free_next_K"][j]=[[294,295],[294.1,295.1]]
        forecast["supply_K"][j]=290
        forecast["reheat_kw"][j]=0
        forecast["net_heat_kw"][j]=.2*(forecast["supply_K"][j]-forecast["next_K"][j])
    actor._observed_zone_forecast=forecast
    actor._observed_rollout=(np.array([[.3,.4],[.3,.5]]),np.array([[.4,.5],[.4,.6]]),np.array([True,True]))
    d=dict(self=actor,costs=np.array([.5,.6]),outside=300.,returning=294.,
           real_high=297.,real_low=293.,current=np.array([295.,294.]),idle=np.array([296.,295.]),
           demand=np.array([-.3,0.]),lower=np.array([-.2,.1]),gain=np.ones(n)*.4,mem=np.ones(n)*.9,
           sig=np.ones(n)*.05,vacant=np.array([False,True]),low=np.ones(n)*293,high=np.ones(n)*297,
           roll_low=np.ones(n)*293,roll_high=np.ones(n)*297,w_area=np.array([.4,.6]),safe_margin=np.ones(n)*.05,
           sat0=np.array([295.,291.]),recirc0=np.array([.7,.7]),air0=np.ones((nc,n))*.2,peak0=np.ones(nc),
           valve0=np.zeros((nc,n)),run0=np.ones(nc,dtype=bool),dampers=np.ones((nc,n))*.5,
           w_elec=np.ones(10)*.02,w_gas=np.ones(10)*.03)
    return d


class ZoneTests(unittest.TestCase):
    def test_feature_arrays_aligned_and_physical(self):
        r=rich_zone_features(fixture(),0,1)
        self.assertEqual(len(r["zone_features"]),42)
        self.assertEqual(r["zone_mask"],[1,1])
        self.assertEqual(r["zone_features"]["current_K"],[295.,294.])
        r["state_id"]="case:8:0"
        self.assertEqual(verify_zone_rows([r]),{"2":1})

    def test_invalid_mask_and_state_drift_rejected(self):
        r=rich_zone_features(fixture(),0,1);r["state_id"]="x"
        fake=dict(r,zone_mask=[1,0])
        with self.assertRaises(ValueError): verify_zone_rows([fake])
        fake=dict(r,zone_features=dict(r["zone_features"],current_K=[294.,295.]))
        with self.assertRaises(ValueError): verify_zone_rows([r,fake])

    def test_manifest(self):
        rows=manifest_with_freshness(HERE/"manifest.tsv")
        self.assertEqual(sum(r["split"]=="train" for r in rows),12)
        self.assertEqual(sum(r["split"]=="holdout" for r in rows),6)

if __name__=="__main__":
    unittest.main()
