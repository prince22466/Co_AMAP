"""Static and synthetic C8 contracts, no actual simulator."""
import json,unittest
import numpy as np
from pathlib import Path
from collect_short import HERE,sample_plan,short_labels,short_outcome,ShortSafetyTrace
from provenance import read_manifest,check_prior_dates,stratum_limits,SMOKE_CASE
import collect

def menu(case,t,ahu,menu_ids):
    return dict(state_id=f"{case}:{t}:{ahu}",tick=t,ahu=ahu,load="heat-only",incumbent_index=0,
                incumbent="native",native_score=1.,raw_argmin_index=0,native_menu_indices=menu_ids,
                native_menu_scores=[float(i) for i in menu_ids],native_menu_templates=[str(i) for i in menu_ids],
                finite_distinct_candidate_indices=menu_ids)

def trace(scale):
    return [{"parts":{k:float(scale*(i+1)) for i,k in enumerate(collect.COMPONENTS)},"extreme_K":[.1,.2]} for _ in range(10)]

class ShortTests(unittest.TestCase):
    def test_locked_manifest_dates_and_four_strata(self):
        rows=read_manifest(HERE/"manifest.tsv");self.assertGreaterEqual(check_prior_dates(rows),1)
        self.assertIn(SMOKE_CASE,[r["case"] for r in rows if r["split"]=="train"])
        for r in rows:
            limits=stratum_limits(r)
            self.assertEqual(len(limits),4);self.assertEqual(limits[0][0],8)
            self.assertEqual(limits[-1][1],int(r["probe_steps"]))
            self.assertEqual(len({b-a for a,b in limits}),1)

    def test_uniform_two_stage_sampling_and_empty_strata(self):
        r=dict(case="p",seed="7",warm="8",probe_steps="128")
        m=[menu("p",8,0,[1,2,3,4,5]),menu("p",8,1,[1,2,3,4,5]),menu("p",9,0,[1,2,3,4,5]),
           menu("p",40,0,[1]),menu("p",70,0,[1,2])]
        p=sample_plan(m,r);self.assertEqual(p,sample_plan(m,r))
        a=p["strata"][0];self.assertEqual(a["eligible_tick_count"],2);self.assertEqual(a["eligible_menu_count"],3)
        self.assertEqual(a["p_state"],1/2/a["eligible_ahu_count_at_tick"])
        self.assertEqual([x["source"] for x in a["selection"]],["native_best_mandatory","random_low_half","random_high_half"])
        self.assertEqual(a["selection"][0]["candidate_id"],1)
        self.assertEqual(a["selection"][1]["p_candidate"],.5)
        self.assertEqual(a["selection"][2]["p_candidate"],.5)
        self.assertEqual(len(p["strata"][1]["selection"]),1)
        self.assertEqual(len(p["strata"][2]["selection"]),2)
        self.assertEqual(p["strata"][3]["status"],"empty_stratum")
        self.assertIsNone(p["strata"][3]["state"])
        m[0]["reward"]=1
        with self.assertRaises(ValueError):sample_plan(m,r)

    def test_last_completed_safety_tick_not_append(self):
        class Owner:
            finished=0
            def finish_child(self):
                self.finished+=1
                self.checked=all("extreme_K" in r for r in t)
        owner=Owner();t=ShortSafetyTrace(owner)
        for i in range(9):t.append({"action":str(i)});t[-1]["extreme_K"]=[0.,0.]
        t.append({"action":"last"})
        self.assertEqual(owner.finished,0)
        t[-1]["extreme_K"]=[1.,2.]
        self.assertEqual(owner.finished,1);self.assertTrue(owner.checked)
        with self.assertRaises(ValueError):t.append({})

    def test_short_absolute_nonzero_and_zero_normalizer(self):
        a,b=trace(2),trace(1)
        x=short_labels(a)
        np.testing.assert_allclose(np.add(x["immediate"],x["tail_10"]),x["total_10"])
        self.assertIsNone(x["tail_end"]);self.assertIsNone(x["tail_48"])
        adv,out=short_outcome(a,b)
        self.assertAlmostEqual(sum(adv),-.5);self.assertEqual(out["n"],10)
        adv,out=short_outcome(trace(0),b)
        self.assertIsNone(adv);self.assertEqual(out["relative_to_incumbent_total"],0.)
        with self.assertRaises(ValueError):short_labels(a[:9])

    def test_source_pins_and_followthrough(self):
        lock=json.loads((HERE/"source_hashes.json").read_text())
        self.assertEqual(set(lock["cases"]),{r["case"] for r in read_manifest(HERE/"manifest.tsv")})
        self.assertEqual(lock["smoke_case"],SMOKE_CASE)
        import csv
        with (HERE/"followthrough.tsv").open() as f:ft=list(csv.DictReader(f,delimiter="\t"))
        self.assertEqual(len(ft),4)
        self.assertTrue(all(v["stratum"]=="1" and v["case"] in {r["case"] for r in read_manifest(HERE/"manifest.tsv") if r["split"]=="holdout"} for v in ft))
if __name__=="__main__":unittest.main()
