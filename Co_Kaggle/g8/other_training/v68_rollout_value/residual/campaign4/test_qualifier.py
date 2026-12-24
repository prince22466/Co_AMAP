"""Source, leakage, qualification and frozen-state mechanics tests."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from train_qualifier import (HERE,read,prepare_rows,shortlist,source_weights,design4,fit,predict,
                              selection,platt,cross_calibrate,select_cutoff,crossed_folds,freeze)


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base=next(r for r in read(HERE.parent/"campaign3/data/pairs.jsonl") if r["split"]=="train")
        cls.rows=[]
        for i,layout in enumerate(("L1","L2","L3")):
            for j in (0,1):
                r=copy.deepcopy(cls.base)
                r.update(case=f"case{i}",layout=layout,weather=f"city{i}_1",date="2023-01-01",
                         reset_at="2023-01-01 08:00",split="train",tick=1,ahu=0,
                         state_id=f"case{i}:1:0",candidate_id=j+1,incumbent_index=0,
                         challenger_index=j+1,state_alt_count=2,adv_10=[-.01,-.02,0.] if j==0 else [.04,0.,0.],
                         _source="prior_random" if i==0 else ("fresh_random" if i==1 else "fresh_active"),
                         _native_rank=j,_menu=[2.,0.001,0.002,0.003,.001,.002,float(j),float(j)*.002])
                r["score_challenger"]=r["score_incumbent"]+(j+1)*.0001
                r["features"]["predicted_alt"]=r["score_challenger"]
                cls.rows.append(r)

    def test_source_weights_and_shortlist(self):
        rr=copy.deepcopy(self.rows)
        # One source contributes more candidate rows but not more total weight.
        rr+=copy.deepcopy(rr[:1])
        rr[-1]["state_id"]="extra:1:0";rr[-1]["case"]="extra"
        w=source_weights(rr)
        sums={s:sum(float(v) for r,v in zip(rr,w) if r["_source"]==s) for s in {r["_source"] for r in rr}}
        self.assertAlmostEqual(max(sums.values()),min(sums.values()))
        self.assertEqual(len(shortlist(self.rows,1)),3)

    def test_acquisition_metadata_not_predictor(self):
        a=self.rows[0];b=copy.deepcopy(a)
        b.update(_source="fresh_active",frozen_logit=999.,acquisition_kind="active_probability",
                 generator_seed=9999,layout="new",weather="new_city_2")
        np.testing.assert_array_equal(design4(a),design4(b))

    def test_fit_train_only_and_room_permutation(self):
        m=fit(self.rows,"rooms",10.)
        r=self.rows[0]
        b=copy.deepcopy(r)
        for k in b["zone_features"]:b["zone_features"][k].reverse()
        np.testing.assert_allclose(predict(m,[r])[0],predict(m,[b])[0],rtol=1e-10,atol=1e-10)
        rr=copy.deepcopy(self.rows);rr[-1]["split"]="holdout"
        for f,args in [(fit,("global",10.)),(selection,())]:
            with self.assertRaisesRegex(ValueError,"development rows"):f(rr,*args)

    def test_platt_excludes_active_and_crossed_validation(self):
        with self.assertRaisesRegex(ValueError,"random development"):
            platt(self.rows,np.zeros(len(self.rows)))
        folds=crossed_folds(self.rows)
        probs,final,records=cross_calibrate(self.rows,folds,np.arange(len(self.rows))/10.,"prior",None)
        self.assertTrue(np.all((probs>=0)&(probs<=1)))
        self.assertEqual(len(records),3)
        for (tr,va,meta),record in zip(folds,records):
            self.assertEqual(record["random_calibration_rows"],sum(self.rows[i]["_source"]!="fresh_active" for i in tr))
            self.assertTrue(all(self.rows[i]["layout"]!=meta["layout"] for i in tr))
            for inner in record["inner_folds"]:
                self.assertNotIn(meta["layout"],inner["fit_layouts"])
                self.assertNotIn(meta["city"],inner["fit_cities"])
                self.assertNotIn(inner["validation_layout"],inner["fit_layouts"])
                self.assertNotIn(inner["validation_city"],inner["fit_cities"])

    def test_monotone_calibrator_can_reject_confidence(self):
        rr=[r for r in self.rows if r["_source"]!="fresh_active"]
        # Synthetic anti-informative logits: best actual qualification gets
        # lower logit. Monotone calibration must not invent positive skill.
        p=platt(rr,np.array([-2.,2.,-2.,2.]))
        self.assertAlmostEqual(p["scale"],0.,places=10)

    def test_cutoff_cannot_learn_from_only_active_positives(self):
        vals=np.array([.9,.1,.9,.1,.9,.1])
        ok,_=select_cutoff(self.rows,vals,np.ones(len(vals),bool))
        self.assertLess(ok["threshold"],1.)
        rr=copy.deepcopy(self.rows)
        for r in rr:
            if r["_source"]!="fresh_active":r["adv_10"]=[.1,.1,.1]
        bad,_=select_cutoff(rr,vals,np.ones(len(vals),bool))
        self.assertEqual(bad["threshold"],1.)

    def test_full_selection_freeze_is_serializable(self):
        rr=copy.deepcopy(self.rows)
        for r in rr:r["scenario_source"]="stock"
        with tempfile.TemporaryDirectory() as tmp:
            m,d=freeze(rr,Path(tmp))
            model=json.loads((Path(tmp)/"model.json").read_text())
            report=json.loads((Path(tmp)/"development_report.json").read_text())
            self.assertEqual(model,m)
            self.assertEqual(report["train_sha256"],m["train_sha256"])
            self.assertEqual(report["train_states"],3)
            self.assertEqual(len(report["family_selected"]),6)

    def test_previous_holdout_not_used_and_native_menu_checks(self):
        older=copy.deepcopy(self.rows[:2])
        for r in older:r["case"]="old";r["state_id"]="old:1:0";r["layout"]="L1"
        ignored=copy.deepcopy(older)
        for r in ignored:r["case"]="prior_holdout";r["state_id"]="prior_holdout:1:0";r["split"]="holdout"
        fresh=copy.deepcopy(self.rows[2:4])
        scores=[r["score_challenger"] for r in fresh]
        for j,r in enumerate(fresh):
            r.update(native_menu_scores=scores,native_menu_indices=[1,2],native_rank=j,
                     native_best_index=1,scenario_source="stock",acquisition_kind="active_probability")
        test=copy.deepcopy(fresh)
        for r in test:
            r.update(case="ak18",state_id="ak18:1:0",layout="L1",weather="newcity_1",date="2023-02-01",
                     reset_at="2023-02-01 08:00",split="holdout",acquisition_kind="random_coverage")
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"prior.jsonl";n=Path(tmp)/"new.jsonl"
            def write(path,rows):path.write_text("".join(json.dumps(r)+"\n" for r in rows))
            write(p,older+ignored);write(n,fresh+test)
            dev,hold=prepare_rows(p,n)
            self.assertEqual(len(dev),4);self.assertEqual({r["case"] for r in hold},{"ak18"})
            self.assertNotIn("prior_holdout",{r["case"] for r in dev})
            self.assertTrue(all(r["_native_best_retained"] for r in hold))
            bad=copy.deepcopy(fresh+test);bad[-1]["native_rank"]=0;write(n,bad)
            with self.assertRaisesRegex(ValueError,"provenance"):
                prepare_rows(p,n)

    @unittest.skipUnless((HERE/"data/pairs.jsonl").exists(),"complete collection pending")
    def test_actual_random_holdout_and_generated_layout_split(self):
        dev,hold=prepare_rows(HERE.parent/"campaign3/data/pairs.jsonl", HERE/"data/pairs.jsonl")
        self.assertTrue(all(r["_source"]=="test_random" for r in hold))
        fit={r["generator_seed"] for r in dev if r["scenario_source"]=="official_generated"}
        test={r["generator_seed"] for r in hold if r["scenario_source"]=="official_generated"}
        self.assertTrue(fit and test)
        self.assertFalse(fit&test)
        self.assertTrue(set(fit)<={701,702} and set(test)<={801,802})



if __name__=="__main__":
    unittest.main()
