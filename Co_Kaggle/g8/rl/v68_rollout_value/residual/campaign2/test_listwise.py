"""Synthetic logic tests plus optional actual campaign artifact integrity check."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from train_listwise import (HERE,read,state_groups,state_weights,validate,crossed_folds,
                            add_contrasts,pick,state_stats,fit_numeric,fit_qualifier,learn_gate,train)


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base=read(HERE.parent/"data/pairs.jsonl")[0]
        rows=[]
        # Synthetic data solely tests isolation and choice mechanics, not score accuracy.
        for layout in ("L1","L2","L3"):
            for city in ("c1","c2","c3"):
                c=layout+city
                rows.extend(cls.fake(base,c,layout,city+"_1","2023-01-01","train"))
        rows.extend(cls.fake(base,"ks18","L1","newcity_1","2023-02-01","holdout"))
        cls.rows=rows
        cls.dev,cls.hold=validate(rows)

    @staticmethod
    def fake(base,case,layout,weather,date,split):
        rows=[]
        for i in (0,1):
            r=copy.deepcopy(base)
            r.update(case=case,layout=layout,weather=weather,date=date,reset_at=date+" 08:00",
                     split=split,tick=5,ahu=0,state_id=f"{case}:5:0",candidate_id=i+1,
                     incumbent_index=0,challenger_index=i+1,state_alt_count=2,
                     adv_10=[-.01,-.02,0.] if i==0 else [.01,.002,0.])
            r["score_challenger"]=r["score_incumbent"]+(i+1)*.0001
            r["features"]["predicted_alt"]=r["score_challenger"]
            rows.append(r)
        return rows

    def test_state_case_weights(self):
        rr=copy.deepcopy(self.dev[:4]);rr.pop()
        w=state_weights(rr)
        self.assertAlmostEqual(w[0]+w[1],w[2])
        self.assertEqual(len(state_groups(rr)),2)

    def test_crossed_groups_no_layout_or_city_leakage(self):
        folds=crossed_folds(self.dev);seen=[]
        for tr,va,meta in folds:
            self.assertTrue(all(self.dev[i]["layout"]!=meta["layout"] for i in tr))
            self.assertTrue(all(not self.dev[i]["weather"].startswith(meta["city"]+"_") for i in tr))
            seen.extend(va)
        self.assertEqual(sorted(seen),list(range(len(self.dev))))

    def test_pair_contrast_intercept_cancels(self):
        x=np.array([[1.,2.],[1.,4.]])
        y=np.array([[1.,2.,3.],[4.,5.,6.]])
        w=np.ones(2)
        a,b,c=add_contrasts(x,y,w,self.dev[:2],4.)
        np.testing.assert_array_equal(a[-1],[0.,-2.])
        np.testing.assert_array_equal(b[-1],[-3.,-3.,-3.])
        self.assertEqual(c[-1],8.)

    def test_single_choice_and_actual_regret(self):
        rr=self.dev[:2];y=np.array([[-.01,-.02,0.],[.01,.002,0.]])
        pick_mask=pick(rr,[-.01,-.03],[True,True])
        self.assertEqual(pick_mask.tolist(),[False,True])
        metrics=state_stats(rr,y,pick_mask)
        self.assertEqual(metrics["switches"],1)
        self.assertEqual(metrics["nonqualifying_switches"],1)
        self.assertAlmostEqual(metrics["mean_unconstrained_regret"],.042)
        with self.assertRaisesRegex(ValueError,"multiple"):
            state_stats(rr,y,[True,True])

    def test_learned_guard_needs_actual_cross_layout_evidence(self):
        rows=self.dev
        y=np.array([r["adv_10"] for r in rows])
        truth=y.sum(axis=1)
        # Exact synthetic OOF forecasts, not actual trained claims.
        oof=np.column_stack((np.zeros(len(rows)),truth,y))
        prob=np.where(truth<0.,.9,.1)
        g=learn_gate(rows,oof,prob,np.ones(len(rows),bool))
        self.assertLess(g["threshold"],1.)
        self.assertTrue(all(v==0. for v in g["optimistic_error_margin"]))
        no_support=learn_gate(rows,oof,prob,np.zeros(len(rows),bool))
        self.assertEqual(no_support["threshold"],1.)
        one_layout=[r for r in rows if r["layout"]=="L1"]
        ix=np.array([r["layout"]=="L1" for r in rows])
        one=learn_gate(one_layout,oof[ix],prob[ix],np.ones(len(one_layout),bool))
        self.assertEqual(one["threshold"],1.)

    def test_validation_and_fit_reject_mismatch(self):
        rr=copy.deepcopy(self.rows);rr.pop()
        with self.assertRaisesRegex(ValueError,"candidate"):
            validate(rr)
        for f,args in [(fit_numeric,(40.,1.,True)),(fit_qualifier,(40.,))]:
            with self.assertRaisesRegex(ValueError,"development rows"):
                f(self.rows,*args)

    def test_full_fit_ignores_changed_holdout_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); f=root/"data.jsonl";out1=root/"a";out2=root/"b"
            f.write_text("".join(json.dumps(r)+"\n" for r in self.rows))
            a=train(f,out1)
            changed=copy.deepcopy(self.rows)
            for r in changed:
                if r["split"]=="holdout":
                    r["adv_10"]=[3.,5.,7.]
            f.write_text("".join(json.dumps(r)+"\n" for r in changed))
            b=train(f,out2)
            self.assertEqual(json.loads((out1/"model.json").read_text()),json.loads((out2/"model.json").read_text()))
            self.assertNotEqual(a["heldout"]["choices"],b["heldout"]["choices"])
            self.assertEqual(a["promotion"],"not accepted")

    @unittest.skipUnless((HERE/"data/pairs.jsonl").exists(),"complete collection pending")
    def test_real_state_dataset(self):
        rows=read(HERE/"data/pairs.jsonl");dev,hold=validate(rows)
        self.assertGreater(len(state_groups(dev)),0)
        self.assertGreater(len(state_groups(hold)),0)


if __name__=="__main__":
    unittest.main()
