"""Regression and leakage checks for the independent residual/ranker experiments."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from train_residual import (HERE,read,groups,design,fit_core,predict,selection,
                            calibrate_gate,gate_vote,fit_prior,split_validate,train_panel)
from train_ranker import fit as fit_ranker, probabilities, select, run as run_ranker
from evaluate_mixed import run as run_mixed


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=read(HERE/"data/pairs.jsonl")
        cls.dev,cls.hold=split_validate(cls.rows,"fresh",(10,),("rk2",),True)

    def test_connected_group_holdout(self):
        plan=[dict(case="A",layout="B1",weather="one_1"),
              dict(case="B",layout="B1",weather="two_2"),
              dict(case="C",layout="B2",weather="two_1"),
              dict(case="D",layout="B3",weather="three_1")]
        self.assertEqual(groups(plan),[["A","B","C"],["D"]])
        self.assertEqual(len(groups(self.dev)),2)

    def test_model_excludes_identity_and_outcomes(self):
        a=self.dev[0]; b=copy.deepcopy(a)
        b.update(case="fake",layout="unseen",weather="different_city_8",adv_10=[100.,200.,300.])
        np.testing.assert_array_equal(design(a,True),design(b,True))

    def test_fit_and_selection_reject_holdout(self):
        for f,args in [(fit_prior,(10,)),(fit_core,(10,True,40.,40.)),
                       (selection,(10,True)),(fit_ranker,(10,True,40.)),(select,(10,True))]:
            with self.assertRaisesRegex(ValueError,"train|development"):
                f(self.rows,*args)

    def test_residual_bounded_and_guard_abstains(self):
        a,b,p,cv=selection(self.dev,10,True)
        m=fit_core(self.dev,10,True,a,b)
        prior,value,risk=predict(m,self.hold)
        self.assertTrue(np.all(abs(value-prior)<=m["residual_cap"]+1e-12))
        m["gate"]=calibrate_gate(self.dev,10,m,cv["folds"],p)
        self.assertIn("insufficient",m["gate"]["status"])
        support,choose=gate_vote(m,self.hold,value,risk)
        self.assertFalse(support.any()); self.assertFalse(choose.any())

    def test_holdout_label_mutation_cannot_change_training(self):
        changed=copy.deepcopy(self.rows)
        for r in changed:
            if r["split"]=="holdout":
                r["adv_10"]=[5.,-7.,11.]
        dev,_=split_validate(changed,"fresh",(10,),("rk2",),True)
        a,b,_,cv=selection(self.dev,10,True)
        u,v,_,cv2=selection(dev,10,True)
        self.assertEqual(cv,cv2)
        self.assertEqual(fit_core(self.dev,10,True,a,b),fit_core(dev,10,True,u,v))
        a,t,_=select(self.dev,10,True)
        u,v,_=select(dev,10,True)
        self.assertEqual((a,t),(u,v))
        self.assertEqual(fit_ranker(self.dev,10,True,a),fit_ranker(dev,10,True,u))

    def test_ranker_probability_and_prior_only(self):
        m=fit_ranker(self.dev,10,True,None)
        a,b=probabilities(m,self.hold)
        np.testing.assert_allclose(a,b)
        self.assertTrue(np.all((b>=0)&(b<=1)))
        self.assertGreaterEqual(m["prior_coefficient"],0.)
        with self.assertRaisesRegex(ValueError,"development rows"):
            select(self.rows,10,True)

    def test_fresh_fit_and_frozen_mixed_diagnostic(self):
        with tempfile.TemporaryDirectory() as tmp:
            report=train_panel(HERE/"data/pairs.jsonl",None,Path(tmp),"fresh")
            h=report["horizons"]["10"]["heldout"]
            self.assertEqual((report["train_pairs"],report["heldout_pairs"]),(11,12))
            self.assertEqual(set(report["planned_cases_without_pairs"]),{"rm4","rm8"})
            self.assertFalse(h["gated_pilot_pass"])
            self.assertEqual(h["choices"]["residual_with_learned_guard"]["switches"],0)
            r=run_ranker("fresh",HERE/"data/pairs.jsonl",None,Path(tmp))
            e=r["horizons"]["10"]["heldout"]
            self.assertEqual(e["choices"]["learned_probability_rank"]["correct_min_loss_choices"],9)
            self.assertTrue(e["rank_transfer_pass"])
            self.assertFalse(e["joint_guard_pass"])
            mixed=run_mixed(HERE/"data/mixed_addendum/pairs.jsonl",Path(tmp)/"mixed.json")
            self.assertEqual((mixed["mixed_train_pairs"],mixed["mixed_holdout_pairs"]),(0,3))
            self.assertEqual(mixed["probability_ranker"]["choices"]["rank_intersect_existing_guard"]["switches"],0)


if __name__=="__main__":
    unittest.main()
