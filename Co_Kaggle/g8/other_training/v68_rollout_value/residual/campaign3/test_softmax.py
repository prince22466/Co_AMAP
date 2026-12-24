"""Synthetic logic/gradient tests only, plus actual panel check when available."""
import copy
import unittest
import numpy as np
from train_softmax import (HERE,read,ROOM_NAMES,STATE_FIELDS,ACTION_FIELDS,CORNER_FIELDS,WIDTH,
    room_matrix,targets,normalizers,prepare,parameter_count,forward,backprop,
    ce_grad,fit,logits,learn_cutoff,select,panel_validate)


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source=read(HERE.parent/"data/pairs.jsonl")[0]
        rows=[]
        for i,layout in enumerate(("L1","L2","L3")):
            for j in range(2):
                r=copy.deepcopy(source)
                r.update(case=f"case{i}",layout=layout,weather=f"city{i}_1",date="2023-01-01",
                         reset_at="2023-01-01 08:00",split="train",tick=1,ahu=0,
                         state_id=f"case{i}:1:0",candidate_id=j+1,incumbent_index=0,
                         challenger_index=j+1,state_alt_count=2,adv_10=[-.01,-.02,0.] if j==0 else [.04,0.,0.])
                r["score_challenger"]=r["score_incumbent"]+(j+1)*.0001
                r["features"]["predicted_alt"]=r["score_challenger"]
                n=i+2
                keys=list(STATE_FIELDS)+[f"{a}_{b}" for a in ACTION_FIELDS for b in ("inc","alt")]+[
                    f"{a}_{b}_c{c}" for a in CORNER_FIELDS for b in ("inc","alt") for c in (0,1)]
                r["zone_features"]={k:(np.arange(n)+i+j+t*.1).tolist() for t,k in enumerate(keys)}
                r["zone_count"]=n;r["zone_mask"]=[1]*n
                rows.append(r)
        cls.rows=rows

    def test_mask_and_permutation(self):
        r=self.rows[0]
        perm=copy.deepcopy(r)
        order=list(reversed(range(r["zone_count"])))
        for k,x in perm["zone_features"].items():perm["zone_features"][k]=[x[i] for i in order]+[1e9]
        perm["zone_mask"]=[1]*r["zone_count"]+[0]
        self.assertEqual(room_matrix(r).shape,(r["zone_count"],len(ROOM_NAMES)))
        np.testing.assert_array_equal(room_matrix(r)[order],room_matrix(perm))
        m=fit(self.rows,"rooms",1.,True)
        np.testing.assert_allclose(logits(m,[r])[1],logits(m,[perm])[1],rtol=1e-10,atol=1e-10)

    def test_oracle_targets_incumbent_when_no_qualification(self):
        states,target,_=targets(self.rows)
        self.assertEqual(target,[0,2,4])
        rr=copy.deepcopy(self.rows)
        for r in rr[:2]:r["adv_10"]=[.1,.1,.1]
        self.assertIsNone(targets(rr)[1][0])

    def test_deepsets_gradient(self):
        m=normalizers(self.rows,True);cache=prepare(m,self.rows)
        rng=np.random.default_rng(42)
        theta=rng.normal(0.,.05,parameter_count(cache,"rooms"))
        states,target,w=targets(self.rows);offset=np.zeros(len(self.rows))
        def objective(q):
            logits,aux=forward(q,cache,"rooms",offset)
            loss,g,_,_=ce_grad(logits,states,target,w)
            return loss,backprop(q,cache,"rooms",g,aux)
        loss,g=objective(theta)
        for j in [0,5,45,len(theta)-1,len(theta)-WIDTH-1]:
            e=np.zeros(len(theta));e[j]=1e-5
            fd=(objective(theta+e)[0]-objective(theta-e)[0])/2e-5
            self.assertAlmostEqual(fd,g[j],places=5)

    def test_fit_and_selection_train_only(self):
        rr=copy.deepcopy(self.rows);rr[-1]["split"]="holdout"
        with self.assertRaisesRegex(ValueError,"development only"):
            fit(rr,"global",10.,True)
        with self.assertRaisesRegex(ValueError,"development only"):
            select(rr,True)

    def test_cutoff_requires_cross_layout_qualification(self):
        vals=np.array([1.,-1.,1.,-1.,1.,-1.])
        best,_=learn_cutoff(self.rows,vals,np.ones(len(vals),bool))
        self.assertIsNotNone(best["threshold"])
        abstain,_=learn_cutoff(self.rows[:2],vals[:2],np.ones(2,bool))
        self.assertIsNone(abstain["threshold"])

    @unittest.skipUnless((HERE/"data/pairs.jsonl").exists(),"complete collection pending")
    def test_actual_ragged_panel(self):
        dev,hold=panel_validate(read(HERE/"data/pairs.jsonl"),"fresh")
        self.assertTrue(dev and hold)
        self.assertGreater(len({r["zone_count"] for r in dev}),1)


if __name__=="__main__":
    unittest.main()
