"""Synthetic leakage, correlated-vector and masked multi-horizon tests."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from train_distribution import (HERE,load_corpus,targets,fit,predict,normalizers,prepare,
    room_objective,WIDTH,OUT,distribution,cutoff,nested_oof,read,freeze)


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old=next(r for r in read(HERE.parent/"campaign3/data/pairs.jsonl") if r["split"]=="train")
        cls.base=old
        rows=[]
        for i,layout in enumerate(("L1","L2","L3")):
            for j in (0,1):
                r=copy.deepcopy(old)
                r.update(case=f"case{i}",layout=layout,weather=f"city{i}_1",date="2023-01-01",
                         reset_at="2023-01-01 08:00",split="train",tick=1,ahu=0,
                         state_id=f"case{i}:1:0",candidate_id=j+1,incumbent_index=0,
                         challenger_index=j+1,state_alt_count=2,adv_10=[-.01,-.02,0.] if j==0 else [.04,0.,0.],
                         _source="prior3_random",_label_sources={"10":"prior3_random"},
                         _menu=[2.,0.001,0.002,0.003,.001,.002,float(j),float(j)*.002])
                r["score_challenger"]=r["score_incumbent"]+(j+1)*.0001
                r["features"]["predicted_alt"]=r["score_challenger"]
                if i<2:
                    r["adv_48"]=r["adv_10"];r["_label_sources"]["48"]="fresh_random"
                if i==0:
                    r.update(adv_opening=r["adv_10"],opening_tick=170,opening_n_steps=190)
                    r["_label_sources"]["opening"]="audit_selected"
                rows.append(r)
        cls.rows=rows

    def test_masked_horizons_not_imputed(self):
        Y,W,scale,cap,avail=targets(self.rows)
        self.assertTrue(all(avail.values()))
        self.assertAlmostEqual(W[:,:3].sum(),W[:,3:6].sum())
        self.assertAlmostEqual(W[:,3:6].sum(),W[:,6:].sum())
        self.assertEqual(W[4:,3:].sum(),0.)
        m=fit(self.rows[2:],"global",40.)
        self.assertFalse(m["available"]["opening"])
        self.assertTrue(np.isnan(predict(m,self.rows[:1])[:,6:]).all())

    def test_correlated_vectors_not_independent_marginals(self):
        # Each component separately often looks good, but never jointly.
        entries=[dict(case="A",state_id="A",layout="L1",load="cool-only",source="fresh_random",
                      z=[0.,0.],error=[-.02,.01,0.],weight=1.),
                 dict(case="B",state_id="B",layout="L2",load="cool-only",source="fresh_random",
                      z=[0.,0.],error=[.01,-.02,0.],weight=1.)]
        bank=dict(entries=entries,radius={},scale={})
        d=distribution(bank,{"load":"cool-only"},np.zeros(2),np.zeros(3),None)
        self.assertEqual(d["probability"],0.)
        self.assertFalse(d["supported"])
        self.assertAlmostEqual(d["effective_states"],2.)
        self.assertAlmostEqual(d["effective_layouts"],2.)

    def test_learned_cutoff_needs_two_layout_wins(self):
        rr=self.rows[:2]
        Y=np.array([r["adv_10"] for r in rr])
        s,_=cutoff(rr,Y,np.array([.9,.1]),np.array([.03,0.]),np.ones(2,bool),np.ones(2,bool))
        self.assertEqual(s["threshold"],1.)

    def test_room_masked_gradient(self):
        cache=prepare(normalizers(self.rows),self.rows)
        Y,W,_,_,_=targets(self.rows)
        g,d=cache["x"].shape[1],cache["z"].shape[1]
        rng=np.random.default_rng(42);theta=rng.normal(0.,.03,g*OUT+d*WIDTH+WIDTH+2*WIDTH*OUT)
        def f(q):return room_objective(q,cache,Y,W,10.)
        loss,grad=f(theta)
        for j in (0,5,g*OUT+2,len(theta)-1,len(theta)-WIDTH-1):
            e=np.zeros(len(theta));e[j]=1e-5
            fd=(f(theta+e)[0]-f(theta-e)[0])/2e-5
            self.assertAlmostEqual(fd,grad[j],places=5)

    def test_nested_exclusion(self):
        mean,d,folds=nested_oof(self.rows,"zero",None)
        self.assertTrue(np.isfinite(mean[:,:3]).all())
        for f in folds:
            for i in f["inner_folds"]:
                self.assertNotIn(f["layout"],i["fit_layouts"])
                self.assertNotIn(f["city"],i["fit_cities"])
                self.assertNotIn(i["validation_layout"],i["fit_layouts"])
                self.assertNotIn(i["validation_city"],i["fit_cities"])

    def test_freeze_sparse_long_evidence_abstains(self):
        with tempfile.TemporaryDirectory() as tmp:
            m,d=freeze(self.rows,Path(tmp),{})
            saved=json.loads((Path(tmp)/"model.json").read_text())
            self.assertEqual(saved,m)
            self.assertEqual(m["heads"]["opening"]["cutoff"],1.)
            self.assertFalse(m["heads"]["opening"]["calibration_eligible"])
            self.assertEqual(len(m["banks"]["opening"]["entries"]),0)
            self.assertEqual(d["primary_selection_horizon"],"10")

    def test_train_only(self):
        rr=copy.deepcopy(self.rows);rr[-1]["split"]="holdout"
        with self.assertRaisesRegex(ValueError,"development rows"):fit(rr,"global",40.)

    def test_merge_exact_replay_counts_short_label_once(self):
        p3=read(HERE.parent/"campaign3/data/pairs.jsonl")
        a=next(r for r in p3 if r["split"]=="train");pr=[r for r in p3 if r["state_id"]==a["state_id"]]
        p4=read(HERE.parent/"campaign4/data/pairs.jsonl")
        b=next(r for r in p4 if r["split"]=="train");pr4=[r for r in p4 if r["state_id"]==b["state_id"]]
        audit=copy.deepcopy(a)
        audit.update(case="p2",state_id=f"p2:{a['tick']}:{a['ahu']}",state_alt_count=1,
                     label_source="prior_short_outcome_selected",source_campaign="campaign3",
                     source_case=a["case"],source_state_id=a["state_id"],source_candidate_id=a["candidate_id"],
                     selection_group="prior_winner",adv_48=[-.02,-.01,0.])
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);f3=p/"a.jsonl";f4=p/"b.jsonl";nf=p/"n.jsonl"
            def write(path,rows):path.write_text("".join(json.dumps(r)+"\n" for r in rows))
            write(f3,pr);write(f4,pr4);write(nf,[audit])
            dev,hold,meta=load_corpus(f3,f4,nf,True)
            self.assertEqual(len(dev),len(pr)+len(pr4))
            self.assertEqual(meta["merged_audit_rows"],1)
            r=next(r for r in dev if "_audit" in r)
            self.assertEqual(r["adv_10"],a["adv_10"])
            self.assertEqual(r["_label_sources"]["48"],"audit_selected")
            broken=copy.deepcopy(audit);broken["adv_10"]=[9.,0.,0.];write(nf,[broken])
            with self.assertRaisesRegex(ValueError,"short outcome"):load_corpus(f3,f4,nf,True)

if __name__=="__main__":
    unittest.main()
