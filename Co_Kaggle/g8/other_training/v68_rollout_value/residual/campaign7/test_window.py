"""Static and synthetic C7 tests; no actual simulator runs."""
import json, tempfile, unittest
from pathlib import Path
import numpy as np
from collect_window import HERE, read_manifest, read_plan, interval, macro_label, action_sequence_digest, WindowPolicy
from score_policy import DIRS,get_native,corrected

class WindowTests(unittest.TestCase):
    def test_native_selection_tie_and_gain(self):
        self.assertEqual(get_native([0,1,2],[1.,.999,.999],.002),0)
        self.assertEqual(get_native([0,1,2],[1.,.995,.995],.002),1)
        self.assertEqual(get_native([2,0,1],[.995,1,.995],.002),1)
        q=np.array([1.,.997,1.1])
        np.testing.assert_array_equal(corrected([0,1,2],q,np.zeros((3,2)),[0,0],.125),q)

    def test_wrap_before_any_native_action(self):
        calls=[]
        class Branch:
            def before_action(self):calls.append("branch-before")
        class Native:
            actor=object()
            def get_action(self,obs):
                calls.append("native");return obs
        p=WindowPolicy(Native(),Branch());obs=object()
        self.assertIs(p.get_action(obs),obs)
        self.assertEqual(calls,["branch-before","native"])
        self.assertIs(p.actor,p.native.actor)

    def test_macro_zero_nonzero_and_empty_denominator(self):
        fields=("energy","carbon","comfort","electric_kwh","gas_kwh","cold","hot")
        def trace(scale):
            return [dict(parts={k:scale*(i+1) for i,k in enumerate(fields)},action="x") for _ in range(60)]
        base=trace(1);zero=macro_label(base,base,24)
        self.assertEqual(zero["delta"],[0.]*7)
        self.assertEqual(zero["normalized_total"],0.)
        better=macro_label(base,trace(.5),48)
        self.assertAlmostEqual(better["normalized_total"],-.5)
        no_cost=macro_label(trace(0),trace(0),24)
        self.assertIsNone(no_cost["normalized_total"]);self.assertEqual(no_cost["delta"],[0.]*7)
        self.assertEqual(action_sequence_digest(base),action_sequence_digest(base.copy()))
        changed=base.copy();changed[0]=dict(changed[0],action="y")
        self.assertNotEqual(action_sequence_digest(base),action_sequence_digest(changed))

    def test_manifest_new_dates_and_split(self):
        cases=read_manifest(HERE/"manifest.tsv")
        for r in cases:
            t,end,fixed=interval(r);self.assertLessEqual(t+48,end)
        import csv
        old=set()
        for c in range(2,7):
            with (HERE.parent/f"campaign{c}/manifest.tsv").open() as f:
                old.update((r["scenario"],r["start"]) for r in csv.DictReader(f,delimiter="\t"))
        self.assertFalse(old&{(r["scenario"],r["start"]) for r in cases})
        self.assertEqual({r["generator_seed"] for r in cases if r["phase"]=="line"},{"701","702"})
        self.assertEqual({r["generator_seed"] for r in cases if r["phase"]=="blind" and r["generator_seed"]},{"903"})

    def test_both_directions_per_case(self):
        import hashlib
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);axes=root/"axes.json";axes.write_text("{}")
            digest=hashlib.sha256(axes.read_bytes()).hexdigest()
            cases=[r["case"] for r in read_manifest(HERE/"manifest.tsv") if r["phase"]=="gradient"]
            arms=[dict(proposal_id="zero",theta=[0.,0.],menu_radius=.125)]
            for i,v in enumerate(DIRS):
                arms.extend([dict(proposal_id=f"d{i}_minus",theta=(-v).tolist(),menu_radius=.125),
                             dict(proposal_id=f"d{i}_plus",theta=v.tolist(),menu_radius=.125)])
            plan=dict(phase="gradient",axes_sha256=digest,menu_radius=.125,stop=False,cases={c:arms.copy() for c in cases})
            p=root/"plan.json";p.write_text(json.dumps(plan))
            self.assertEqual(read_plan(p,"gradient",axes,HERE/"manifest.tsv"),plan)
            plan["cases"][cases[0]]=arms[:3];p.write_text(json.dumps(plan))
            with self.assertRaises(ValueError):read_plan(p,"gradient",axes,HERE/"manifest.tsv")
if __name__=="__main__":unittest.main()
