"""Collector/label contract tests; no native simulator run."""
import ast
import json
from pathlib import Path
import random
import unittest
import numpy as np
from schema import (FEATURE_SCHEMA, GLOBAL_NAMES, BUILDING_ZONE_NAMES, FOCAL_ZONE_NAMES, CANDIDATE_NAMES,
                    finite_value, vector, room_matrix, measured_labels, suffix_labels, validate_features)
from collect_dense import HERE, read_manifest, stratified, _patch_text, source_record
from assemble_dense import verify_forecast

class DenseTests(unittest.TestCase):
    def test_exact_horizon_masks_and_bellman(self):
        trace=[{"parts":{"energy":i*.001,"carbon":i*.002,"comfort":i*.003}} for i in range(1,51)]
        dense=suffix_labels(trace)
        for t in (0,1,2,40,41,49):
            a=dense(t);b=measured_labels(trace,t,len(trace))
            for k in ("10","48","end"):
                if b[f"total_{k}"] is None:
                    self.assertIsNone(a[f"total_{k}"]);self.assertIsNone(a[f"horizon_steps_{k}"])
                else:
                    np.testing.assert_allclose(a[f"total_{k}"],b[f"total_{k}"],atol=1e-12)
                    np.testing.assert_allclose(a[f"tail_{k}"],b[f"tail_{k}"],atol=1e-12)
                    np.testing.assert_allclose(np.add(a["immediate"],a[f"tail_{k}"]),a[f"total_{k}"],atol=1e-12)
        self.assertEqual(dense(49)["tail_end"],[0.,0.,0.])

    def test_missing_and_order_contract(self):
        self.assertEqual(finite_value(None),(0.,0.))
        self.assertEqual(finite_value(float("nan")),(0.,0.))
        self.assertEqual(finite_value(0.),(0.,1.))
        with self.assertRaises(ValueError):vector({"extra":0},["required"])
        with self.assertRaises(ValueError):room_matrix({"a":[1,2,3]},["a"],2)

    def test_candidate_thermal_identity(self):
        n=2;values={v:np.zeros(n) for v in FOCAL_ZONE_NAMES}
        values.update(current_K=np.array([293.,294.]),idle_K=np.array([293.2,294.1]),gain=np.array([.3,.4]),
                      memory=np.array([.8,.85]),candidate_air=np.array([.4,.8]))
        for c,off in ((0,-.02),(1,.02)):
            supply=np.array([289.,290.]);rh=np.array([.2,.3]);intercept=values["candidate_air"]*supply+rh
            nxt=(values["idle_K"]+off+values["gain"]*intercept)/(1+values["gain"]*values["candidate_air"])
            values.update({f"next_K_c{c}":nxt,f"free_next_K_c{c}":values["idle_K"]+off+values["memory"]*(nxt-values["current_K"]),
                           f"net_heat_kw_c{c}":intercept-values["candidate_air"]*nxt,f"reheat_kw_c{c}":rh,f"supply_K_c{c}":supply})
        whole=np.zeros((3,len(BUILDING_ZONE_NAMES)));whole[:2,BUILDING_ZONE_NAMES.index("focal_ahu")]=1.
        row=dict(**FEATURE_SCHEMA,global_features=[0.]*len(GLOBAL_NAMES),candidate_features=[0.]*len(CANDIDATE_NAMES),
                 building_zone_count=3,focal_zone_count=n,building_zone_features=whole.tolist(),
                 focal_zone_features=room_matrix(values,FOCAL_ZONE_NAMES,n),remaining_steps=48,horizon_steps_end=48)
        verify_forecast(row)
        row["focal_zone_features"][0][FOCAL_ZONE_NAMES.index("next_K_c0")]+=1
        with self.assertRaises(ValueError):verify_forecast(row)

    def test_predeclared_groups_and_sampling(self):
        rows=read_manifest(HERE/"manifest.tsv")
        train=[r for r in rows if r["split"]=="train"];blind=[r for r in rows if r["split"]=="holdout"]
        self.assertEqual(len(train),10);self.assertEqual(len(blind),6)
        self.assertEqual(sum(r["pair_panel"]=="1" for r in train),6)
        self.assertEqual({r["generator_seed"] for r in train if r["generator_seed"]},{"701","702"})
        self.assertEqual({r["generator_seed"] for r in blind if r["generator_seed"]},{"904"})
        self.assertEqual(len({(r["scenario"],r["start"]) for r in rows}),len(rows))
        dev_city={r["scenario"].split("/")[1].split("_")[0] for r in train}
        dev_build={r["scenario"].split("/")[0] for r in train}
        self.assertEqual(sum(r["scenario"].split("/")[0] not in dev_build for r in blind),4)
        self.assertEqual(sum(r["scenario"].split("/")[1].split("_")[0] not in dev_city for r in blind),4)
        old_cases=[]
        for c in (2,3,4,5):old_cases.extend(read_manifest_compat(HERE.parent/f"campaign{c}/manifest.tsv"))
        self.assertFalse({(r["scenario"],r["start"]) for r in rows}&set(old_cases))
        p=stratified(list(range(5)),random.Random("locked"))
        self.assertEqual(len(p),2);self.assertIn(p[0][0],range(3));self.assertIn(p[1][0],range(3,5))
        self.assertEqual(p[0][2],1/3);self.assertEqual(p[1][2],.5)

    def test_patch_native_ast(self):
        # The default actual notebook is used when present; test is pure parsing.
        repo=Path("/tmp/v68-value-repo")
        nb=repo/"Co_Kaggle/g8/submissions/submission-nb - Version 68.ipynb"
        if not nb.is_file():self.skipTest("local pinned checkout not supplied")
        s="".join(next(c for c in json.loads(nb.read_text())["cells"] if c.get("cell_type")=="code" and "class TransferPolicy(" in "".join(c["source"]))["source"])
        out=_patch_text(s)
        ast.parse(out)
        self.assertEqual(out.count("self._dense_context_probe(locals())"),1)
        self.assertEqual(out.count("self._dense_final_probe(locals())"),1)
        self.assertEqual(out.count("self._dense_first_proxy = {"),1)

def read_manifest_compat(path):
    import csv
    with path.open() as f:return [(r["scenario"],r["start"]) for r in csv.DictReader(f,delimiter="\t")]

if __name__=="__main__":unittest.main()
