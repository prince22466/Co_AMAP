"""Conservative cleanup checks using canonical fixture and organizer gateway."""
from pathlib import Path
import ast, hashlib, json, os, sys, unittest
import numpy as np
from clean_notebook import clean_notebook, DEAD_FUNCTIONS, DEAD_ASSIGNMENTS
HERE=Path(__file__).parent
ORIGINAL=Path(os.environ.get('V73_ORIGINAL',str(HERE.parent/'submission-nb - Version 73.ipynb')))
CLEAN=Path(os.environ.get('V73_CLEAN',str(HERE/'clean.ipynb')))
GATEWAY_TESTS=Path(os.environ.get('V73_TESTS',str(HERE.parent)))
sys.path.insert(0,str(GATEWAY_TESTS))
import test_planner as T
def src(path):
    notebook=json.loads(path.read_bytes())
    return notebook,''.join(notebook['cells'][1]['source'])
class CleanupTests(unittest.TestCase):
    def test_exact_reproducibility_and_artifact_unchanged(self):
        old,a=src(ORIGINAL);new,b=src(CLEAN)
        self.assertEqual(clean_notebook(ORIGINAL.read_bytes())[0], CLEAN.read_bytes())
        for k in old:
            if k!='cells':self.assertEqual(old[k],new[k])
        self.assertEqual(old['cells'][0],new['cells'][0])
        self.assertEqual(old['cells'][2],new['cells'][2])
        for k in old['cells'][1]:
            if k!='source':self.assertEqual(old['cells'][1][k],new['cells'][1][k])
        def artifact(raw):
            return [line for line in raw.splitlines() if line.startswith('V72_ARTIFACT=')]
        self.assertTrue(artifact(a));self.assertEqual(artifact(a),artifact(b))
    def test_active_global_binding_and_no_duplicate_imports(self):
        _,s=src(CLEAN); t=ast.parse(s)
        names=[n.name for n in t.body if isinstance(n,(ast.ClassDef,ast.FunctionDef))]
        self.assertFalse(DEAD_FUNCTIONS&set(names))
        assignments={n.targets[0].id:n for n in t.body if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name)}
        self.assertFalse(DEAD_ASSIGNMENTS&set(assignments))
        self.assertEqual(assignments['V72Backend'].value.id,'V72TrajectoryBackend')
        imports=[ast.dump(n,include_attributes=False) for n in t.body if isinstance(n,(ast.Import,ast.ImportFrom))]
        self.assertEqual(len(imports),len(set(imports)))
        self.assertTrue({'v72_sigmoid','v72_calibrate','v72_valid_total','v72_schedule_pair','v72_admission','softmax','V72FinalReliabilityInference','V72TrajectoryFinalReliabilityInference','V72TrajectoryBackend'}<=set(names))
    def test_official_entrypoint_and_causal_gateway_parity(self):
        with T.gateway(ORIGINAL,'old_clean') as a, T.gateway(CLEAN,'new_clean') as b:
            self.assertIs(b[2].V72Backend,b[2].V72TrajectoryBackend)
            self.assertEqual(a[2].V72_ARTIFACT,b[2].V72_ARTIFACT)
            water=350.;active=0;support=0
            for t in range(4*288):
                x=T.obs(t,water=water)
                aa=T.call(a,x.copy(),t==0);bb=T.call(b,x.copy(),t==0)
                T.parity(aa,bb)
                pa=a[0]._policy;pb=b[0]._policy
                x,y=pa.get_planning_intent(),pb.get_planning_intent()
                if x is None:self.assertIsNone(y)
                else:
                    support+=1
                    np.testing.assert_array_equal(x['urgency'],y['urgency'])
                self.assertEqual(pa.v73_planner_statistics,pb.v73_planner_statistics)
                active+=int(pb.actor._v73_planner_diag.get('active_target_rooms',0)>0)
                water=330.+20.*float(bb['continuous_action'][3])
            self.assertGreater(active,0);self.assertGreater(support,0)
            for x in [T.obs(4*288,water=water),T.obs(4*288+2,water=water,people=np.nan),T.obs(4*288+2,water=water),T.obs(0)]:
                T.parity(T.call(a,x.copy()),T.call(b,x.copy()))
if __name__=='__main__':unittest.main(verbosity=2)
