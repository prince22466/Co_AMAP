"""Static source and exact-build tests; no data or simulator required."""
import ast, json, os, unittest
from pathlib import Path
from cleanup_notebook import clean_notebook, DEAD_FUNCTIONS, DEAD_ASSIGNMENTS, DEAD_METHODS, DEAD_ATTRIBUTES
ORIGINAL=Path(os.environ['V74_REVIEWED_NOTEBOOK'])
CLEANED=Path(os.environ['V74_CLEANED_NOTEBOOK'])
def cell(path):return ''.join(json.loads(path.read_bytes())['cells'][1]['source'])
class CleanupTests(unittest.TestCase):
 def test_exact_rebuild(self):
  raw,report=clean_notebook(ORIGINAL.read_bytes());self.assertEqual(raw,CLEANED.read_bytes());self.assertEqual(report['original_lines']-report['clean_lines'],288)
 def test_active_model_constants_unchanged(self):
  def assignments(path):
   t=ast.parse(cell(path));return {n.targets[0].id:ast.dump(n.value) for n in t.body if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name)}
  old,new=assignments(ORIGINAL),assignments(CLEANED)
  for k,v in old.items():
   if k in DEAD_ASSIGNMENTS:self.assertNotIn(k,new)
   else:self.assertEqual(new[k],v,k)
  self.assertTrue({'WEIGHTS','V72_ARTIFACT','DAYRX','DAYRX_PRIOR','V74_VACANCY_ENABLED','V74_SERVICE_ENABLED','V72_TRAJECTORY_WEIGHT_SHA'}<=new.keys())
 def test_pruned_symbols_and_public_methods(self):
  t=ast.parse(cell(CLEANED));compile(t,'cleaned','exec');defs={n.name for n in t.body if isinstance(n,(ast.ClassDef,ast.FunctionDef))};self.assertFalse(defs&DEAD_FUNCTIONS)
  current={(c.name,n.name) for c in t.body if isinstance(c,ast.ClassDef) for n in c.body if isinstance(n,ast.FunctionDef)}
  self.assertFalse(current&DEAD_METHODS);self.assertFalse(any(isinstance(n,ast.Attribute) and n.attr in DEAD_ATTRIBUTES for n in ast.walk(t)))
  self.assertTrue({('TransferPolicy','get_action'),('TransferPolicy','get_occupancy_prediction'),('TransferPolicy','get_planning_intent'),('V71TankSafety','report')}<=current)
  nb0,nb1=(json.loads(p.read_bytes()) for p in (ORIGINAL,CLEANED));self.assertEqual(nb0['cells'][2],nb1['cells'][2]);self.assertEqual(nb0['metadata'],nb1['metadata'])
if __name__=='__main__':unittest.main(verbosity=2)
