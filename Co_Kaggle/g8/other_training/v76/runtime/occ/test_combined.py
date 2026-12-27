"""Reproducible unified entry-point comparison for the three occupancy patches."""
import copy, json, os, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from patch_occ import patch_source as band
from patch_transition import patch_source as tri
from patch_sparse import patch_source as compact
import test_patch_occ as t
def all_patches(s):return compact(tri(band(s)))
class CombinedTests(unittest.TestCase):
 def test_original_fixtures_against_all_patches(self):
    m=t.load(all_patches(t.src),'occ_full_v76')
    with patch.object(t,'new',m),patch.object(t,'patch_source',all_patches):
        r=unittest.TestResult()
        unittest.defaultTestLoader.loadTestsFromTestCase(t.Tests).run(r)
        self.assertTrue(r.wasSuccessful(),r.failures+r.errors)
 @unittest.skipUnless(os.environ.get('CO_AMAP_REPO'),'requires repository and gymnasium')
 def test_wide_occupied_official_gateway(self):
    sys.path.insert(0,str(t.HERE.parents[2]/'v75'))
    import benchmark_combined
    with tempfile.TemporaryDirectory(dir=t.HERE) as tmp:
        doc=copy.deepcopy(t.nb)
        for cell in doc['cells']:
            if cell['cell_type']=='code' and 'class V72TrajectoryBackend' in ''.join(cell['source']):
                cell['source']=all_patches(t.src).splitlines(keepends=True)
        f=Path(tmp)/'candidate.ipynb';f.write_text(json.dumps(doc))
        res=benchmark_combined.run(t.BASE,f,52,52,range(95,105))
        self.assertEqual(res['paired_exact_actions'],10);self.assertEqual(res['learned_supported_steps'],10)
if __name__=='__main__':unittest.main(verbosity=2)
