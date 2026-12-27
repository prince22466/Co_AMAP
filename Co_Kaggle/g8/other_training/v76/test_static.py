"""Verify the V76 artifact is a deterministic narrowly scoped derivative."""
import ast,json,os,unittest
from pathlib import Path
from build_notebook import render,sha,PARENT_SHA
from patch_snapshot import patch_source

class StaticTests(unittest.TestCase):
    def test_exact_published_parent_and_frozen_scope(self):
        old=Path(os.environ['V75_PUBLISHED_NOTEBOOK'])
        new=Path(os.environ['V76_NOTEBOOK'])
        self.assertEqual(sha(old.read_bytes()),PARENT_SHA)
        self.assertEqual(render(old),new.read_bytes())
        a,b=json.loads(old.read_bytes()),json.loads(new.read_bytes())
        self.assertEqual(a['metadata'],b['metadata'])
        self.assertEqual(a['cells'][2:],b['cells'][2:])
        old_code=''.join(a['cells'][1]['source'])
        new_code=''.join(b['cells'][1]['source'])
        self.assertEqual(patch_source(old_code),new_code)
        def weights(src):
            wanted={'V72_ARTIFACT','DAYRX','DAYRX_PRIOR'}
            return {st.targets[0].id:ast.dump(st.value,include_attributes=False)
                    for st in ast.parse(src).body if isinstance(st,ast.Assign)
                    and len(st.targets)==1 and isinstance(st.targets[0],ast.Name)
                    and st.targets[0].id in wanted}
        self.assertEqual(len(weights(old_code)),3)
        self.assertEqual(weights(old_code),weights(new_code))
if __name__=='__main__':
    unittest.main(verbosity=2)
