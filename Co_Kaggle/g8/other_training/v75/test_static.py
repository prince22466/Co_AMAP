"""Verify exact parent and unchanged frozen payloads, relay, and deterministic build."""
import ast, json, os, unittest
from pathlib import Path
from build_notebook import render, PARENT_SHA, sha

class StaticTests(unittest.TestCase):
    def test_exact_rebuild_frozen_artifacts(self):
        base=Path(os.environ['V74_BASE_NOTEBOOK'])
        candidate=Path(os.environ['V75_NOTEBOOK'])
        self.assertEqual(sha(base.read_bytes()),PARENT_SHA)
        self.assertEqual(render(base),candidate.read_bytes())
        a=json.loads(base.read_bytes());b=json.loads(candidate.read_bytes())
        self.assertEqual(a['cells'][2],b['cells'][2]);self.assertEqual(a['metadata'],b['metadata'])
        def values(n):
            tree=ast.parse(''.join(n['cells'][1]['source']))
            wanted={'V72_ARTIFACT','DAYRX','DAYRX_PRIOR'}
            return {st.targets[0].id:ast.dump(st.value,include_attributes=False)
                    for st in tree.body if isinstance(st,ast.Assign) and len(st.targets)==1
                    and isinstance(st.targets[0],ast.Name) and st.targets[0].id in wanted}
        self.assertEqual(len(values(a)),3)
        self.assertEqual(values(a),values(b))

if __name__=='__main__':unittest.main(verbosity=2)
