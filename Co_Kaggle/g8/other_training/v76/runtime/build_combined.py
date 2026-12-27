"""Combine independent optimization patches onto exact V76; fail closed."""
import argparse, ast, hashlib, importlib.util, json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
EXPECTED='a3458551eb8a0c25d11746a58a72501852de02cf6273f0079f880efb6e82bc7c'
FILES=('occ/patch_occ.py','occ/patch_transition.py','occ/patch_sparse.py','selector/patch_selector.py','tank/patch_tank.py')
def sha(b):return hashlib.sha256(b).hexdigest()
def main():
 p=argparse.ArgumentParser()
 p.add_argument('--parent',type=Path,required=True)
 p.add_argument('--out',type=Path,required=True)
 p.add_argument('--only',choices=('occ','selector','tank'),action='append')
 a=p.parse_args()
 raw=a.parent.read_bytes()
 if sha(raw)!=EXPECTED:raise ValueError('parent mismatch')
 nb=json.loads(raw);cell=nb['cells'][1];src=''.join(cell['source']);patches={}
 for name in FILES:
  if a.only and name.split('/')[0] not in a.only:continue
  path=ROOT/name;spec=importlib.util.spec_from_file_location(path.stem,path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
  updated=mod.patch_source(src)
  if not isinstance(updated,str) or updated==src:raise ValueError(f'No change from {name}')
  ast.parse(updated);patches[name]=sha(path.read_bytes());src=updated
 cell['source']=src.splitlines(keepends=True)
 a.out.parent.mkdir(parents=True,exist_ok=True)
 if a.out.exists():raise FileExistsError(a.out)
 a.out.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n')
 a.out.with_suffix('.build.json').write_text(json.dumps(dict(parent_sha256=EXPECTED,output_sha256=sha(a.out.read_bytes()),patches=patches),indent=2))
if __name__=='__main__':main()
