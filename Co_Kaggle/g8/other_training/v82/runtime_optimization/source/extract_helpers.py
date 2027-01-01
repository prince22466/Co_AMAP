"""Extract audited original helper source from the frozen notebook for tests."""
import argparse,ast,base64,json,lzma
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('notebook',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
a.out.mkdir(exist_ok=True,parents=True)
n=json.loads(a.notebook.read_bytes());boot=''.join(n['cells'][1]['source'])
v=next(ast.literal_eval(x.value) for x in ast.parse(boot).body if isinstance(x,ast.Assign) and isinstance(x.targets[0],ast.Name) and x.targets[0].id=='_v81_source' and isinstance(x.value,ast.Constant))
src=lzma.decompress(base64.b85decode(v)).decode()
(a.out/'frozen.source.py').write_text(src)
for x in ast.parse(src).body:
 if isinstance(x,ast.Expr) and isinstance(x.value,ast.Call) and isinstance(x.value.func,ast.Name) and x.value.func.id=='_v81_install_helper':
  name,body=map(ast.literal_eval,x.value.args[:2]);(a.out/(name+'.py')).write_text(body)
