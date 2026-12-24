"""Reproduce the two separately frozen controller changes on the same V68 core."""
import ast,hashlib,json,sys,subprocess
from pathlib import Path
w=Path(__file__).parent
x=(w/'equal3.py').read_bytes(); y=(w.parent/'tank_hold'/'tank_hold.py').read_bytes()
sha=lambda b:hashlib.sha256(b).hexdigest()
assert sha(x)=='8db0130ae7abc6165392f785bc9dbf97d08ef33f4a5b2773a2961ed124071d44'
assert sha(y)=='441fbdb5daff8b122c37f61a40d978d7dc39c3810070d7d8175c8cda88e10e10'
def methods(b):
 m=ast.parse(b.decode());c,=[i for i in m.body if isinstance(i,ast.ClassDef)];assert c.name=='AdaptiveBuildingActor'
 return [f.name for f in c.body if isinstance(f,ast.FunctionDef)]
assert methods(x)==['dispatch'];assert set(methods(y))=={'reset','apply','_water_supply_command'}
(w/'equal3_hold.py').write_bytes(x+b'\n\n'+y)
# Also package the identical hold-only source for artifact comparisons; no extra worker is launched.
(w/'hold_only_frozen.py').write_bytes(y)
for nm in ('equal3_hold','hold_only_frozen'):
 subprocess.run([sys.executable,str(w/'make.py'),nm],check=True)
d=dict(inverse_sha=sha(x),tank_sha=sha(y),inverse_methods=methods(x),tank_methods=methods(y),equal3_hold_ipynb_sha=sha((w/'equal3_hold.ipynb').read_bytes()),hold_only_ipynb_sha=sha((w/'hold_only_frozen.ipynb').read_bytes()))
(w/'factorial_lock.json').write_text(json.dumps(d,indent=2));print(json.dumps(d))
