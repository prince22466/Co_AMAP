import json
from pathlib import Path
p=Path(__file__).parent;(p/'wait').mkdir(exist_ok=True)
for f in (p/'interval').glob('*.ipynb'):
 d=json.loads(f.read_text());w=json.loads((p/(f.stem+'.wait.json')).read_text());s=''.join(d['cells'][1]['source'])+'\nWAITMODEL='+repr(w)+'\n'+(p/'wait.py').read_text();compile(s,'nb','exec');d['cells'][1]['source']=s.splitlines(keepends=True);(p/'wait'/f.name).write_text(json.dumps(d)+'\n')
