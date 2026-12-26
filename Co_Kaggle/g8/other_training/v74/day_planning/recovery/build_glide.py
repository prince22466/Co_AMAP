from pathlib import Path
import json
p=Path(__file__).parent;(p/'glide').mkdir(exist_ok=True)
for f in (p/'interval').glob('*.ipynb'):
 d=json.loads(f.read_text());s=''.join(d['cells'][1]['source'])+'\n'+(p/'glide.py').read_text();compile(s,'candidate','exec');d['cells'][1]['source']=s.splitlines(keepends=True);(p/'glide'/f.name).write_text(json.dumps(d)+'\n')
