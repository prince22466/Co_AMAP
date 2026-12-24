from pathlib import Path
import json,hashlib
w=Path(__file__).parent
x=(w/'parent-frozen.ipynb').read_bytes()
assert hashlib.sha256(x).hexdigest()=='d2dad1764bbc6a51b06e0da5f0d8b41591180698fccd805c3f79e2fb309c2008'
d=json.loads(x);p=d['cells'][1];p['source']=(''.join(p['source'])+'\n\n'+(w/'rejoin.py').read_text()).splitlines(keepends=True)
compile(''.join(p['source']),'<v70-rejoin>','exec')
nb=w/'rejoin.ipynb';nb.write_text(json.dumps(d,ensure_ascii=False,indent=1)+'\n')
print(hashlib.sha256(nb.read_bytes()).hexdigest())
