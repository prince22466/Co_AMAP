import os
import sys,json,hashlib
from pathlib import Path
w=Path(__file__).parent
b=Path(os.environ['CO_AMAP_ROOT'])/'Co_Kaggle/g8/submissions/submission-nb - Version 68.ipynb'
assert hashlib.sha256(b.read_bytes()).hexdigest()=='88d8446e7c6e91ad6fab7f4fd1851f2ba98203404bd299df70f18d099e5dd13e'
d=json.loads(b.read_text());name=sys.argv[1]
src=(w/(name+'.py')).read_text()
policy=d['cells'][1];policy['source']=(''.join(policy['source'])+'\n\n'+src).splitlines(keepends=True)
compile(''.join(policy['source']),'<v70>','exec')
(w/(name+'.ipynb')).write_text(json.dumps(d,ensure_ascii=False,indent=1)+'\n')
