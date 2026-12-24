"""Reproduce the exact overlay notebook hashes from the verified native notebook."""
import sys,json,hashlib,os
from pathlib import Path
w=Path(__file__).parent
b=Path(os.environ['CO_AMAP_ROOT'])/'Co_Kaggle/g8/submissions/submission-nb - Version 68.ipynb'
exp={'v68':'88d8446e7c6e91ad6fab7f4fd1851f2ba98203404bd299df70f18d099e5dd13e',
     'equal2':'261754963cd21714f94701b27df93c7069143b91ed6c8f2f56e799e21b3179ca',
     'equal3':'ba985b04a306497c7fc5307c8fa026b366e3d48a50e98bf5f88f6b87a5f4c079',
     'equal3_hold':'bfcc4bfb88effa2941e4868371d69184dc70c44a739bf4bb414e2f3680b15004'}
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
assert sha(b)==exp['v68']
for arm in ('equal2','equal3','equal3_hold'):
 name=arm+'-frozen';d=json.loads(b.read_text());src=(w/(name+'.py')).read_text();p=d['cells'][1]
 p['source']=(''.join(p['source'])+'\n\n'+src).splitlines(keepends=True)
 compile(''.join(p['source']),'<v70>','exec')
 f=w/(name+'.ipynb');f.write_text(json.dumps(d,ensure_ascii=False,indent=1)+'\n');assert sha(f)==exp[arm]
 print(arm,sha(f))
