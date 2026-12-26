from pathlib import Path
import numpy as np,json
from summarize import r3path,get
rows=[]
for p in sorted(Path('integrated').glob('tr-count*.json')):
    r=r3path(p.stem)
    if r and r.exists():rows.append(get(p,r))
if rows:
 B=np.array([r['segments']['full']['base'] for r in rows]);D=np.array([r['segments']['full']['delta'] for r in rows])
 Path('integrated-vs-r3.json').write_text(json.dumps(dict(cases=rows,pct=(100*D.sum(0)/B.sum(0)).tolist(),terms_order=['energy','carbon','comfort','loss']),indent=2)+'\n')
 print('versus R3',100*D.sum(0)/B.sum(0))
