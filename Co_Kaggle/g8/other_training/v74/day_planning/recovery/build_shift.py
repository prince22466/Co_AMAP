import json
from pathlib import Path
D=Path(__file__).parent;(D/'shift').mkdir(exist_ok=True)
for climate in ['fairbanks','phoenix','singapore']:
 d=json.loads((D/'both'/(climate+'.ipynb')).read_text());s=''.join(d['cells'][1]['source']);a='first=float(np.quantile(ds[-5:],.25))-1.';assert s.count(a)==1;s=s.replace(a,a[:-2]+'2.')+'\n'+(D/'shift.py').read_text();compile(s,'nb','exec');d['cells'][1]['source']=s.splitlines(keepends=True);(D/'shift'/(climate+'.ipynb')).write_text(json.dumps(d)+'\n')
