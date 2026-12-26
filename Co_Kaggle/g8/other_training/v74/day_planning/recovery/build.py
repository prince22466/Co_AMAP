from pathlib import Path
import os
import hashlib,json
D=Path(__file__).parent
joint=Path(os.environ['RECOVERY_JOINT_NOTEBOOK'])
assert hashlib.sha256(joint.read_bytes()).hexdigest()=='9ec676c9821a48e0c33fcf4c4333aa22180df972fad208c897e09c9a7b2ed8ee'
for climate in ['fairbanks','phoenix','singapore']:
 for mode in ('pre','both'):
  ck=json.loads((D/(climate+'.json')).read_text());d=json.loads(joint.read_text());add='\n\nDAYRX='+repr(ck)+'\nDAYRX_POST='+str(mode=='both')+'\n'+(D/'overlay.py').read_text();d['cells'][1]['source']=(''.join(d['cells'][1]['source'])+add).splitlines(keepends=True)
  d['cells'][0]['source']=['# Experimental causal thermal recovery timing\n','Whole-climate-excluded FIT model; not performance-qualified.\n']
  compile(''.join(d['cells'][1]['source']),'nb','exec');(D/mode).mkdir(exist_ok=True);(D/mode/(climate+'.ipynb')).write_text(json.dumps(d)+'\n')
