"""Portable archive smoke checks, independent of Kaggle installations. Full controller behavior requires the replay below."""
from pathlib import Path
import json, hashlib, numpy as np
from types import SimpleNamespace
D=Path(__file__).parent
def check(flag,reason):
 if not flag:raise ValueError(reason)
def getday():
 scope={'np':np,'AdaptiveBuildingActor':object,'DAYRX_POST':True}
 scope['DAYRX']=json.loads((D/'models/phoenix.json').read_text())
 exec(compile((D/'overlay.py').read_text(),'recovery-overlay','exec'),scope)
 return scope['AdaptiveBuildingActor']()
def tests():
 for f in D.glob('*.py'):compile(f.read_text(),str(f),'exec')
 # Population history must not learn from a partial first day, a missing tick or future observations.
 actor=getday();actor._dayrx_tick=None;actor._dayrx_runs=[];actor._dayrx_seen=False;actor._dayrx_length=0;actor._dayrx_first=None
 for t in range(72,288*2+1):
  actor._v72_call_tick=t;actor._dayrx_obs(float(t%288==100))
 check(actor._dayrx_runs==[(1,100)],'partial day admission or missing complete day')
 actor._v72_call_tick=288*2+5;actor._dayrx_obs(0.);check(not actor._dayrx_runs,'gap retained old evidence')
 for c in ('phoenix','fairbanks','singapore'):
  a=json.loads((D/f'models/{c}.json').read_text())
  check(set(a['models'])=={str(h) for h in range(2,14)},'horizon tensor mismatch')
  for m in a['models'].values():check(len(m['w'])==len(a['features']) and np.isfinite(m['w']).all() and m['lo']<=0.<=m['hi'],'invalid calibration interval/weights')
  w=json.loads((D/f'models/{c}.wait.json').read_text());check(len(w['heads'])==10 and all(len(h['w'])==len(w['mu'])==len(w['features']) for h in w['heads']),'invalid timing CDF')
 general=D/'models/pooled_interval_research.ipynb';m=json.loads((D/'models/pooled.json').read_text())
 check(hashlib.sha256(general.read_bytes()).hexdigest()==m['sha256']=='a363f849498c4e70ce9a128f496cd12a2fb925cd83fbdbaa683f18a23aac2372','pooled model digest')
 source=json.loads(general.read_text());check(all(not c.get('outputs') for c in source['cells']),'saved output in exported notebook')
 env={};line=next(v for v in source['cells'][1]['source'] if v.startswith('DAYRX='));exec(line,{},env)
 check('2' in env['DAYRX']['models'] and all(str(h) in env['DAYRX']['models'] for h in range(2,14)),'runtime horizon keys missing')
 compile(''.join(source['cells'][1]['source']),str(general),'exec')
 check(not(set(m['groups']['train'])&set(m['groups']['calibration'])),'pooled calibration buildings overlapped')
 results=json.loads((D/'evidence/results.json').read_text())
 for mode,v in results.items():
  for case,rec in v['rows'].items():
   for side in ('baseline','candidate'):
    z=rec[side];check(abs(z['loss']-(z['comfort']+z['energy']+z['carbon']))<1e-8,'reward balance')
   check(rec['baseline_sha256']=='9ec676c9821a48e0c33fcf4c4333aa22180df972fad208c897e09c9a7b2ed8ee','parent lineage')
   check(rec['changed']<=2592,'action denominator')
 if 'post'in results and 'tr-count05' in results['post']['rows']:
  check(results['post']['rows']['tr-count05']['no_added_faults'],'unexpected storage fault')
 print('syntax, full-day history / discontinuity, artifact dimensions, multi-horizon confidence bounds, exact base lineage and reward reconciliation passed')
if __name__=='__main__':tests()
