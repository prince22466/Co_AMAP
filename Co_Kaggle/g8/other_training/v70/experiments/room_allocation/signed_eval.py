import os
from pathlib import Path
import numpy as np,sys,json
from signed import *
from fit import fit,export,score
from make_candidate import ns
from types import SimpleNamespace
ns['signed_x']=signed_x;exec(Path('signed_runtime.py').read_text(),ns)
def collect(path,model):
 tr=np.load(path);f=tr['f']; y=tr['y'];N=y.shape[1];r=ns['RoomHeadcountBelief']();a=SimpleNamespace();ls=[];steps=0
 for t,xx in enumerate(f):
  people,hour,now=xx[0,:3];a.ctx_hod=hour;steps=steps+1 if now else 0
  a.departures=True if steps>=84 and people>0 and now else None
  q=r.step(a,bool(now),people,xx,model)
  if a.departures:
   for raw,target in zip(q,y[t]):ls.append((raw,target))
 return np.array(ls)
def summary(rows,threshold):
 m=rows[:,0]>threshold;truth=rows[:,1]==0
 return dict(flag=int(m.sum()),false=int((m&~truth).sum()),available=int(truth.sum()))
def model(A,paths):
 out={}
 for p,records in A.items():
  train=[q for k,qs in A.items() if k!=p for q in qs]
  m=fit([q[:3] for q in train])
  print('event',p, {int(s):score(m,[q[:3] for q in records if q[3]==s]) for s in (-1,1)})
  out[p]=collect(p,export(m))
 thresholds=[.90,.95,.975,.99,.995,.999,.9999,.99999,.999999]
 results={q:{p:summary(v,q) for p,v in out.items()} for q in thresholds}
 for q,v in results.items(): print(q,v)
 permitted=[q for q,dd in results.items() if all(z['flag']>0 and z['false']==0 for z in dd.values())]
 final_q=min(permitted,default=1.0)
 final=fit([r[:3] for R in A.values() for r in R]);M=export(final); Path('signed_model.json').write_text(json.dumps(M,separators=(',',':')));Path('signed_calib.json').write_text(json.dumps({'threshold':final_q,'cross':results},indent=2))
 src=Path('room_features.py').read_text()+Path('signed.py').read_text().split('def signed_x(')[1].split('def shared_extract')[0]
 # append only exact causal runtime, not offline dataset imports
 sx='def signed_x('+Path('signed.py').read_text().split('def signed_x(')[1].split('def shared_extract')[0]
 orig=Path('runtime.py').read_text();body=orig.split('class RoomDepartureBelief:')[0]+sx+Path('signed_runtime.py').read_text()+orig.split('def room_f(actor,now,people):')[1]
 # restore function header
 last=orig.split('def room_f(actor,now,people):')[1]
 body=orig.split('class RoomDepartureBelief:')[0]+sx+Path('signed_runtime.py').read_text()+'\ndef room_f(actor,now,people):'+last
 body=body.replace('self.room_departures=RoomDepartureBelief()', 'self.room_departures=RoomHeadcountBelief()')
 src=Path('room_features.py').read_text()+'\nV70_DEPARTURE_MODEL = '+repr(M)+'\nV70_VACANCY_Q = '+repr(final_q)+'\n'+body
 d=json.loads((Path(os.environ['CO_AMAP_ROOT'])/'Co_Kaggle/g8/submissions/submission-nb - Version 68.ipynb').read_bytes())
 for cell in d['cells']:
  if 'class TransferPolicy(' in ''.join(cell['source']):cell['source']=(''.join(cell['source'])+'\n'+src).splitlines(keepends=True)
 Path('overlay_signed.py').write_text(src);Path('candidate_signed.ipynb').write_text(json.dumps(d,indent=1)+'\n')
if __name__=='__main__':
 P=sys.argv[1:];A={p:shared_extract(p) for p in P};model(A,P)
