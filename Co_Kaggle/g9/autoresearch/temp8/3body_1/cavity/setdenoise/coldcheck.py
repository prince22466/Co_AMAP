"""Frozen full-layout denoising on independent random sets, never reading target poses."""
from model import *
from cold import seed,safe,serialize,verify,getlib,pressure
from decimal import Decimal as DD
import time,statistics
def main(o,libdir,arm):
 weights=[np.load(o/f'weights_{i}.npz') for i in [0,1]];l=getlib(libdir);H=7.92;arr=[]
 for n in [50,53]:
  rows=[];best=None
  for k in range(400,424):
   t=time.perf_counter();q=seed(n,H,k);x=q.copy() if arm==2 else predict(weights[arm],q,H);x=proj(x,H,3);v,st,tr=pressure(l,x,H,H,0.,5600);ss,result=safe(v,H);win=bool(ss and ss<=DD('7.92'))
   data=dict(seed=k,seed_kind='uniform' if k%2 else 'jittered grid',source=hashlib.sha256(serialize(q)).hexdigest(),divide_calls=int(st[0]),shadow_pair=st[3],shadow_wall=st[4],strict=win,side=str(ss) if ss else None,time=time.perf_counter()-t)
   if ss is not None and (best is None or ss<best[0]):
    best=ss,k;bs,ck=result;(o/f'coldbest_{arm}_{n}.csv').write_bytes(bs);data['newbest']=dict(sha256=hashlib.sha256(bs).hexdigest(),v20=ck)
   rows.append(data);z=dict(n=n,arm=arm,rows=rows,count=len(rows),pass_target=sum(t['strict'] for t in rows),legal=sum(t['side'] is not None for t in rows),median=str(statistics.median(DD(t['side']) for t in rows if t['side'])),best=[str(best[0]),best[1]]);(o/f'cold_{arm}.json').write_text(json.dumps(arr+[z],indent=2))
   if k%8==7:print(arm,n,k,z['pass_target'],z['best'],flush=True)
  arr.append(z)
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
