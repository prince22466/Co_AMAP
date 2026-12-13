"""No target or donor poses on this path. All starts generated from seed and count."""
from kernel import *
from pathlib import Path
import sys,json,time,hashlib
from refit import refit
from choose import align
from transfer_patch import serialize,verify
from transfer import length
from decimal import Decimal as DD
def seed(n,H,k):
 r=np.random.default_rng(1801105+1000*n+k)
 if k%2:return np.c_[r.uniform(-H*.39,H*.39,(n,2)),r.uniform(-P/4,P/4,n)]
 m=int(np.ceil(np.sqrt(n)));x,y=np.meshgrid(np.linspace(-.43,.43,m)*H,np.linspace(-.43,.43,m)*H);X=np.c_[x.ravel(),y.ravel()];i=r.permutation(len(X))[:n];return np.c_[X[i]+r.normal(0,.11,(n,2)),r.uniform(-P/4,P/4,n)]
def safe(q,H):
 p=align(q);rt=refit(p,H+3,1.,clearance=1.5e-7)
 if rt is None:return None,None
 v,w=rt;b=serialize(w);ck=verify(b,len(w))
 if any(t['reason']!='ok' for t in ck.values()):return None,None
 return max(DD(t['side']) for t in ck.values()),(b,ck)
def main(o,mode):
 (o/f'cold_{mode}.jsonl').write_text('');lib=getlib(o);summary=[];gates=[(5,2.77,1000,8),(11,3.92,1700,8),(18,4.90,2400,8)]
 for n,H,steps,count in gates:
  best=None;res=[]
  for k in range(count):
   q=seed(n,H,k);t=time.monotonic();w,stats,tr=kernel(lib,q,H,mode,steps);sc,bck=safe(w,H)
   r=dict(n=n,k=k,side_target=H,mode=mode,seed=hashlib.sha256(serialize(q)).hexdigest(),steps=stats[0],best_it=stats[1],best_shadow_pair=stats[3],best_shadow_wall=stats[4],max_replica_rms=stats[7],valid=sc is not None,side=str(sc) if sc else None,gate=bool(sc and sc<=DD(str(H))),trace=tr.tolist(),elapsed=time.monotonic()-t)
   if sc is not None and (best is None or sc<best[0]):
    best=sc,k;bs,ck=bck;(o/f'coldbest_{mode}_{n}.csv').write_bytes(bs);r['newbest']=dict(sha256=hashlib.sha256(bs).hexdigest(),v20=ck)
   with (o/f'cold_{mode}.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
   res.append(r)
  z=dict(n=n,H=H,count=count,passed=sum(r['gate'] for r in res),valid=sum(r['valid'] for r in res),best=None if best is None else [str(best[0]),best[1]],prehard_passed=int(sum(max(t['best_shadow_pair'],t['best_shadow_wall'])<4e-9 for t in res)));summary.append(z);(o/f'cold_summary_{mode}.json').write_text(json.dumps(summary,indent=2));print(mode,z,flush=True)
if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]))
