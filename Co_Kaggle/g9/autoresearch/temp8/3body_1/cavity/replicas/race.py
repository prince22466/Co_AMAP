"""Fixed work race: many starts/short trajectories and full DM formula. New cold poses only."""
from cold import *
def main(o,mode):
 lib=getlib(o);rows=[];counts=[(11,3.92,44,2600),(18,4.90,80,3300)]
 for n,H,num,it in counts:
  results=[];best=None;t0=time.monotonic();raw=0;wins=0
  for k in range(24,24+num):
   x=seed(n,H,k);w,stats,tr=kernel(lib,x,H,mode,it if mode!=2 else it//2,beta=.50 if mode==2 else .65);sc,bck=safe(w,H);success=bool(sc and sc<=DD(str(H)));wins+=success;raw+=int(max(stats[3:5])<4e-9)
   r=dict(n=n,k=k,start=hashlib.sha256(serialize(x)).hexdigest(),steps=int(stats[0]),pair=float(stats[3]),wall=float(stats[4]),side=None if sc is None else str(sc),pass_target=success)
   if sc is not None and (best is None or sc<best[0]):
    best=sc,k;bs,ck=bck;(o/f'racebest_{mode}_{n}.csv').write_bytes(bs);r['newbest']=dict(v20=ck,sha=hashlib.sha256(bs).hexdigest())
   results.append(r)
  z=dict(n=n,strict=H,count=num,divide_pass_budget=num*it,success=wins,converged_without_hard_fit=raw,best=[str(best[0]),best[1]],rows=results,wall_seconds=time.monotonic()-t0);rows.append(z);(o/f'race_{mode}.json').write_text(json.dumps(rows,indent=2));print(mode,n,wins,raw,best,z['wall_seconds'],flush=True)
if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]))
