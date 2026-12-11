"""Frozen n38 cold test. Never opens S13, any owned layouts, or archive."""
from cold import *
def main(o,mode):
 lib=getlib(o);out=[];best=None;n=38;H=6.8;t=time.monotonic()
 for k in range(40):
  x=seed(n,H,k);w,stats,tr=pressure(lib,x,H,7.45 if mode else H,.4 if mode else 0.,5600);sc,bck=safe(w,H)
  r=dict(k=k,start=hashlib.sha256(serialize(x)).hexdigest(),steps=int(stats[0]),best_it=int(stats[1]),pair=float(stats[3]),wall=float(stats[4]),edges=int(stats[8]),side=None if sc is None else str(sc),pass_target=bool(sc and sc<=DD('6.80')))
  if sc is not None and (best is None or sc<best[0]):
   best=sc,k;bs,ck=bck;(o/f'pressurebest_{mode}.csv').write_bytes(bs);r['newbest']=dict(v20=ck,sha=hashlib.sha256(bs).hexdigest());(o/f'pressurebest_{mode}_trace.json').write_text(json.dumps(tr.tolist()))
  out.append(r);z=dict(n=n,strict=H,count=len(out),seed_basis='no donor/source coordinates',success=sum(i['pass_target'] for i in out),converged_without_hard_fit=sum(max(i['pair'],i['wall'])<4e-9 for i in out),best=[str(best[0]),best[1]],rows=out,wall_seconds=time.monotonic()-t);(o/f'pressure_{mode}.json').write_text(json.dumps(z,indent=2))
  if k%10==9:print(mode,k,z['success'],z['best'],z['wall_seconds'],flush=True)
if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]))
