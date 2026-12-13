"""Fresh cold starts 8..23. Two small instances must cross predefined non-grid thresholds."""
from cold import *
def main(o,mode):
 lib=getlib(o);rlist=[]
 for n,H,steps in [(11,3.92,14000),(18,4.90,22000)]:
  best=None;res=[]
  for k in range(8,24):
   q=seed(n,H,k);w,stats,tr=kernel(lib,q,H,mode,steps);sc,bck=safe(w,H);rec=dict(k=k,shared_start=hashlib.sha256(serialize(q)).hexdigest(),steps=int(stats[0]),best_it=int(stats[1]),pair=float(stats[3]),wall=float(stats[4]),max_disagreement=float(stats[7]),side=None if sc is None else str(sc),pass_target=bool(sc and sc<=DD(str(H))))
   if sc is not None and (best is None or sc<best[0]):
    best=sc,k;bs,ck=bck;(o/f'holdoutbest_{mode}_{n}.csv').write_bytes(bs);rec['newbest']=dict(sha256=hashlib.sha256(bs).hexdigest(),v20=ck,trace=tr.tolist())
   res.append(rec)
  item=dict(n=n,strict=H,cap=steps,success=sum(k['pass_target'] for k in res),raw_converged=sum(max(t['pair'],t['wall'])<4e-9 for t in res),rows=res);rlist.append(item);(o/f'holdout_{mode}.json').write_text(json.dumps(rlist,indent=2));print(mode,n,item['success'],item['raw_converged'],best,flush=True)
if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]))
