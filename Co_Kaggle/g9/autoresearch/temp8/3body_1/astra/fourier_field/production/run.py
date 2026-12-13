"""One preregistered n82 production: 3 matched seeds, identical grid/budget and true-unit rounding."""
import sys,json,time,csv,hashlib
from pathlib import Path
src=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(src))
from pressure import *
from autoresearch.common.metric_v20 import evaluate_single_puzzle as metric
import pandas as pd
def verify(f):
 rs=list(csv.DictReader(open(f)));r={}
 for tag,k in [('raw',None),('round_trip','round_trip'),('default',None)]:
  arr=rs if tag=='raw'else pd.read_csv(f,float_precision=k).astype(str).to_dict('records')
  _,_,s,msg=metric(len(rs),[dict(a,square_id=str(i))for i,a in enumerate(arr)])
  if msg!='ok':raise ValueError((f,tag,msg))
  r[tag]=s
 return r
def main():
 t=time.time();n=82;L=9.529;o=Press(L,12,8);records=[]
 for seed in range(3):
  for m in ['cold','grow']:
   v,l=o.anneal(n,742+seed,m,250);w,d=decode(o,v,seed,cap=1600,nt=3);q,wt,ids=candidates(o,v,1600)
   tag=f'{m}_{seed}';np.savetxt(tag+'.csv',w,delimiter=',',header='x,y,angle',comments='',fmt='%.17g')
   # Save weighted pose support for independent integer rounding lower certificate.
   keep=np.rint(wt*1e7).astype(np.int64)>0;ww=np.rint(wt[keep]*1e7).astype(np.int64)
   with open(tag+'_weights.csv','w')as fp:
    wr=csv.writer(fp);wr.writerow(['x','y','angle','mass']);wr.writerows([[*map(lambda a:format(a,'.17g'),p),int(t)]for p,t in zip(q[keep],ww)])
   ds=dict(seed=742+seed,method=m,full_inverse=1/float((v*o.mu(v)).sum()),metrics=d,trace=l,routes=verify(tag+'.csv'),sha=hashlib.sha256(Path(tag+'.csv').read_bytes()).hexdigest())
   records.append(ds);Path('raw.json').write_text(json.dumps(records,indent=2));print(seed,m,d,ds['routes']['raw'],round(time.time()-t,1),flush=True)
if __name__=='__main__':main()
