import os,sys,math,json,csv,hashlib
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal as D
from functools import lru_cache
import pandas as pd
from collections import Counter
from autoresearch.common.metric_v20 import evaluate_single_puzzle as metric
Q=10**36
def need(o,m):
 if not o:raise ValueError(m)
def route(f):
 rr=list(csv.DictReader(open(f)));r={}
 for label,mode in [('raw',None),('round_trip','round_trip'),('default',None)]:
  rs=rr if label=='raw'else pd.read_csv(f,float_precision=mode).astype(str).to_dict('records');_,_,s,msg=metric(len(rs),[dict(z,square_id=str(i))for i,z in enumerate(rs)]);need(msg=='ok',f'{f} {msg}');r[label]=s
 return r
@lru_cache(None)
def trig(sa):
 a=F(sa);need(abs(a)<5,'Taylor range');cs=[]
 for bias in (0,1):
  cs.append(round(Q*sum((-1)**k*a**(2*k+bias)/math.factorial(2*k+bias)for k in range(40))))
 need(F(5)**80/math.factorial(80)<F(1,10**58),'Taylor bound');return cs
def verify_mesh(f,ts):
 rr=list(csv.DictReader(open(f)));n=len(rr);T=ts['triangles'];L=F(ts['box']);off=F(ts['origin_shift']);C=Counter();K=4+4*n;fv=[*T,*[[4+4*i,5+4*i,6+4*i]for i in range(n)],*[[4+4*i,6+4*i,7+4*i]for i in range(n)]];need(len(T)==6*n+2 and set(x for t in fv for x in t)==set(range(K)),'face/vertex count')
 for fac in fv:
  need(len(fac)==3 and len(set(fac))==3,'simple triangles')
  for a,b in zip(fac,fac[1:]+fac[:1]):C[a,b]+=1
 need(all(v==1 for v in C.values())and {z for z in C if z[::-1]not in C}=={(0,1),(1,2),(2,3),(3,0)},'oriented boundary')
 W=round(Q*L);V=[(-W//2,-W//2),(W//2,-W//2),(W//2,W//2),(-W//2,W//2)]
 for r in rr:
  x=round((F(r['x'])-off)*Q);y=round((F(r['y'])-off)*Q);c,s=trig(r['angle'])
  for i,j in [(-1,-1),(1,-1),(1,1),(-1,1)]:V.append((x+(i*c-j*s)//2,y+(i*s+j*c)//2))
 need(all(abs(x)<=5*Q and abs(y)<=5*Q for x,y in V),'det domain');lo=None
 for i,j,k in fv:
  x,y=V[i];a,b=V[j];c,d=V[k];z=(a-x)*(d-y)-(c-x)*(b-y)-400*Q;lo=z if lo is None or z<lo else lo
 need(lo>0,'nonpositive face area '+str(f));return float(F(lo,Q*Q))
def create_end():
 import numpy as np
 from mesh import cdt,micro
 out={}
 for f in [*sorted(Path('n11').glob('*.csv')),*sorted(Path('n18').glob('*.csv'))]:
  q=np.genfromtxt(f,delimiter=',',names=True);xy=np.c_[q['x'],q['y']];a=q['angle'];h=.5*(abs(np.cos(a))+abs(np.sin(a)));w=int(math.ceil(1e8*(np.max(xy+h[:,None])+.002)))/1e8;ofs=w/2-.001;p=np.c_[xy-ofs,a];out[f.as_posix()]=dict(box=str(w),origin_shift=str(ofs),triangles=cdt(p,w).tolist())
 Path('end_meshes.json').write_text(json.dumps(out));Path('control.json').write_text(json.dumps(micro()))
def main(src):
 need(hashlib.sha256(src.read_bytes()).hexdigest()=='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616','S13');bases={}
 for r in csv.DictReader(open(src)):
  n=int(r['n'])
  if n>18:break
  if n in (11,18):bases.setdefault(n,[]).append(r)
 ee=json.load(open('end_meshes.json'));out={}
 for n,L in [(11,D('3.98')),(18,D('4.98'))]:
  dd=Path(f'n{n}');tr=json.loads((dd/'traces.json').read_text());need(len(tr)==24,'size budget');arms={}
  for a in ('fixed','remesh'):
   z=[t for t in tr if t['arm']==a];need([t['seed']for t in z]==list(range(4101,4113)),'seed set')
   files=[dd/f"{a}_{t['seed']}.csv"for t in z];r=[route(f)for f in files];m=min(range(len(r)),key=lambda i:D(r[i]['raw']));mins=[verify_mesh(f,ee[f.as_posix()])for f in files];need(all(t['paid_steps']==80 for t in z),'equal budget')
   arms[a]=dict(best=r[m],best_seed=z[m]['seed'],under_gate=sum(all(D(j)<L for j in rr.values())for rr in r),accepted=len(r),all_raw=[rr['raw']for rr in r],min_certified_padded_double_area=min(mins),count_connectivity_changes=sum(t['connectivity_changes']for t in z),min_initial_side=min(t['start_side']for t in z),max_initial_side=max(t['start_side']for t in z))
  _,_,s,msg=metric(n,bases[n]);need(msg=='ok','S13');out[n]=dict(n=n,L=str(L),baseline=s,arms=arms,better_pairs=sum(D(v)<D(w)for v,w in zip(arms['remesh']['all_raw'],arms['fixed']['all_raw'])))
 ctrl=json.load(open('control.json'));need(ctrl['frames']==65 and ctrl['fixed_lowest_oriented_double_area']<-4 and ctrl['remeshed_lowest_oriented_double_area']>.3,'control');return dict(control=ctrl,calibration=out)
if __name__=='__main__':
 if '--gen'in sys.argv:create_end()
 print(json.dumps(main(Path(sys.argv[1])),indent=2))
