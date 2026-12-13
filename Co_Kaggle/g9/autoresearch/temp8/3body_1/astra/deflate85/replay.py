import os,sys,math,csv,json,hashlib
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal as D
from functools import lru_cache
import numpy as np,pandas as pd
from autoresearch.common.metric_v20 import evaluate_single_puzzle as metric
from search import generate,read,SCALE,L
def need(x,m):
 if not x:raise ValueError(m)
A=10**6;Z=9733000
@lru_cache(None)
def axes(t):
 a=F(t);need(abs(a)<1,'taylor range')
 c=sum((-1)**k*a**(2*k)/math.factorial(2*k)for k in range(9));s=sum((-1)**k*a**(2*k+1)/math.factorial(2*k+1)for k in range(9))
 return round(A*c),round(A*s)
def score(rows,tag):
 f=Path(tag);out={}
 for mode in ('raw','round_trip','default'):
  rs=rows if mode=='raw' else pd.read_csv(f,float_precision='round_trip'if mode=='round_trip'else None).astype(str).to_dict('records')
  _,_,s,msg=metric(len(rs),[dict(r,square_id=str(i))for i,r in enumerate(rs)]);need(msg=='ok',msg);out[mode]=s
 return out
def cap(tag,rows,half):
 cert=np.array(json.loads(Path(tag+'_dual.json').read_text()));need(cert.ndim==2 and cert.shape[1]==3 and cert.dtype.kind=='i','integer weights');px,py,mass=cert.T
 need(((px>=0)&(px<10*A)&(py>=0)&(py<10*A)&(mass>0)&(mass<=2*A)).all(),'out of range');cost=int(mass.sum());mm=cost;used=0
 for r in rows:
  if tag=='center'and int(r['kind'])!=0:continue
  x,y,c,s=round(F(r['x'])*A),round(F(r['y'])*A),*axes(r['angle']);need(-2*A<x<12*A and -2*A<y<12*A,'center')
  h=half*(abs(c)+abs(s)-2)
  if (min(x,y,Z-x,Z-y)+1)*A<h:continue
  # Center rounding <1um, unit-vector component error <1 ppm via rational
  # Taylor bound. Each dot-product error < 30 microns in these coordinate ranges.
  dx,dy=px-x,py-y
  ok=np.maximum(abs(dx*c+dy*s),abs(dy*c-dx*s))+29*A<half*A
  coverage=int(mass[ok].sum());need(coverage>0,'uncovered geometry');mm=min(mm,coverage);used+=1
 return dict(feasible_overcover=used,marker_count=len(mass),weight_sum=cost,min_cover=mm,upper=cost//mm)
def main(path):
 need(hashlib.sha256(path.read_bytes()).hexdigest()=='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616','wrong input')
 rr=lambda s:list(csv.DictReader(open(s)));rows=rr('all875.csv')
 orig=generate(read(path),L,margin=-1000);rarr=np.array([[float(r[k])for k in ('x','y','angle','microtile','kind')]for r in rows]);need(np.allclose(orig,rarr,atol=2e-14,rtol=0)and len(rows)==875,'changed inventory')
 certs={t:cap(t,rows,h)for t,h in [('center',500000),('joint',500000),('guard',475000)]}
 need([certs[k]['upper']for k in ('center','joint','guard')]==[50,73,75],'cap mismatch')
 actual={};keys=lambda r:tuple(r[k]for k in ('x','y','angle','microtile','kind'));pool={keys(r)for r in rows};bins={}
 incl=rr('all.csv');need(all(keys(r)in pool for r in incl),'pool');arr=np.array([[float(r[k])for k in ('x','y','angle')]for r in incl]);q=np.c_[arr[:,:2],np.cos(4*arr[:,2]),np.sin(4*arr[:,2])]
 for eps in (1e-10,1e-7,1e-4):bins[str(eps)]=len(np.unique(np.rint(q/eps).astype(np.int64),axis=0))
 for tag in ('center','joint'):
  f=tag+'.csv';r=rr(f);need(all(keys(t)in pool for t in r),'witness inventory');actual[tag]=dict(n=len(r),routes=score(r,f))
 # 3x4 microgrid: pinned exact solver-free fixtures. The two retained center sites
 # are separated by only .70712 (<1), so center-only maximum exactly 1.
 toy=np.array([[i,j,0.]for i in range(3)for j in range(4)]);wh=[3*SCALE+.0001,4*SCALE+.0001];base=generate(toy,20,wh)
 cc=base[base[:,4]==0];need(len(cc)==2 and np.linalg.norm(cc[1,:2]-cc[0,:2])<1,'toy center cap');ctrl={}
 for name,lst in [('c',[(5,0)]),('j',[(0,4),(3,3),(5,4)])]:
  s=np.vstack([base[(base[:,3]==j)&(base[:,4]==k)][0]for j,k in lst]);f='toy_'+name+'.csv';np.savetxt(f,s[:,:3],header='x,y,angle',delimiter=',',comments='',fmt='%.17g');ctrl[name]=dict(n=len(s),routes=score(rr(f),f))
 counts={1,3,84,85,175,*[o['n']for o in actual.values()]};g={}
 for row in csv.DictReader(open(path)):
  n=int(row['n'])
  if n in counts:g.setdefault(n,[]).append(row)
  if n>max(counts):break
 old={}
 for n in sorted(counts):
  if n not in g:old[n]=str(math.ceil(math.sqrt(n)))
  else:_,_,v,msg=metric(n,g[n]);need(msg=='ok','S13');old[n]=v
 for dd in [*actual.values(),*ctrl.values()]:dd['raw_gain_vs_S13']=str(D(old[dd['n']])-D(dd['routes']['raw']))
 return dict(scale=SCALE,target=L,retained_labels=len(incl),pose_bins=bins,baseline=old,dual=certs,actual=actual,toy_control=ctrl)
if __name__=='__main__':print(json.dumps(main(Path(sys.argv[1])),indent=2))
