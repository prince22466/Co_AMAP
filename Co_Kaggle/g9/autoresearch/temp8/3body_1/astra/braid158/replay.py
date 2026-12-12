import os,sys,math,csv,json,hashlib
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal as D
from functools import lru_cache
import pandas as pd
from autoresearch.common.metric_v20 import evaluate_single_puzzle as metric
def need(o,m):
 if not o:raise ValueError(m)
@lru_cache(None)
def axes(t):
 a=F(t);need(abs(a)<1,'taylor range');c=sum((-1)**k*a**(2*k)/math.factorial(2*k)for k in range(9));s=sum((-1)**k*a**(2*k+1)/math.factorial(2*k+1)for k in range(9));return ((c,s),(-s,c))
def contacts(rows,ij):
 p={(i,j):(F(r['x']),F(r['y']),axes(r['angle']))for r,(i,j)in zip(rows,ij)};gaps=[]
 for (i,j),(x,y,A) in p.items():
  for tgt,ok in [((i+1,j),j in(3,9)),((i,j+1),i in (4,8))]:
   if not ok or tgt not in p:continue
   u,v,B=p[tgt];dx=u-x;dy=v-y;need(max(abs(dx),abs(dy))<20,'delta')
   r=(1+abs(A[0][0]*B[0][0]+A[0][1]*B[0][1])+abs(A[0][0]*B[0][1]-A[0][1]*B[0][0]))/2
   dd=max(abs(ax*dx+ay*dy)for ax,ay in A+B);e=F('0.00000000001')
   # All directions use rational Taylor through 16/17, each error below 1/18!.
   # With |dx|,|dy|<20, e dominates projection/radius uncertainty.
   need(dd>r+e and dd+e<r*F('1.000001'),'unconfirmed near contact')
   gaps.append(float(dd-r))
 need(len(gaps)==48,'missing bond')
 return dict(bonds=len(gaps),minimum_projected_gap=min(gaps),maximum_projected_gap=max(gaps),sufficient_uniform_enlargement=1.000001)
def main(src):
 need(hashlib.sha256(src.read_bytes()).hexdigest()=='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616','wrong input')
 groups={};out={}
 for f in sorted(Path('.').glob('*.csv')):
  rs=list(csv.DictReader(open(f)));n=len(rs);groups[n]=[];rr={}
  for mode in ('raw','round_trip','default'):
   r=rs if mode=='raw'else pd.read_csv(f,float_precision='round_trip'if mode=='round_trip'else None).astype(str).to_dict('records')
   _,_,s,msg=metric(n,[dict(row,square_id=str(i))for i,row in enumerate(r)]);need(msg=='ok',f.name+msg);rr[mode]=s
  z=dict(n=n,routes=rr,sha256=hashlib.sha256(f.read_bytes()).hexdigest())
  if 'net_'in f.name or f.name.startswith('occupancy_'):
   mode=f.stem.split('_')[-1];ij=json.loads(Path('indices_'+mode+'.json').read_text())if f.name.startswith('occupancy_')else[(i,j)for i in range(13)for j in range(13)if i in (4,8)or j in (3,9)]
   z['contact_control']=contacts(rs,ij)
  out[f.name]=z
 groups[157]=[];groups[158]=[]
 for r in csv.DictReader(open(src)):
  n=int(r['n'])
  if n in groups:groups[n].append(r)
  if n>158:break
 old={}
 for n,g in groups.items():
  if g:_,_,s,msg=metric(n,g);need(msg=='ok','S13');old[n]=s
  else:old[n]=str(math.ceil(math.sqrt(n)))
 for z in out.values():z['own_raw_gain']=str(D(old[z['n']])-D(z['routes']['raw']))
 occ=json.loads(Path('occupancy.json').read_text());need(occ['turn']['count']==111 and occ['one']['count']==97,'occupancy')
 return dict(baseline=old,fixtures=out,backing=occ)
if __name__=='__main__':print(json.dumps(main(Path(sys.argv[1])),indent=2))
