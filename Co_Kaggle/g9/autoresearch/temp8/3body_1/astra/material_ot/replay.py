import os,sys,math,json,csv,hashlib
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal as D
from functools import lru_cache
import numpy as np,pandas as pd
from autoresearch.common.metric_v20 import evaluate_single_puzzle as metric
from alias_guard import main as alias_guard
def need(o,m):
 if not o:raise ValueError(m)
@lru_cache(None)
def h(s):
 a=F(s);need(abs(a)<2,'taylor range');c=sum((-1)**k*a**(2*k)/math.factorial(2*k)for k in range(18));t=sum((-1)**k*a**(2*k+1)/math.factorial(2*k+1)for k in range(18));return (abs(c)+abs(t))/2
def score(f,allow_reject=False):
 rr=list(csv.DictReader(open(f)));r={}
 for label,mode in [('raw',None),('round_trip','round_trip'),('default',None)]:
  rs=rr if label=='raw'else pd.read_csv(f,float_precision=mode).astype(str).to_dict('records');_,_,s,msg=metric(len(rs),[dict(z,square_id=str(i))for i,z in enumerate(rs)]);r[label]={'side':s,'reason':msg}
  need((msg!='ok')if allow_reject else (msg=='ok'),str(f)+msg)
 return dict(n=len(rr),sha256=hashlib.sha256(f.read_bytes()).hexdigest(),routes=r)
def crop(f,base):
 rr=list(csv.DictReader(open(f)));Q=10**9;eps=F(1,10**18);lo=[];hi=[]
 for r in rr:
  hw=h(r['angle'])-eps;xy=[F(r[k])for k in ('x','y')]
  lo.append([math.ceil((v-hw)*Q)for v in xy]);hi.append([math.floor((v+hw)*Q)for v in xy])
 lo=np.array(lo);hi=np.array(hi);P=[]
 # Any successful axis-parallel window may be shifted up/right to the smallest
 # included lower endpoints. Smaller inscribed projections cover true footprints
 # conservatively; ceil L to nanounits to overestimate feasible counts.
 xx,yy=np.meshgrid(np.unique(lo[:,0]),np.unique(lo[:,1]));xy=np.c_[xx.ravel(),yy.ravel()];left=(lo[None,:,:]>=xy[:,None,:]).all(2);off=(hi[None,:,:]-xy[:,None,:]).max(2)
 caps={}
 for k,s in sorted(base.items()):
  if k<=1 or k>31:continue
  t=math.ceil(F(s)*Q);ok=left&(off<=t);cap=int(ok.sum(1).max());caps[k]=cap
  if cap>=k:P.append(k)
 t=6*Q;caps6=int((left&(off<=t)).sum(1).max());return dict(max_contained_at_side_6=caps6,possible_own_count_gates=P)
def locks(f):
 rs=list(csv.DictReader(open(f)));out=[]
 for k in ('x','y'):
  vv=sorted([(F(r[k]),i)for i,r in enumerate(rs)]);z=min((vv[i+5][0]-vv[i][0],i)for i in range(len(vv)-5));span=z[0];b=F('0.41421356237309504880168872420969807856967187537694');need((1+b)**2<2,'sqrt2 lower bound')
  out.append(dict(axis=k,ids=[i for _,i in vv[z[1]:z[1]+6]],span=str(D(span.numerator)/D(span.denominator)),necessary_span_increase_gt=str(D((b-span).numerator)/D((b-span).denominator)),necessary_one_center_abs_move_gt=str(D((b-span).numerator)/D((b-span).denominator)/2)))
 return out
def main(src):
 need(hashlib.sha256(src.read_bytes()).hexdigest()=='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616','wrong input');gs={};base={}
 for r in csv.DictReader(open(src)):
  n=int(r['n'])
  if n>31:break
  gs.setdefault(n,[]).append(r)
 for n in range(1,32):
  if n in gs:_,_,s,msg=metric(n,gs[n]);need(msg=='ok','S13');base[n]=s
  else:base[n]=str(math.ceil(math.sqrt(n)))
 out={};cs={}
 for d in ['control','production']:
  for f in sorted(Path(d).glob('*.csv')):
   neg=f.stem.startswith('strip') and f.stem.endswith('_0');z=score(f,neg)
   if not neg:z['own_gain']=str(D(base[z['n']])-D(z['routes']['raw']['side']))
   out[f.as_posix()]=z
   if d=='production':cs[f.as_posix()]=crop(f,base)
 strip=json.loads(Path('control/strip.json').read_text());need(all(r['center_rms']<.02 and r['max_pen']==0 if r['inject']else r['center_rms']>1.0 and r['max_pen']>.1 for r in strip),'strip diagnostic')
 prod=json.loads(Path('production/raw.json').read_text());paired=[float(out[f'production/near_{i}.csv']['routes']['raw']['side'])-float(out[f'production/inject_{i}.csv']['routes']['raw']['side'])for i in range(6)]
 return dict(baseline=base,fixture_scores=out,paired_width_advantage=paired,strongest_locks=locks('production/inject_3.csv'),conditional_axis_crops=cs,alias_guard=alias_guard())
if __name__=='__main__':print(json.dumps(main(Path(sys.argv[1])),indent=2))
