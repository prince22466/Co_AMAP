import json,csv,hashlib,sys,collections,math
from pathlib import Path
from decimal import Decimal
from autoresearch.common.metric_v20 import evaluate_single_puzzle as metric
import numpy as np,pandas as pd

def need(ok,msg):
 if not ok:raise ValueError(msg)
def readgroups(src,want):
 g=collections.defaultdict(list)
 with open(src) as f:
  for r in csv.DictReader(f):
   n=int(r['n']);
   if n in want:g[n].append(r)
   if n>max(want):break
 return g
def layouts(src):
 need(hashlib.sha256(Path(src).read_bytes()).hexdigest()=='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616','wrong incumbent');sides={};files=sorted(Path('.').glob('*_strict.csv'));ref=readgroups(src,{15,16,241,242,249});
 for n in [15,16,241,242,249]:
  if n in ref:_,_,s,reason=metric(n,ref[n]);need(reason=='ok','S13 rejected');sides[n]=s
  else:sides[n]=str(math.ceil(math.sqrt(n)))
 out=[]
 for fn in files:
  rows=[{'square_id':str(i),**r} for i,r in enumerate(csv.DictReader(fn.open()))];n=len(rows);_,_,s,reason=metric(n,rows);need(reason=='ok','bad decimal');p={}
  for key,prec in [('round_trip','round_trip'),('default',None)]:
   f=pd.read_csv(fn,float_precision=prec).astype(str);f.insert(0,'square_id',list(map(str,range(n))));_,_,ss,why=metric(n,f.to_dict('records'));need(why=='ok','saved bytes rejected');p[key]=ss
  out.append(dict(file=fn.name,n=n,side=s,parser_sides=p,improvement=str(Decimal(sides[n])-Decimal(s))))
 return {'s13':sides,'strict':out}
def cover(prefix):
 a,b=prefix;names=['loop'+z for z in [a,b]];cells=[]
 for name in names:
  for l in Path(name+'_cells.txt').read_text().splitlines():
   x,y,r,m=l.split();cells.append([float(x),float(y),float(r),int(m)])
 z=np.array([v[:3] for v in cells]);ang=(np.arange(32)+.5)*np.pi/64-np.pi/4;c=np.cos(ang);s=np.sin(ang);sup=.5*(1+abs(np.cos(ang[:,None]-ang))+abs(np.sin(ang[:,None]-ang)));masks=np.array([[(v[3]>>k)&1 for k in range(32)] for v in cells],dtype=bool)
 cover=[list(map(int,l.split())) for l in Path(''.join(names)+'_cover.txt').read_text().splitlines()];need(sorted(i for col in cover for i in col)==list(range(len(z))),'not a cover');sm=1e9
 for col in cover:
  for ix,i in enumerate(col[1:],1):
   j=np.array(col[:ix]);x,y=(z[i,:2]-z[j,:2]).T;v=np.maximum(abs(x[:,None]*c+y[:,None]*s),abs(y[:,None]*c-x[:,None]*s));sv=sup[None,masks[i],:]-np.maximum(v[:,masks[i],None],v[:,None,:])-(z[i,2]+z[j,2])[:,None,None];mv=np.min(np.where(masks[j,None,:],sv,np.inf));sm=min(sm,mv)
 need(sm>0,'failed arbitrary-bearing cell pair');return [len(z),len(cover),float(sm)]
if __name__=='__main__':
 if sys.argv[1]=='cover':print(json.dumps(cover(sys.argv[2])))
 else:print(json.dumps(layouts(sys.argv[1]),indent=2))
