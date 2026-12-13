import csv,subprocess as sb,sys,hashlib,json,math,collections
from decimal import Decimal as D
from pathlib import Path
import pandas as pd,numpy as np
import spine as sp
from autoresearch.common.metric_v20 import evaluate_single_puzzle as metric

def need(ok,m):
 if not ok:raise ValueError(m)
def go(src):
 need(hashlib.sha256(src.read_bytes()).hexdigest()=='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616','incorrect baseline');sb.run([sys.executable,'spine.py'],check=True,stdout=sb.DEVNULL);sb.run([sys.executable,'span.py'],check=True,stdout=sb.DEVNULL);raw=json.loads(Path('raw.json').read_text());cover=json.loads(Path('span.json').read_text());out=[];h={};want={182,183};
 # Independent recurrence (explicit candidate stencil windows instead of SciPy min filter) for the returned profiles.
 def second(p,size,mode,cval):return np.lib.stride_tricks.sliding_window_view(np.pad(p,size//2,constant_values=cval),size).min(1)
 sp.minimum_filter1d=second
 for t,rows in raw['rows'].items():
  L=5.99 if t=='toy' else 13.99;z={}
  for K,l,r,y,a,b,w,_,__ in rows:
   data=sp.test(L,K,l,r,y,a,True,False);need(data is not None and data[0]==b,'DP mismatch');
   if b is not None:z[K]=max(z.get(K,0),int(L)**2+K-b)
  h[t]=dict(pruned_or_tested=len(rows),coupled_upper_by_count=z)
 for file,row,n in raw['witnesses']:
  want.add(n);rows=[{'square_id':str(i),**r} for i,r in enumerate(csv.DictReader(open(file)))];_,_,s,why=metric(n,rows);need(why=='ok','raw rejected '+file);ds={}
  for route,prec in [('default',None),('round_trip','round_trip')]:
   frame=pd.read_csv(file,float_precision=prec).astype(str);frame.insert(0,'square_id',list(map(str,range(n))));_,_,ss,why=metric(n,frame.to_dict('records'));need(why=='ok','parser failure '+file);ds[route]=ss
  out.append(dict(file=file,n=n,side=s,routes=ds,K=row[0],required_marker_hits=row[5:7],observed_marker_hits=row[7:9]))
 groups=collections.defaultdict(list)
 for r in csv.DictReader(src.open()):
  k=int(r['n']);
  if k in want:groups[k].append(r)
  if k>max(want):break
 old={}
 for n in sorted(want):
  if groups[n]:_,_,s,why=metric(n,groups[n]);need(why=='ok','S13 rejected');old[n]=s
  else:old[n]=str(math.ceil(math.sqrt(n)))
 for z in out:z['gain']=str(D(old[z['n']])-D(z['side']))
 return dict(profiles=h,span={k:v for k,v in cover.items() if k!='columns'},fixed_table_sha256=hashlib.sha256(Path('raw.json').read_bytes()).hexdigest(),span_table_sha256=hashlib.sha256(Path('span.json').read_bytes()).hexdigest(),s13=old,witnesses=out)
if __name__=='__main__':print(json.dumps(go(Path(sys.argv[1])),indent=2))
