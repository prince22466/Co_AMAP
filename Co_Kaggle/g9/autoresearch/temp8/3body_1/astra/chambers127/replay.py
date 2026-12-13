import os,sys,hashlib,csv,json,math
from pathlib import Path
from decimal import Decimal as D
from fractions import Fraction as F
import pandas as pd
from autoresearch.common.metric_v20 import evaluate_single_puzzle as metric
def need(test,s):
 if not test:raise ValueError(s)
def score(f):
 rs=list(csv.DictReader(open(f)));r={}
 for typ in ['raw','round_trip','default']:
  p=rs if typ=='raw'else pd.read_csv(f,float_precision='round_trip'if typ=='round_trip'else None).astype(str).to_dict('records')
  _,_,s,msg=metric(len(rs),[dict(v,square_id=str(i))for i,v in enumerate(p)]);r[typ]=dict(reason=msg,side=s)
 return len(rs),r
def main(src):
 need(hashlib.sha256(src.read_bytes()).hexdigest()=='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616','wrong input')
 groups={n:[]for n in (8,126,127)}
 for r in csv.DictReader(open(src)):
  n=int(r['n'])
  if n in groups:groups[n].append(r)
  if n>max(groups):break
 old={}
 for n,g in groups.items():
  if g:_,_,s,msg=metric(n,g);need(msg=='ok','S13');old[n]=s
  else:old[n]=str(math.ceil(math.sqrt(n)))
 out={}
 for f in sorted(Path('.').glob('*.csv')):
  n,r=score(f);out[f.name]={'n':n,'routes':r,'sha256':hashlib.sha256(f.read_bytes()).hexdigest()}
  lines=list(csv.DictReader(open(f)));angles=[float(row['angle'])for row in lines];h=[.5*(abs(math.cos(a))+abs(math.sin(a)))for a in angles]
  out[f.name]['axis_extents_float64']=[max(float(row[var])+v for row,v in zip(lines,h))-min(float(row[var])-v for row,v in zip(lines,h))for var in ('x','y')]
  if all(v['reason']=='ok'for v in r.values()):out[f.name]['own_raw_gain']=str(D(old[n])-D(r['raw']['side']))
 return dict(baseline=old,fixtures=out)
if __name__=='__main__':print(json.dumps(main(Path(sys.argv[1])),indent=2))
