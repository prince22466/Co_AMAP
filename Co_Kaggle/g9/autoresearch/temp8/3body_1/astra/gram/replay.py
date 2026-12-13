import os,sys,math,json,csv,hashlib
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal as D
import pandas as pd
from autoresearch.common.metric_v20 import evaluate_single_puzzle as metric
from experiment import micro
def need(o,m):
 if not o:raise ValueError(m)
def route(f):
 rr=list(csv.DictReader(open(f)));r={}
 for label,mode in [('raw',None),('round_trip','round_trip'),('default',None)]:
  rs=rr if label=='raw'else pd.read_csv(f,float_precision=mode).astype(str).to_dict('records');_,_,s,msg=metric(len(rs),[dict(z,square_id=str(i))for i,z in enumerate(rs)]);need(msg=='ok',f'{f} {msg}');r[label]=s
 return r
def main(src):
 need(hashlib.sha256(src.read_bytes()).hexdigest()=='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616','S13');bases={}
 for r in csv.DictReader(open(src)):
  n=int(r['n'])
  if n>18:break
  if n in (11,18):bases.setdefault(n,[]).append(r)
 out={}
 for n,L in [(11,D('3.98')),(18,D('4.98'))]:
  dd=Path(f'n{n}');tr=json.loads((dd/'traces.json').read_text());need(len(tr)==24,'size budget');arms={}
  for R in [1,3]:
   z=[t for t in tr if t['R']==R];need([t['seed']for t in z]==list(range(3101,3113)),'seed set')
   r=[route(dd/f"r{R}_{t['seed']}.csv")for t in z];m=min(range(len(r)),key=lambda i:D(r[i]['raw']));sub=[]
   for t in z:
    sub.append([sum(s['spectrum'][1:])/sum(s['spectrum'])for s in t['trace']])
   arms[R]=dict(best=r[m],best_seed=z[m]['seed'],under_gate=sum(all(D(j)<L for j in rr.values())for rr in r),accepted=len(r),all_raw=[rr['raw']for rr in r],proxy_nondominant_first=[min(v[0]for v in sub),max(v[0]for v in sub)],proxy_nondominant_last=[min(v[-1]for v in sub),max(v[-1]for v in sub)],objective_calls=sum(sum(s['evaluations']for s in t['trace'])+t['last_evaluations']for t in z))
  _,_,s,msg=metric(n,bases[n]);need(msg=='ok','S13');out[n]=dict(n=n,L=str(L),baseline=s,arms=arms)
 return dict(controls=micro(),calibration=out)
if __name__=='__main__':print(json.dumps(main(Path(sys.argv[1])),indent=2))
