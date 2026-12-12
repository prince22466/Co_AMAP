import sys,subprocess as sp,math,csv,json,hashlib
from decimal import Decimal
from pathlib import Path
from collections import defaultdict
import pandas as pd
from autoresearch.common.metric_v20 import evaluate_single_puzzle as metric

def need(ok,m):
 if not ok:raise ValueError(m)
def cmd(*args):return sp.check_output(list(map(str,args)),text=True).strip()
def main(src):
 need(hashlib.sha256(src.read_bytes()).hexdigest()=='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616','incorrect baseline');Path('proofs').mkdir(exist_ok=True)
 for exe in ['scan','event','audit']:cmd('g++','-std=c++17','-O3',exe+'.cpp','-o',exe)
 roots=cmd('./scan').splitlines();need(len(roots)==48,'screen count');U={int(l.split()[0]):int(l.split()[8]) for l in roots};openids=[i for i in U if U[i]>=362];need(openids==[32],'unexpected gate');ev=cmd('./event');jobs={};rr=[]
 for name in ['toy','32','44','31']:
  z=cmd('./scan',-1 if name=='toy' else name);solution=json.loads(cmd(sys.executable,'select.py',name));s=j=0
  if name=='toy':
   for line in Path('toy_cells.txt').read_text().splitlines():
    xx,yy,r,m=line.split();m=int(m)
    if float(xx)<7:s|=m
    else:j|=m
   need(s and j and not s&j,'continuous common bearing not excluded')
  jobs[name]=dict(guarded=z,finite=solution)
  if name=='toy':jobs[name]['portal_orientation_masks']=[s,j]
  for what in ['single','mixed','alt']:
   f=Path(name+'_'+what+'.csv');raw=[{'square_id':str(i),**r} for i,r in enumerate(csv.DictReader(f.open()))];n=len(raw);_,_,side,reason=metric(n,raw);need(reason=='ok' and Decimal(side)<Decimal('19.530'),'raw fail');trs={}
   for k,prec in [('round_trip','round_trip'),('default',None)]:
    df=pd.read_csv(f,float_precision=prec).astype(str);df.insert(0,'square_id',list(map(str,range(n))));_,_,ss,why=metric(n,df.to_dict('records'));need(why=='ok' and Decimal(ss)<Decimal('19.530'),'parse fail');trs[k]=ss
   rr.append(dict(name=f.name,n=n,side=side,routes=trs))
 want={361,362,363}|{o['n'] for o in rr};g=defaultdict(list)
 for r in csv.DictReader(src.open()):
  n=int(r['n']);
  if n in want:g[n].append(r)
  if n>max(want):break
 old={}
 for n in sorted(want):
  if n in g:_,_,s,why=metric(n,g[n]);need(why=='ok','S13 rejected');old[n]=s
  else:old[n]=str(math.ceil(math.sqrt(n)))
 for o in rr:o['gain']=str(Decimal(old[o['n']])-Decimal(o['side']))
 return dict(profiles=48,coarse_upper_histogram={v:list(U.values()).count(v) for v in sorted(set(U.values()))},only_initial_362_gate=openids,continuous_hinge=ev,comparisons=jobs,certificate_recheck=cmd('./audit'),s13=old,raw_witnesses=rr)
if __name__=='__main__':print(json.dumps(main(Path(sys.argv[1])),indent=2))
