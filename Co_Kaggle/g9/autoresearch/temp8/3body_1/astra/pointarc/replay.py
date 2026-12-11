import os,sys,math,json,csv,hashlib
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal as D
import numpy as np,pandas as pd
from autoresearch.common.metric_v20 import evaluate_single_puzzle as metric
from experiment import micro
def need(o,m):
 if not o:raise ValueError(m)
def route(f):
 rr=list(csv.DictReader(open(f)));r={}
 for label,mode in [('raw',None),('round_trip','round_trip'),('default',None)]:
  rs=rr if label=='raw'else pd.read_csv(f,float_precision=mode).astype(str).to_dict('records');_,_,s,msg=metric(len(rs),[dict(z,square_id=str(i))for i,z in enumerate(rs)]);need(msg=='ok',f'{f} {msg}');r[label]=s
 return r
def pref(t,L):
 x=np.array(t['points']);angles=np.array(t['angles']);U=np.exp(1j*angles);z=x[:,0]+1j*x[:,1];corner=z[:,None]+U[:,None]*np.array([.5+.5j,.5-.5j,-.5-.5j,-.5+.5j])[None,:];g=min(corner.real.min(),corner.imag.min(),L-corner.real.max(),L-corner.imag.max())
 for i in range(len(x)):
  for j in range(i):
   vv=[]
   for u in (U[i],U[j],1j*U[i],1j*U[j]):
    a=(corner[i]*u.conjugate()).real;b=(corner[j]*u.conjugate()).real;vv.append(max(a.min()-b.max(),b.min()-a.max()))
   g=min(g,max(vv))
 need(g>=t['decoded_slack']-1e-10,'finite decoder mislabeled');return float(g)
def main(src):
 need(hashlib.sha256(src.read_bytes()).hexdigest()=='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616','S13');bases={}
 for r in csv.DictReader(open(src)):
  n=int(r['n'])
  if n>18:break
  if n in (11,18):bases.setdefault(n,[]).append(r)
 out={}
 for n,L in [(11,D('3.96927')),(18,D('4.95572'))]:
  dd=Path(f'n{n}');tr=json.loads((dd/'traces.json').read_text());need(len(tr)==24,'size budget');arms={};_,_,s,msg=metric(n,bases[n]);need(msg=='ok','S13');grid=D(math.ceil(math.sqrt(n)));exactgate=grid-(grid-D(s))/4
  for arm in ['disk','arc']:
   z=[t for t in tr if t['arm']==arm];need([t['seed']for t in z]==list(range(5101,5113)),'seed set')
   files=[dd/f"{arm}_{t['seed']}.csv"for t in z];r=[route(f)for f in files];m=min(range(len(r)),key=lambda i:D(r[i]['raw']));gp=[pref(t,float(L))for t in z]
   arms[arm]=dict(best=r[m],best_seed=z[m]['seed'],under_exact_quarter_gate=sum(all(D(j)<exactgate for j in rr.values())for rr in r),under_nominal_gate=sum(all(D(j)<L for j in rr.values())for rr in r),best_recovery_fraction=float((grid-D(r[m]['raw']))/(grid-D(s))),accepted=len(r),all_raw=[rr['raw']for rr in r],before_refit_legal=sum(g>0 for g in gp),mean_prerefit_min_margin=sum(gp)/len(gp),post_center_optimization_empty_angular_domains=sum(t['empties']for t in z),center_solver_evals=sum(sum(st[0]for st in t['center_trace'])for t in z))
  out[n]=dict(n=n,L=str(L),baseline=s,exact_quarter_width=str(exactgate),arms=arms,better_pairs=sum(D(v)<D(w)for v,w in zip(arms['arc']['all_raw'],arms['disk']['all_raw'])))
 return dict(control=micro()[2],positive_control_routes=route(Path('control3.csv')),calibration=out)
if __name__=='__main__':print(json.dumps(main(Path(sys.argv[1])),indent=2))
