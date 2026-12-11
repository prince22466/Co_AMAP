from pathlib import Path
import math,csv,hashlib,sys,json
from decimal import Decimal as D
import numpy as np,pandas as pd
from autoresearch.common.metric_v20 import evaluate_single_puzzle as metric
from control import check,state
from experiment import ARMS,SEEDS,actions,tooth,pack,save
from base import comps
def need(c,m):
 if not c:raise ValueError(m)
def route(f):
 rows=list(csv.DictReader(open(f)));r={}
 for k,p in [('raw',None),('round_trip','round_trip'),('default',None)]:
  rr=rows if k=='raw'else pd.read_csv(f,float_precision=p).astype(str).to_dict('records');_,_,s,msg=metric(len(rr),[dict(row,square_id=str(i))for i,row in enumerate(rr)]);need(msg=='ok',f'{f}: {msg}');r[k]=s
 return r
def read(f):return pd.read_csv(f,float_precision='round_trip').to_numpy()
def gaps(q):
 i,j,d,k,c,s,u,kx,gap,rad,h=comps(q,np.ones(len(q)));return gap
def distances(q):
 i,j=np.triu_indices(len(q),1);return np.linalg.norm(q[i,:2]-q[j,:2],axis=1)
def gradtest():
 # A deterministic smooth-point finite-difference gradient test; not geometric acceptance.
 rng=np.random.default_rng(128);errs=[]
 for k in range(80):
  q=rng.uniform(-.7,.7,(2,3));q[:,0]+=.78;q[:,1]+=.15;p,g=tooth(q,.78,.62);eg=[]
  for j in range(6):
   a=np.zeros(6);a[j]=1e-6;u=a.reshape(2,3);eg.append((tooth(q+u,.78,.62)[0]-tooth(q-u,.78,.62)[0])/2e-6)
  errs.append(float(np.max(abs(np.array(eg)-g))))
 need(max(errs)<3e-7,'tooth gradient');return max(errs)
def main(src):
 sha=hashlib.sha256(src.read_bytes()).hexdigest();need(sha=='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616','S13');bases={}
 for r in csv.DictReader(open(src)):
  n=int(r['n'])
  if n>18:break
  if n in (11,18):bases.setdefault(n,[]).append(r)
 ret={};ctrl=check();ct=route(Path('control4.csv'))
 for n,G in [(11,D('3.98')),(18,D('4.98'))]:
  folder=Path(f'n{n}');tr=json.loads((folder/'traces.json').read_text());need(len(tr)==36,'budget');R={a:[]for a in ARMS};X={a:[]for a in ARMS};fe={a:0 for a in ARMS};seconds={a:0 for a in ARMS};proof={}
  for k,seed in enumerate(SEEDS):
   init=read(folder/f'initial_{seed}.csv');pre=read(folder/f'before_{seed}.csv');gold=pack(init);need(np.allclose(pre,gold,rtol=0,atol=2e-8),'initial physical reference');ref=gaps(pre);r0=route(folder/f'before_{seed}.csv');need(min(ref)>0,'physical reference');q0=distances(pre);new={};lost={};sides={}
   for t,a in enumerate(ARMS):
    z=tr[3*k+t];need((z['arm'],z['seed'])==(a,seed),'paired inputs');s=z['stages'];need(len(s)==8,'refits')
    for o,(j,B,d,x)in zip(s,actions(float(G),seed,a)):need(o[:4]==[B,d,x,155 if j==7 else 85],'procedure')
    fe[a]+=sum(v[4]for v in s);seconds[a]+=sum(v[5]for v in s)
    F=folder/f'{a}_{seed}.csv';q=read(F);g=gaps(q);fd=distances(q);new[a]=set(np.flatnonzero((ref>.12)&(g<.015)&(q0-fd>.06)).tolist());lost[a]=set(np.flatnonzero((ref<.015)&(g>.12)&(fd-q0>.06)).tolist())
    r=route(F);R[a].append(r);sides[a]=r['raw'];X[a].append([len(lost[a]),len(new[a])])
   u=new['moving']-(new['none']|new['fixed']);v=lost['moving']-(lost['none']|lost['fixed']);proof[seed]=[len(v),len(u),min(v,default=None),min(u,default=None)]
  _,_,base,msg=metric(n,bases[n]);need(msg=='ok','S13');arm={}
  for a in ARMS:
   i=min(range(12),key=lambda j:D(R[a][j]['raw']));arm[a]=dict(best=R[a][i],seed=2131+i,hit=sum(all(D(v)<G for v in r.values())for r in R[a]),paired_raw=[r['raw']for r in R[a]],distinct_exchange_count=sum(min(x)>0 for x in X[a]),nfev=fe[a],measured_optimizer_seconds=seconds[a])
  paired={a:sum(D(R['moving'][k]['raw'])<D(R[a][k]['raw'])for k in range(12))for a in ['none','fixed']};delta={a:str(D(arm[a]['best']['raw'])-D(arm['moving']['best']['raw']))for a in ['none','fixed']}
  ex=[s for k,s in enumerate(SEEDS)if all(D(v)<G for v in R['moving'][k].values())and min(proof[s][:2])>0]
  gate=all(D(v)>=D('.005')for v in delta.values())and min(paired.values())>=7 and arm['moving']['hit']>=max(arm['fixed']['hit'],arm['none']['hit'])and bool(ex) # optimistic using the compacted camera; even this fails the numeric repeatability gate
  # Direct (uncompacted) algorithm snapshot, not the companion LP diagnostic.
  winner=arm['moving']['seed'];F=folder/f'initial_{winner}.csv';snap=read(F);g0=gaps(snap);d0=distances(snap);old={};nn={};ihi,jhi=np.triu_indices(n,1)
  for a in ARMS:
   q=read(folder/f'{a}_{winner}.csv');gg=gaps(q);dd=distances(q)
   old[a]=set(np.flatnonzero((g0<.015)&(gg>.12)&(dd-d0>.06)).tolist());nn[a]=set(np.flatnonzero((g0>.12)&(gg<.015)&(d0-dd>.06)).tolist())
  un=nn['moving']-(nn['none']|nn['fixed']);uo=old['moving']-(old['none']|old['fixed']);unpacked=dict(seed=winner,pre_tooth_snapshot=route(F),moving_old_contact_losses=[[int(ihi[x]),int(jhi[x])]for x in sorted(old['moving'])],moving_unique_gains=[[int(ihi[x]),int(jhi[x])]for x in sorted(un)],moving_unique_losses=[[int(ihi[x]),int(jhi[x])]for x in sorted(uo)])
  ret[n]=dict(direct_uncompacted_reference=unpacked,truth=base,target=str(G),arm=arm,pairs_won=paired,best_win=delta,compacted_diagnostic_exchange_seeds=ex,compacted_diagnostic_unique_loss_gain_by_seed=proof,passed=gate)
 return dict(control=ctrl,control4=ct,maximum_gradient_error=gradtest(),S13_SHA=sha,calibration=ret)
def generate():
 for n in [11,18]:
  root=Path(f'n{n}')
  for s in SEEDS:save(root/f'before_{s}.csv',pack(read(root/f'initial_{s}.csv')))
 st=state(check()['poses'][-1]);save(Path('control4.csv'),np.array([[(l+r)/2000,(b+t)/2000,0.]for l,b,r,t in st[:4]]))
if __name__=='__main__':
 if '--generate'in sys.argv:generate()
 print(json.dumps(main(Path(sys.argv[1])),indent=2))
