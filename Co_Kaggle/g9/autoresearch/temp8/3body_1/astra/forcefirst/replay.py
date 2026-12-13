import os,sys,math,json,csv,hashlib
from pathlib import Path
from decimal import Decimal as D
import numpy as np,pandas as pd
from autoresearch.common.metric_v20 import evaluate_single_puzzle as metric
from core import five,pressure,diagram
from experiment import support_matches
def need(o,m):
 if not o:raise ValueError(m)
def route(f):
 rr=list(csv.DictReader(open(f)));r={}
 for label,mode in [('raw',None),('round_trip','round_trip'),('default',None)]:
  rs=rr if label=='raw'else pd.read_csv(f,float_precision=mode).astype(str).to_dict('records');_,_,s,msg=metric(len(rs),[dict(z,square_id=str(i))for i,z in enumerate(rs)]);need(msg=='ok',f'{f} {msg}');r[label]=s
 return r
def gens():
 d=(1+1/math.sqrt(2))/2*(1+1e-6);q=np.array([[-d,-d,0],[d,-d,0],[d,d,0],[-d,d,0],[0,0,math.pi/4]]);np.savetxt('control5.csv',q,fmt='%.17g',delimiter=',',header='x,y,angle',comments='');Path('rattler3.csv').write_text('x,y,angle\n0,0,0\n1,0,0\n2.9,1.7,0.22\n')
def main(src):
 need(hashlib.sha256(src.read_bytes()).hexdigest()=='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616','S13');bases={}
 for r in csv.DictReader(open(src)):
  n=int(r['n'])
  if n>18:break
  if n in (11,18):bases.setdefault(n,[]).append(r)
 A,E=five();happy=pressure(A,E);D0=E.copy();D0[0]=(4,0,(D0[0][2]+24)%48);bad=pressure(A,D0);rattler=pressure([0,0,3],[(0,1,0)]);need(happy['minforce']>.07 and bad['minforce']<1e-9 and not rattler['balanced'],'controls')
 out={}
 for n,L in [(11,D('3.96927')),(18,D('4.95572'))]:
  dd=Path(f'n{n}');tr=json.loads((dd/'traces.json').read_text());need(len(tr)==24,'size budget');arms={};cat=json.load(open(f'catalog{n}.json'));_,_,s,msg=metric(n,bases[n]);need(msg=='ok','S13');grid=D(math.ceil(math.sqrt(n)));exactgate=grid-(grid-D(s))/4
  for arm in ['pressure','random']:
   z=[t for t in tr if t['arm']==arm];need([t['pair']for t in z]==list(range(12)),'pair set');log=[];cm=pm=0
   for t in z:
    A,E=diagram(n,t['seed']);need(A==t['A']and [list(e)for e in E]==t['E'],'graph');v=pressure(A,E);need(abs(v['minforce']-t['minforce'])<1e-9 and (arm!='pressure'or (all(w>1e-6 for w in v['wall_loads'])and v['equality_error']<1e-9 and v['worst_inequality']<1e-9)),'pressure LP')
    f=dd/f"{arm}_{t['pair']}.csv";r=route(f);log.append(r);q=pd.read_csv(f,float_precision='round_trip').to_numpy();cnt,w=support_matches(q,A,E);need(cnt==t['close_contacts']and w==t['close_wall_incidents'],'geometric survival');cm+=cnt;pm+=len(E)
   i=min(range(12),key=lambda i:D(log[i]['raw']));arms[arm]=dict(best=log[i],accepted=len(log),hit_gate=sum(all(D(j)<exactgate for j in rr.values())for rr in log),positive_force_before=sum(t['minforce']>1e-7 for t in z),all_raw=[rr['raw']for rr in log],mean_true_side=str(sum(D(rr['raw'])for rr in log)/len(log)),mean_center_embed_slack=float(np.mean([t['embed_initial_slack']for t in z])),close_actual_contacts=cm,proposed_contacts=pm,measured_physical_seconds=sum(t['physical_seconds']for t in z))
  out[n]=dict(n=n,L=str(L),baseline=s,exact_quarter_width=str(exactgate),catalog_size=len(cat),positive_stress_assignments=sum(r['minforce']>1e-7 for r in cat),arms=arms,better_pairs=sum(D(v)<D(w)for v,w in zip(arms['pressure']['all_raw'],arms['random']['all_raw'])))
 return dict(control5_minpressure=happy['minforce'],control5_physical=route(Path('control5.csv')),reversed_weakest=bad['minforce'],rattler3_has_normalized_full_stress=rattler['balanced'],rattler3_physical=route(Path('rattler3.csv')),historical_catalog_seconds=json.load(open('catalog_seconds.json')),calibration=out)
if __name__=='__main__':
 if '--gen'in sys.argv:gens()
 print(json.dumps(main(Path(sys.argv[1])),indent=2))
