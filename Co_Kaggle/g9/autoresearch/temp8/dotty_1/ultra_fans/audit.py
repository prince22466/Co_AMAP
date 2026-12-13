"""Independent witness parser and support checks on the saved exact dual coefficients."""
import argparse,hashlib,json,math
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from ..ultra_transfer.n74.audit import check
from .capacity import dot,cross,width,polygon,min_chord
from .widen import inset_frame
from .fans import panel,modpoly
from .refill import Triangle
PIN='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616'
def replay(p,arcs,rec):
 vals=[F(0)]*len(arcs);charge=F(0)
 for d in rec['probes']:
  lam=F(d['weight']);n=tuple(map(F,d['normal']));h=F(d['spacing']);phase=F(d['phase'])
  assert lam>=0
  z=[(dot(x,n),cross(n,x)) for x in p]
  lo=math.floor((min(x for x,y in z)-phase)/h);hi=math.ceil((max(x for x,y in z)-phase)/h)
  total=sum(width(z,phase+j*h) for j in range(lo,hi+1))
  assert total==F(d['B'])
  fs=[min_chord(s,n,h) for s in arcs]
  assert fs==list(map(F,d['mode_charge']))
  for j,v in enumerate(fs):vals[j]+=v*lam
  charge+=total*lam
 if rec['probes']:
  assert min(vals)>=1
  assert rec['bound']==int(charge)
 else:
  assert not p or len(p)<3
 return [str(charge),len(rec['probes'])]
def full(p,arcs,rec):
 return [replay(p,arcs,rec['axis_dual']),replay(p,arcs,rec['joint_dual']),replay(inset_frame(p,12),arcs,rec['trimmed_joint_dual'])]
def optimizer_control():
 n=6;r=np.random.default_rng(128);f=Triangle(n,4.51,4.29);v=r.uniform(-.2,3,(n,3));s=r.uniform(.71,1.,n)
 b,g=f.info(v,s,True);zz=np.eye(n*3).reshape(n*3,n,3)*1e-6
 gt=np.array([(f.info(v+e,s,True)[0]-f.info(v-e,s,True)[0])/2e-6 for e in zz])
 err=float(max(abs(g-gt)));assert err<7e-7,err
 A,B=6.905,6.075;P=panel(modpoly(A,B)[0],np.arange(24)*np.pi/48)[0][1]
 t=Triangle(len(P),A,B);p=np.asarray(P);x,_=t.fit(p+r.normal(0,.002,(len(p),3)),np.ones(len(p)),300);w,sl=t.repair(x)
 assert sl<=0,(sl,len(P))
 return dict(gradient_abs_error=err,perturbed_positive_slack=sl,perturbed_positive=check(w))
def main():
 a=argparse.ArgumentParser();a.add_argument('dir',type=Path);a.add_argument('--baseline',type=Path,default=Path('submissions/submission_13.csv'));z=a.parse_args();d=z.dir
 data={k:(d/(k+'.json')).read_bytes() for k in ('receipt','wide_receipt','refill','intervals')}
 w,wi,R,I=[json.loads(data[k]) for k in ['receipt','wide_receipt','refill','intervals']]
 assert hashlib.sha256(z.baseline.read_bytes()).hexdigest()==PIN
 diag=[]
 for p in w['champions']:
  raw=check(p['raw']);fx=check(p['polished_witness']);assert fx['sides']==[float(x) for x in p['polished_sides']]
  diag.append(dict(raw=raw,polished=fx,S13=p['S13_side']))
 Z=[]
 for q in wi:
  p=polygon(F(q['A']),F(q['B']))[0];arcs=[tuple(map(F,x)) for x in q['arcs']]
  Z.append(dict(A=q['A'],B=q['B'],mode=q['mode'],bound=q['data']['cap'],supports=full(p,arcs,q['data'])))
 ends=[F('-.415')+i*F('.83')/12 for i in range(13)];arcs=list(zip(ends[:-1],ends[1:]))
 checks=0
 for a in I:
  if a.get('certificate'):
   assert a['A_upper']==str(F('12.98')-F(a['lo'])) and a['B_upper']==a['hi']
   checks+=sum(y[1] for y in full(polygon(F(a['A_upper']),F(a['B_upper']))[0],arcs,a['certificate']))
 ins=dict(complete_bands=len(I),closed_span=str(sum(F(a['hi'])-F(a['lo']) for a in I if a['whole_upper']<157)),exact_nonzero_dual_rechecks=checks)
 print(json.dumps(dict(inputs={k:hashlib.sha256(v).hexdigest() for k,v in data.items()},triangular_positive=optimizer_control(),
   windmill_positive=check(w['control']['composite_witness']),test_champions=diag,wide_duals=Z,refill_runs=len(R),intervals=ins),indent=2))
if __name__=='__main__':main()
