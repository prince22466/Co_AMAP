"""Reconstruct exact center-free inequalities using independent de Casteljau interval conversion."""
import argparse,hashlib,math,json
from fractions import Fraction as F
from pathlib import Path
from autoresearch.common.geometry import groups
from ..ultra_transfer.n74.audit import check
from .eliminate import rail_control,C,S,Q,add,sc,PIN
from .realscan import make_branch
def split(v,t):
 layers=[v]
 while len(v)>1:
  v=[a+(b-a)*t for a,b in zip(v,v[1:])];layers.append(v)
 return [t[0] for t in layers],[t[-1] for t in layers[::-1]]
def de_casteljau(a,l,u):
 n=len(a)-1
 v=[sum(F(math.comb(i,j),math.comb(n,j))*a[j]for j in range(i+1))for i in range(n+1)]
 v=split(v,u)[0]
 return split(v,l/u)[1] if u else v
def replay(G,rec):
 lo=F(rec.get('lo',rec.get('left')));hi=F(rec.get('hi',rec.get('right')))
 affine=rec.get('mode')=='affine'
 n=6 if affine else 5
 if affine:
  l={i:F(v)for i,v in rec['left_mult']};r={i:F(v)for i,v in rec['right_mult']}
 else:
  l={i:F(v)for i,v in rec.get('multiplier',rec.get('multiplier_support'))};r=l
 assert all(v>=0 for v in [*l.values(),*r.values()])
 P=[F(0)]*n;Q0={}
 for i in sorted(set(l)|set(r)):
  slope=(r.get(i,F(0))-l.get(i,F(0)))/(hi-lo) if affine else F(0)
  alpha=l.get(i,F(0))-slope*lo
  A,b,_,_=G.R[i]
  for j,poly in [(-1,b),*A.items()]:
   t=P if j==-1 else Q0.setdefault(j,[F(0)]*n)
   for k,v in enumerate(poly):
    t[k]+=alpha*v
    if slope:t[k+1]+=slope*v
 error=F(0)
 for t in Q0.values():
  B=de_casteljau(t,lo,hi);a,b=min(B),max(B)
  if a>=0:P=[p+G.r*q for p,q in zip(P,t)]
  elif b<=0:P=[p-G.r*q for p,q in zip(P,t)]
  else:error+=G.r*max(b,-a)
 upper=max(de_casteljau(P,lo,hi))+error
 assert upper==F(rec['upper']) and upper<0,(upper,rec['upper'])
 saved=rec.get('polynomial',rec.get('scalar'))
 assert [F(x)for x in saved]==P and error==F(rec.get('abs_error',rec.get('sign_unknown_error')))
 return lo,hi,upper
def checked(V):
 x=check(V['rows']);assert x['sides']==[float(a)for a in V['route_sides']]
 return x
def main():
 a=argparse.ArgumentParser();a.add_argument('dir',type=Path);a.add_argument('--baseline',type=Path,default=Path('submissions/submission_13.csv'));z=a.parse_args();d=z.dir
 base=z.baseline;assert hashlib.sha256(base.read_bytes()).hexdigest()==PIN;D=dict(groups(base))
 p=(d/'control.json').read_bytes();a=json.loads(p);G,rooms,W,H=rail_control()
 for q in a['control']['rejected']:replay(G,q)
 u=a['analytic_interval'];l,h=map(F,[u['lo'],u['hi']]);pad=F('.00000020')
 v=[add(add(sc(3+pad,C),S),sc(-W,Q)),add(add(sc(3+pad,S),C),sc(-H,Q))]
 assert [max(de_casteljau(t,l,h)) for t in v]==[F(u['width_slack_max']),F(u['height_slack_max'])]
 out=dict(calibration=dict(input_sha256=hashlib.sha256(p).hexdigest(),rational_panels_replayed=len(a['control']['rejected']),
   positive=[checked(a['control']['found'][0]),checked(u['polished'])]),real={})
 for key in ['n88','n88_relaxed']:
  f=d/(key+'.json')
  if not f.exists():continue
  p=f.read_bytes();R=json.loads(p);n=R['n'];row=[]
  for t in R['records']:
   G,_=make_branch(D[n],F(R['target']),t['branch'],t.get('relax_ties',False))
   assert G.ignored==t.get('dropped_pairs',[])
   intervals=sorted(replay(G,q)for q in t['certified'])
   lo,hi=map(F,t['arc']);cursor=lo
   independent=sum(b-a for a,b,_ in intervals);assert independent==F(t['total_area_covered'])
   for a,b,d0 in intervals:
    assert lo<=a<b<=hi,a
    assert a>=cursor,(cursor,a)
    if not t['unresolved'] and not t['found']:assert a==cursor
    cursor=b
   if not t['unresolved'] and not t['found']:
    assert cursor==hi and hi>=F('0.41421357') and (1+hi)**2>2 
   row.append(dict(verified_panel_count=len(intervals),covered_half_angle_length=str(independent),max_scalar_upper=float(max(d for a,b,d in intervals)),
     unresolved_intervals=len(t['unresolved']),unpriced_pair_choices=len(t.get('dropped_pairs',[])),
     score_witnesses=[checked(w)for w in t['found']]))
  out['real'][key]=dict(input_sha256=hashlib.sha256(p).hexdigest(),strict_target=R['target'],real_branch_checks=row,
    positive_historical_angle=checked(R['historical_angle_relaxed_control']))
 print(json.dumps(out,indent=2))
if __name__=='__main__':main()
