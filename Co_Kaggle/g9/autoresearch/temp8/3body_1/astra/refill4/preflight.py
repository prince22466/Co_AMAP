"""One fixed owned material mount per sober score target; no target poses as seeds."""
from collections import defaultdict
from decimal import Decimal
import csv,hashlib,json,math,sys
from pathlib import Path
import numpy as np
from phasefinder import phase_intervals,unit_square
from autoresearch.common.metric_v20 import evaluate_single_puzzle

S={128:"11.8699",150:"12.8227",174:"13.7639",227:"15.5959"}
SRC="ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616"
G=defaultdict(list)
assert hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest()==SRC
with open(sys.argv[1]) as f:
 for r in csv.DictReader(f):
  n=int(r["n"])
  if n in S:G[n].append(r)
# Target benchmarks supplied as audited scalars, never parsed as poses by this trial.
comparators={129:"11.87001385040",151:"12.82287565553",175:"13.76405005154",228:"15.59604311663"}

def mount(rows,side):
 a=np.array([[float(r[k]) for k in ("x","y","angle")] for r in rows])
 h=.5*(abs(np.cos(a[:,2]))+abs(np.sin(a[:,2])))
 lo=np.min(a[:,:2]-h[:,None],axis=0);hi=np.max(a[:,:2]+h[:,None],axis=0)
 offsets=[Decimal(format(s,'.15f')) for s in (side-lo-hi)/2]
 p=[]
 for r in rows:
  x,y=str(Decimal(r['x'])+offsets[0]),str(Decimal(r['y'])+offsets[1])
  t=float(r['angle'])
  if abs(math.sin(2*t))>1e-8:
   p.append((x,y,r['angle'],unit_square(float(x),float(y),math.cos(t),math.sin(t))))
 return p,offsets

import mpmath as mp
iv=mp.iv
iv.dps=55
I=iv.mpf
half=I('.5')
SCALE=10**10

def exact_cap(grain,bound,phase,y_axis):
 box=I(bound)
 sure=Decimal(bound)*SCALE
 assert sure==int(sure)
 hi=int(sure)
 p=I(str(phase))
 guard=I('.00000001')
 band=I([(p-guard).a,(p+guard).b])
 # A tiny generic phase displacement then preserves all inward cores.
 count=math.ceil(float(bound)-phase)
 assert band.a>0 and band.b<1
 assert (band+count-1).b<box.a and (band+count).a>box.b
 squares=[(I(x),I(y),iv.cos(I(t)),iv.sin(I(t))) for x,y,t,_ in grain]
 cap=[];fractional=[]
 for j in range(count):
  scan=band+j
  occupied=[]
  for x,y,c,s in squares:
   center=(x,y)
   delta=scan-center[y_axis]
   inds=(1-y_axis,y_axis)
   low=[I(0)];high=[box]
   for basis in ((c,s),(-s,c)):
    a,b=(basis[k] for k in inds)
    e=b*delta
    if a.a<=0<=a.b:
     if a.a==0 and a.b==0 and abs(e).b<half.a:continue
     low=[];break
    z=(-half-e)/a+center[inds[0]]
    v=(half-e)/a+center[inds[0]]
    if a.a>0:low.append(z);high.append(v)
    else:low.append(v);high.append(z)
   if not low:continue
   L=max(t.b for t in low);R=min(t.a for t in high)
   l=int((L*SCALE).b)+1
   r=int((R*SCALE).a)-1
   if l>=r:continue
   # Directly verify that the whole inward chord around this phase lies
   # in the strict interior of the physical grain tile.
   for transverse in (scan.a,scan.b):
    for longitudinal in (I(l)/SCALE,I(r)/SCALE):
     xy=[None,None]
     xy[y_axis],xy[1-y_axis]=transverse,longitudinal
     dx,dy=xy[0]-x,xy[1]-y
     assert abs(c*dx+s*dy).b<half.a and abs(-s*dx+c*dy).b<half.a
   occupied.append((l,r))
  last=capacity=0;free_widths=[]
  for l,r in sorted(occupied):
   if l>last:free_widths.append(l-last)
   last=max(last,r)
  if hi>last:free_widths.append(hi-last)
  cap.append(sum(k//SCALE for k in free_widths))
  fractional.extend(k%SCALE for k in free_widths)
 nearest=band.b<1 and (band+count-1).a>box.b-1
 # Use a rational round-down of sqrt(2)-1. With nearest<=1/2, every
 # candidate whole square has at least this much material on that scanline.
 single_extra_cannot_preserve_slots=bool(nearest and max(fractional,default=0)<4142135623)
 return cap, max(fractional,default=0)/SCALE,sum(fractional)/SCALE,single_extra_cannot_preserve_slots

out=[]
for n,s in S.items():
 w=float(s);_,_,control,reason=evaluate_single_puzzle(n,G[n]);assert reason=='ok'
 g,off=mount(G[n],w);need=n+1-len(g)
 phases=[phase_intervals([t[3] for t in g],w,bool(a)) for a in range(2)]
 best=[min(q[3] for q in a) for a in phases]
 o=dict(source=n,target=n+1,source_v20_side=control,gate=s,target_comparator_scalar=comparators[n+1],kept=len(g),required_uprights=need,
  numeric_section_minimum=best,one_mount_only=True,numeric_event_completeness_not_certified=True)

 witnesses=[]
 for a,pp in enumerate(phases):
  lo,hi,_,_=max((p for p in pp if p[3]==best[a]),key=lambda p:p[1]-p[0])
  p=round((lo+hi)/2,12)
  c,m,total,blocked=exact_cap(g,s,p,1-a)
  witnesses.append(dict(axis="HV"[a],generic_phase=p,guard="1e-8",caps=c,sum=sum(c),max_fractional_component=m,total_fractional_slack=total,single_extra_cannot_preserve_slots=blocked))
 o.update(witnesses=witnesses,max_total_at_this_mount=len(g)+min(z["sum"] for z in witnesses),
          source_common_translation=[str(s) for s in off])
 o["decision"]="scoped exact rejection before any physical refill" if min(z["sum"] for z in witnesses)<need else "not excluded; physical row trial not recorded here"

 out.append(o)
 print(json.dumps(o),flush=True)
Path("receipt.json").write_text(json.dumps(out,indent=2)+"\n")
