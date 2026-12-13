"""Recompute exact arithmetic screens and independently read back all stored witnesses."""
from fractions import Fraction as F
import hashlib,io,csv,json,argparse,itertools as it,math
from pathlib import Path
import pandas as pd
from autoresearch.common.metric_v20 import evaluate_single_puzzle
HERE=Path(__file__).parent
def check(rows):
 s=io.StringIO();w=csv.writer(s,lineterminator='\n');w.writerow(('x','y','angle'));w.writerows(rows);text=s.getvalue()
 v=list(csv.DictReader(io.StringIO(text)))
 tests=[v,[{k:repr(float(a)) for k,a in r.items()} for r in v],list(csv.DictReader(io.StringIO(pd.read_csv(io.StringIO(text)).to_csv(index=False))))]
 ans=[]
 for stream in tests:
  d=[dict(r,square_id=str(i)) for i,r in enumerate(stream)]
  _,_,l,r=evaluate_single_puzzle(len(stream),d);assert l is not None,r;ans.append(float(l))
 return dict(n=len(rows),sides=ans)
def theorem():
 L=F(449,50);k=8;h=L/9+F(1,1000000);d=L-k
 den=10**30;rl=F(math.isqrt(2*den*den),den);assert rl**2<2<(rl+F(1,den))**2
 c=2*(rl-h);S=k*d+3-13*c
 assert 62+12*c>k*L
 can=[];ex=[]
 for p,m,t in it.product(range(1,9),range(4),range(14)):
  q=p*d+m-t*c
  z=max(-q,q-S)
  if z<=0:can.append((p,m,t))
  elif p<k:ex.append((z,p,m,t))
 assert can==[(8,3,13)]
 flow=[]
 # Dominant assignments each occupy ≥1/2 of a chord, so any line has ≤17 dominant tiles.
 for p in range(1,8):
  for m in range(max(-9*p,3-8*(8-p)),min(8*p,3+9*(8-p))+1):
   for t in range(14):
    q=p*d+m-t*c;a=max(F(0),-q,q-S)
    flow.append((a,p,m,t))
 z,p,m,t=min(flow);assert z>F(17,1000)
 w=1+math.sqrt(2*(1-float(h)));a=math.pi/4-math.acos(w/math.sqrt(2));angle=math.degrees(a)
 # Positive high-angle threshold is conservative, verified by bracketing the exact continuous formula.
 def min_chord(degrees):
  a=math.radians(degrees);u=math.cos(a)+math.sin(a);return min(1/math.cos(a),2*(u-float(h))/(u*u-1))
 assert min_chord(32)>float(c+S);assert 2*(min_chord(35)-float(c))>float(S)
 return dict(phase_spacing=float(h),slack=float(S),components=can,shortest_integer_component_miss=[float(min(ex)[0]),*min(ex)[1:]],shallow_cut_minimum_secondary_flow=[float(z),p,m,t],shallow_threshold_deg=angle,max_center_band_width=w-float(h),min_all_13_tilted_deg_lower=32,min_count_above_35=12)
def main():
 a=argparse.ArgumentParser();a.add_argument('out',type=Path);a.add_argument('--receipt',type=Path,default=HERE/'continuous_receipt.json');z=a.parse_args()
 f=z.receipt;d=json.loads(f.read_text());vals=[]
 w=d['proof']['pinwheel']; vals.append(check(w['witness']))
 for rec in d['control']['attempts']:
  v=rec.get('verified',{})
  if v.get('rows'):vals.append(check(v['rows']))
 for v in d['free_control']+d['n74_continuous_phase']:
  if v.get('rows'):
   o=check(v['rows']);assert o['sides']==[float(x) for x in v['verified_sides']],(o,v['verified_sides'])
   vals.append(o)
 result=dict(receipt_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),rational_theorem=theorem(),reverified=vals)
 z.out.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
