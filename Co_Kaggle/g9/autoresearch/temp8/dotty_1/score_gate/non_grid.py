"""Plan shorter non-grid seeds; numeric score propagation only, no packing search."""
import argparse,hashlib,json,math
from pathlib import Path
from autoresearch.common.geometry import groups,bounds,side,grid_side
from autoresearch.common.score_official import verify
from ..frontier_budget import lift
PIN='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616'
S13=22.077132078057012
GOAL=22.04
def main():
 a=argparse.ArgumentParser(description=__doc__);a.add_argument('baseline',type=Path);a.add_argument('out',type=Path);z=a.parse_args()
 assert hashlib.sha256(z.baseline.read_bytes()).hexdigest()==PIN
 d=dict(groups(z.baseline))
 B={n:float(grid_side(n))for n in range(1,1001)}
 for n,r in d.items():B[n]=min(B[n],side(bounds([tuple(map(float,x))for x in r])))
 # Use both a tiny and more material side-reduction scale. These are
 # conditional arithmetic, not estimates of achievable geometry.
 ds=(.0005,.002,.005,.01,.02)
 seeds=[n for n in d if 12<=n<=150 and B[n]<grid_side(n)-1e-8 and B[n]-math.sqrt(n)>.01]
 def metrics(n,s):
  assert s>math.sqrt(n)
  im=lift(B,n,s)
  score=S13-math.fsum(im.values())
  return dict(side_step=B[n]-s, gain=S13-score, sizes=sorted(im), projected=score,
             worst_if_one_reverts=score+max(im.values(),default=0.))
 def solve(n):
  lo=max(math.sqrt(n)+1e-6,B[n]-.25);hi=B[n]-.000001
  if metrics(n,lo)['worst_if_one_reverts']>=GOAL:return None
  for _ in range(36):
   mid=(lo+hi)/2
   if metrics(n,mid)['worst_if_one_reverts']<GOAL:lo=mid
   else:hi=mid
  return metrics(n,lo-1e-6)
 p={}
 for n in seeds:
  m={str(a):metrics(n,B[n]-a)for a in ds if B[n]-a>math.sqrt(n)}
  p[n]=dict(n=n,B=B[n],steps=m)
 ranked=sorted(p.values(),key=lambda x:-x['steps'].get('0.005',{'gain':-1})['gain'])
 active=set()
 for r in ranked[:20]:
  n=r['n'];v=verify((n,d[n]))
  assert abs(float(v[2])-B[n])<2e-8
  r['sole_seed_screen_area_only']=solve(n)
  r['shared_at_005']=[(m,len(set(r['steps'].get('0.005',{'sizes':[]})['sizes'])&set(p[m]['steps'].get('0.005',{'sizes':[]})['sizes'])))for m in active]
  r['shared_at_005']=sorted([q for q in r['shared_at_005']if q[1]],key=lambda t:(-t[1],t[0]))
  active.add(n)
 z.out.write_text(json.dumps(dict(baseline=PIN,score=S13,target=GOAL,guarantee=False,top20=ranked[:20]),indent=2)+'\n')
 print([(q['n'],round(q['steps'].get('0.005',{'gain':0})['gain'],6),q['shared_at_005'])for q in ranked[:10]])
if __name__=='__main__':main()
