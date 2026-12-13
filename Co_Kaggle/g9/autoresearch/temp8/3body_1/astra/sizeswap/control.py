"""Fixed wall cut: an exact legal exchange unlocks an actual finite cross-box passage."""
from fractions import Fraction as F
import csv,math,json
from pathlib import Path
def sizes(t):
 return ((1-t*t+2*t)/(1+t*t),(1-t*t-2*t)/(1+t*t))
def test():
 L=F('4.90001');x=F('2.45');cy=F('2.45');bar=[(x,F(y))for y in ('.500001','1.500003','3.400006','4.400008')];start=(F('1.10'),cy);finish=(F('3.65'),cy);far=(F('4.11'),F('.81'));large,small=sizes(F('0.08'));assert large**2+small**2==2 and small<F('.90')<1<large
 def ok(xys,sz):
  for i,((a,b),s) in enumerate(zip(xys,sz)):
   if min(a,b,L-a,L-b)<=s/2:return False
   for (c,d),t in zip(xys[:i],sz[:i]):
    if max(abs(a-c),abs(b-d))<=(s+t)/2:return False
  return True
 assert ok(bar+[start,far],[1]*4+[large,small]) and ok(bar+[start,far],[1]*4+[small,large])
 half=F(1,2);gaps=[bar[0][1]-half,*[b[1]-a[1]-1 for a,b in zip(bar,bar[1:])],L-bar[-1][1]-half];aperture=max(gaps);assert small<aperture<large
 # Middle opening: whole swept rectangle at all x, not waypoint tests only.
 assert cy-small/2>bar[1][1]+half and cy+small/2<bar[2][1]-half and cy-far[1]>(small+large)/2
 assert ok(bar+[finish,far],[1]*6);return bar+[finish,far],dict(area_sumsq='6',large=str(large),small=str(small),openings=[str(t)for t in gaps],max_barrier_aperture=str(aperture),unlocked_displacement=str(finish[0]-start[0]))
if __name__=='__main__':
 p,r=test();print(json.dumps(r));fp=Path('corridor6.csv');fp.write_text('x,y,angle\n'+''.join(f'{float(x):.12f},{float(y):.12f},0\n'for x,y in p))
