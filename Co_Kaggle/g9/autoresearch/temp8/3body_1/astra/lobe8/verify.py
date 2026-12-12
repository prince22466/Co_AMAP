"""Exact cell exhaustion using closed rectangles and integer, farthest-corner arc consistency."""
from pathlib import Path
from decimal import Decimal as D
import csv,json,math,sys
import numpy as np
S=10**6;Z=10999000;H=10000;C=20000;R=7080
def need(test,s):
 if not test:raise ValueError(s)
def raw(path):
 return [{k:D(v) for k,v in row.items()} for row in csv.DictReader(open(path))]
def outer(b,zx=Z,zy=Z,move=0): # explicitly regenerate all center cells from the saved poses, not an earlier point sample
 ins=499998;dia=707103;need(0<=move<S//2-R,'invalid allowed motion');th=(S//2-R-move)**2
 need(H>0 and C%H==0 and 2*R*R>=H*H and 2*dia*dia<999996**2,'proxy constants')
 def ax(z):
  t=np.arange((z+H-1)//H,dtype=np.int64)*H+H//2;return t[(t+H//2>=S//2)&(t-H//2<=z-S//2)]
 X,Y=np.meshgrid(ax(zx),ax(zy));x=X.ravel();y=Y.ravel()
 for q in b:
  xx,yy,tt=[q[k] for k in ('x','y','angle')]
  need(abs(xx)<16 and abs(yy)<16 and (tt==0 or abs(abs(tt)-D('.785398163397448'))<D('1e-14')),'proxy precondition')
  # Decimal nominal center rounded to 1 micron gives translation <=.708 micron.
  # Saved tilt is within 2e-14 of pi/4, using pi in (3.14159265358979,3.14159265358980).
  dx=x-int((S*xx).to_integral_value());dy=y-int((S*yy).to_integral_value())
  if not tt:e=np.maximum(abs(dx)-ins,0)**2+np.maximum(abs(dy)-ins,0)**2; keep=e>=th
  else:e=np.maximum(abs(dx+dy)-dia,0)**2+np.maximum(abs(dx-dy)-dia,0)**2;keep=e>=2*th
  x=x[keep];y=y[keep]
 return np.stack((x,y),1)
def setup(points,covers=None):
 # Prove all remaining center cells entirely covered by the six strip-covers.
 groups=[];boxes=[];allhit=np.zeros(len(points),bool)
 r=json.load(open('strips.json'))['per_lobe'] if covers is None else covers
 for one in r:
  need(one['sw']==False and one['rot']==False,'axis covers expected'); ds=[];bs=[];hit=np.zeros(len(points),bool);rawbins=[]
  for _,k,x,y,z,t in one['segments'][::-1]:
   w=math.isqrt(S*S-1-(t-z)**2)
   need(1<=k and (y-x+w-1)//w==k,'bad strip')
   whole=(points[:,0]-H//2>=x)&(points[:,0]+H//2<=y)&(points[:,1]-H//2>=z)&(points[:,1]+H//2<=t)
   hit|=whole
   for i in range(k):
    b=np.array([x+i*w,z,min(y,x+(i+1)*w),t]);need((b[2]-b[0])**2+(b[3]-b[1])**2<S*S,'not a unit-diameter bin');rawbins.append(b)
  need(not np.any(allhit&hit),'split lobe membership');allhit|=hit
  pp=points[hit]
  for b in rawbins:
   pp0=pp[((pp+H//2>=b[:2])&(pp-H//2<=b[2:])).all(1)]
   z=np.unique(pp0//C,axis=0)*C # every fine cell is contained in this coarse cell
   low=np.maximum(z,b[:2]);hi=np.minimum(z+C,b[2:]);need((low<=hi).all(),'invalid domain')
   ds.append(np.c_[low,hi]);bs.append(b)
  groups.append(ds);boxes.append(bs)
 need(allhit.all(),'uncovered center cells');return groups,boxes

def hull(rects):
 # Convex hull of all rectangle corners via monotone chain on integers. For a finite
 # set of corners a farthest point from a fixed corner exists among these hull vertices.
 corners=np.vstack([rects[:,(i,j)] for i,j in [(0,1),(0,3),(2,1),(2,3)]]); pts=sorted({tuple(map(int,p)) for p in corners})
 def chain(p):
  h=[]
  for u in p:
   while len(h)>=2:
    a,b=h[-2:]
    if (b[0]-a[0])*(u[1]-a[1])-(b[1]-a[1])*(u[0]-a[0])>0:break
    h.pop()
   h.append(u)
  return h
 return np.array(chain(pts)[:-1]+chain(pts[::-1])[:-1] if len(pts)>1 else pts,dtype=np.int64)
def ac(ds,sep=S):
 # Synchronous rounds, independent of the original graph-based/asynchronous check.
 cur=ds;trace=[]
 for _ in range(100):
  sizes=list(map(len,cur));trace.append(sizes)
  if min(sizes)==0:return False,trace
  hs=[hull(r) for r in cur];nxt=[]
  for i,rt in enumerate(cur):
   r=rt
   for j,h in enumerate(hs):
    if i==j:continue
    # max of distance to all corners of j, using the farthest corner of each rectangle i.
    g=np.maximum(abs(r[:,None,:2]-h),abs(r[:,None,2:]-h));support=np.max(np.sum(g*g,axis=2),axis=1)>=sep**2;r=r[support]
    if not len(r):break
   nxt.append(r)
  if list(map(len,nxt))==sizes:return True,trace
  cur=nxt
 raise RuntimeError('arc consistency resource limit')
def score(q):
 from autoresearch.common.metric_v20 import evaluate_single_puzzle
 from refit import checks
 data=[{'square_id':str(i),**{k:str(v) for k,v in row.items()}} for i,row in enumerate(q)]
 _,__,s,msg=evaluate_single_puzzle(len(q),data);ls=checks(np.array([[float(r[k]) for k in ['x','y','angle']] for r in q]));need(msg=='ok' and all(v['reason']=='ok' for v in ls.values()),'fixture invalid');return dict(n=len(q),side=s,routes=ls)
def cellcontrol(q,p):
 s={tuple(v) for v in p};pts=[]
 for r in q:
  k=tuple(int((r[t]*S)//H)*H+H//2 for t in ['x','y']);need(k in s,'known real center omitted from grid');pts.append(k)
 return np.array(pts)
def wall(q,xmax=D('10.999'),ymax=D('10.999')):
 for r in q:
  h=D('.5') if r['angle']==0 else D('.707106782');need(min(r['x'],r['y'],xmax-r['x'],ymax-r['y'])>=h,'known witness not in specified box')
def robust(q):
 global C
 mode=json.load(open('motion_cover.json'));covers=mode['covers'];d=mode['move_microns'];need(d==17500,'unexpected guard')
 C0=C;C=10000;rout=[]
 for flip in (False,True):
  b=[dict(r,x=D('10.999')-r['x'],angle=-r['angle']) for r in q] if flip else q
  pts=outer(b,move=d);ds,bs=setup(pts,covers);idx=3
  need([len(x) for x in ds]==[3,3,8,8,3,3],'cover changed');need(all(b[0]>9*S for b in bs[idx]),'not right component')
  # In each orientation, any feasible center with x>9 is covered only by component 3.
  need(all(b[2]<9*S for j,bb in enumerate(bs) if j!=idx for b in bb),'ambiguous right component')
  # The original left bins reflect into x>9. Outside both opened lobes only 4x3 are available.
  need(all(Z-b[2]>9*S for b in bs[2]),'mirror range')
  ok,tr=ac(ds[idx]);need(not ok,'right open lobe survived');rout.append(dict(flip=flip,coarse_cells=10000,retained=len(pts),rounds=tr))
 C=C0;return dict(max_Hausdorff_motion='.0175',lobe_capacity=7,total_bound=109,checks=rout)
def test():
 q=raw('actual109.csv');need(len(q)==109,'wrong witness');wall(q);p=outer(q[:83]);groups,boxes=setup(p)
 out={'retained_center_cells':len(p),'whole_witness':score(q),'lobes':[]}
 for i in (2,3):
  valid,trace=ac(groups[i]);need(not valid,'8-domain exclusion failed')
  l=[r for r in q[83:] if (r['x']<3 if i==2 else r['x']>8) and 3<r['y']<8];need(len(l)==7,'wrong lobe fixture');cellcontrol(l,p)
  # Assign known seven to distinct bins containing their true centers; on their occupied
  # seven required domains nothing may contradict these placements.
  def locate(r):return [k for k,b in enumerate(boxes[i]) if all(D(int(b[j]))<=r[c]*S<=D(int(b[j+2])) for j,c in enumerate(('x','y')))]
  import itertools
  inds=next((v for v in itertools.product(*(locate(r) for r in l)) if len(set(v))==7),None);need(inds is not None,'seven to bins')
  viable,tr=ac([groups[i][k] for k in inds]);need(viable,'seven incorrectly excluded')
  out['lobes'].append(dict(index=i,eight_rounds=trace,known_seven_bins=inds,known_seven_still_supported=viable))
 # Matched loosened test: move the left wall outward 1.01, represented by translating every
 # frozen tile right 1.01 in a wider rectangular box. All 83 constituents remain and their
 # physical geometry is regenerated. Build eight fresh, axis-aligned squares in two columns.
 zshift=D('1.01');b=[dict(r,x=r['x']+zshift) for r in q[:83]]
 add=[dict(x=zshift+D('-.500004')+i*D('1.000007'),y=D('3.500006')+j*D('1.000007'),angle=D(0)) for i in range(2) for j in range(4)]
 wall(b+add,xmax=D('12.009'));pw=outer(b,Z+1010000,Z);cells=cellcontrol(add,pw)
 # Leave 0.10 center freedom in either direction around each fixture center, using the
 # rebuilt necessary center cells. Check every domain survives the exact same propagation.
 wds=[]
 for xy in cells:
  v=pw[(np.abs(pw-xy)<=100000).all(1)];wds.append(np.c_[v-H//2,v+H//2])
 aa,tr=ac(wds);need(aa,'widened eight wrongly excluded');out['widened_8']=dict(added=8,wall_relaxation='1.01',passes_rebuilt_center_cells=True,support_trace=tr,v20=score(b+add))
 out['robust']=robust(q[:83]);return out
if __name__=='__main__':print(json.dumps(test(),indent=2))
