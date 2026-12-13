"""Independent vectorized integer audit, with offset 2-D partition and different guard margins.
Usage: python audit.py source.in. The separate inputs.py verifies the literal fixed source.
"""
import json,sys,math,itertools
import numpy as np
S=1_000_000;H=6_881_950;T=4096;R=707100;F=[];I=np.int64
it=iter(map(int,open(sys.argv[1]).read().split())); bar=[next(it) for _ in range(16)]
for _ in range(2):
 n=next(it);F.append([tuple(next(it) for _ in range(3)) for i in range(n)])
 assert sum((b-a)//S for a,b,y in F[-1])==158 and n<=31
assert next(it,None) is None
# Sensor cores are shared by all phase shifts |epsilon|<=1 micron. We use 2 here
# for a strict proxy and derive the signed chord by interval intersection, not a min-width test.
def labels(cells):
 # One angular interval per batch; rows are xlo,xhi,ylo,yhi,slope_lo,slope_hi. 
 t0,t1=map(int,cells[0,4:]);assert np.all(cells[:,4:]==[t0,t1])
 t=(t0+t1)//2; span=max(t-t0,t1-t);amax=max(abs(t0),abs(t1));anear=0 if t0<=0<=t1 else min(abs(t0),abs(t1))
 den=T*T+anear*anear
 # Exact integer floor of the min wall halfextent. Python ints avoid overflow.
 wall=H-math.isqrt((S*(T+anear))**2//(4*den))
 xy=cells[:,:4].copy();xy[:,::2]=np.maximum(xy[:,::2],-wall);xy[:,1::2]=np.minimum(xy[:,1::2],wall)
 ok=np.all(xy[:,::2]<=xy[:,1::2],axis=1)
 ix=np.flatnonzero(ok);xy=xy[ix];mid=(xy[:,::2]+xy[:,1::2])//2;rad=xy[:,1::2]-mid
 # Two extra microns of transverse erosion; steeper conservative slope guard .709.
 budget=math.isqrt((S//2)**2*den)-np.maximum(T*rad[:,0]+amax*rad[:,1],T*rad[:,1]+amax*rad[:,0])-709_000*span-2*(T+amax)-3
 assert np.all(budget>0)
 den2=T*T+t*t
 # For every coordinate of every point in the guaranteed fixed inner square:
 # maximal world coordinate <= budget*(T+|t|)/den2 <= .709.
 assert np.all(budget*(T+abs(t))<709_000*den2)
 keep=np.ones(len(ix),bool)
 for a in bar:
  u,v=(mid-a).T
  gapbar=(np.maximum(abs(u+v),abs(u-v))-R)*den2-2*T*budget
  gapnew=np.maximum(abs(T*u+t*v),abs(T*v-t*u))-(budget+R*T)
  keep&=(gapbar>=0)|(gapnew>=0)
 ix=ix[keep];mid=mid[keep];budget=budget[keep];out=np.zeros((len(ix),4),dtype=I);legal=np.ones(len(ix),bool)
 def ceildiv(a,n):return -((-a)//n)
 for phase,windows in enumerate(F):
  for axis in (0,1):
   sign=t if axis==0 else -t
   X=mid[:,axis];Y=mid[:,1-axis];lab=out[:,2*phase+axis]
   for tag,(a,b,z) in enumerate(windows,1):
    dy=z-Y
    # Interval for T*dx+sign*dy and T*dy-sign*dx, each in [-budget,budget].
    lo=ceildiv(-budget-sign*dy,T);hi=(budget-sign*dy)//T
    if sign:
     a2=T*dy-budget;b2=T*dy+budget
     if sign<0:a2,b2=-b2,-a2
     lo=np.maximum(lo,ceildiv(a2,abs(sign)));hi=np.minimum(hi,b2//abs(sign))
     have=np.ones(len(lo),bool)
    else: have=abs(T*dy)<budget
    lo+=X+2;hi+=X-2;cut=have&(hi>lo)&(b>lo)&(hi>a)
    left=np.maximum(0,lo-a)//S;right=np.maximum(0,b-hi)//S
    lost=np.where(cut,(b-a)//S-left-right,0);assert np.all(lost>=0)
    legal&=(lost<2)&((lost==0)|(lab==0));lab[lost==1]=tag
 return ix[legal],out[legal]
def refine(c):
 mid=(c[:,::2]+c[:,1::2])//2
 chunks=[]
 for sel in itertools.product((0,1),repeat=3):
  z=c.copy()
  for k,j in enumerate(sel):z[:,2*k+(1-j)]=mid[:,k]
  chunks.append(z)
 return np.concatenate(chunks)
def run():
 # Shift x,y tessellations by different offsets; initial support fully contains [-6.38195,6.38195]^2.
 xs=np.arange(-6_422_000,6_477_999,100_000,dtype=I);ys=np.arange(-6_437_000,6_462_999,100_000,dtype=I)
 xx,yy,tt=np.meshgrid(xs,ys,np.arange(-T,T,256,dtype=I),indexing='ij')
 base=np.stack([xx.ravel(),xx.ravel()+100000,yy.ravel(),yy.ravel()+100000,tt.ravel(),tt.ravel()+256],axis=1)
 hist=[]
 for level in range(7):
  assert len(base)<2_000_000
  K=[];labs=[]
  for t in np.unique(base[:,4]):
   ids=np.flatnonzero(base[:,4]==t);ix,lab=labels(base[ids]);K.append(ids[ix]);labs.append(lab)
  ix=np.concatenate(K);lab=np.concatenate(labs);c=base[ix]
  if not len(c):
   hist.append({'level':level,'input_cells':len(base),'solo_survive':0,'labels':0,'paired_cells':0});break
  uq,gid=np.unique(lab,axis=0,return_inverse=True);G=len(uq)
  lo=np.full((G,2),10**8,dtype=I);hi=-lo.copy()
  for k in (0,1):
   np.minimum.at(lo[:,k],gid,c[:,2*k]);np.maximum.at(hi[:,k],gid,c[:,2*k+1])
  keep=np.zeros(len(c),bool);match_count=0
  for i,sig in enumerate(uq):
   candidate=np.flatnonzero(np.all((uq==sig)|(sig==0)|(uq==0),axis=1))
   farther=np.maximum(abs(lo[i]-hi[candidate]),abs(hi[i]-lo[candidate]))
   candidate=candidate[np.sum(farther*farther,axis=1)>=S*S];match_count+=len(candidate)
   if not len(candidate):continue
   ids=np.flatnonzero(gid==i)
   for j in candidate:
    if np.all(keep[ids]):break
    d=np.maximum(abs(c[ids,::2][:,:2]-hi[j]),abs(c[ids,1::2][:,:2]-lo[j]))
    keep[ids]|=(d*d).sum(axis=1)>=S*S
  hist.append({'level':level,'input_cells':len(base),'solo_survive':len(c),'labels':G,'paired_cells':int(keep.sum())})
  if not np.any(keep):break
  base=refine(c[keep])
 assert hist[-1]['paired_cells']==0
 return dict(status='independent shifted-cover no-pair certificate',levels=hist,visited=sum(z['input_cells'] for z in hist),guard='exact wall isqrt; independently inward-rounded true-square chord; offset x/y partition and 0.709 slope guard')
def fixture_check(name):
 import csv,hashlib
 from decimal import Decimal
 import mpmath as mp
 mp.iv.dps=65;Q=mp.iv.mpf
 with open(name,'rb') as f:assert hashlib.sha256(f.read()).hexdigest()=='adb69da0bde13fed327350065c22554d2e5eb67dc434634edfd61b9b1588eef8'
 with open(name) as f:rows=list(csv.DictReader(f))
 got={}
 for k in (78,157):
  r=rows[k];u=Decimal(r['x'])*S;v=Decimal(r['y'])*S;slope=mp.iv.tan(Q(r['angle']))*T
  l,h=math.floor(float(slope.a)),math.ceil(float(slope.b));assert Q(l)<=slope and slope<=Q(h)
  c=np.array([[math.floor(u),math.ceil(u),math.floor(v),math.ceil(v),l,h]],dtype=I)
  ix,lab=labels(c);assert ix.tolist()==[0];got[str(k)]=lab[0].tolist()
 assert got=={'78':[25,25,25,25],'157':[1,1,1,1]}
 return got
if __name__=='__main__':
 result=run()
 if len(sys.argv)>2:result['physical_174_control_forced_deficit_labels']=fixture_check(sys.argv[2])
 print(json.dumps(result,indent=2))
