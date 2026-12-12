"""Finite individual wall bearings, exact continuous along-wall schedule up to stated float pad. No output target poses."""
import sys,itertools,json,math,hashlib,csv,io
import numpy as np
from pathlib import Path
from transfer_patch import verify,group
W=20.8400;P=2e-8
ANGLES=np.deg2rad(np.arange(-45.,45.01,1.5))
def pose(q,xb,yb):
 xy=q[:,:2]*[xb,yb];a=np.arctan2(yb*np.sin(q[:,2]),xb*np.cos(q[:,2]));r=.5*(abs(np.cos(a))+abs(np.sin(a)));xy-=np.min(xy-r[:,None],axis=0);return np.c_[xy,a]
def swap(q):return np.c_[q[:,1],q[:,0],np.pi/2-q[:,2]]
def ranges(a,y,b,Q,pad=P):
 # collision (open); a=subject bearing and halfside b; Q rows x,y,c,s,halfwidth.
 d=y-Q[:,1];c=np.full(len(Q),np.cos(a));s=np.full(len(Q),np.sin(a));cc,ss,bb=Q[:,2:].T
 f=abs(c*cc+s*ss)+abs(c*ss-s*cc);r=b+bb*f+pad;rr=bb+b*f+pad
 hi=np.full(len(d),np.inf);lo=-hi.copy()
 for u,v,h in [(c,s,r),(-s,c,r),(cc,ss,rr),(-ss,cc,rr)]:
  non=abs(u)>1.e-13;u0=np.where(non,u,1);u1=(-h-v*d)/u0;u2=(h-v*d)/u0
  lt=np.minimum(u1,u2);ht=np.maximum(u1,u2);ok=abs(v*d)<h
  lo=np.maximum(lo,np.where(non,lt,np.where(ok,-np.inf,np.inf)));hi=np.minimum(hi,np.where(non,ht,np.where(ok,np.inf,-np.inf)))
 return lo+Q[:,0],hi+Q[:,0]
def union(lo,hi):
 ids=np.flatnonzero(lo<hi);ids=ids[np.argsort(lo[ids])];ls=[]
 for i in ids:
  a=float(lo[i]);b=float(hi[i])
  if ls and a<=ls[-1][1]+3e-13:ls[-1][1]=max(ls[-1][1],b)
  else:ls.append([a,b])
 return ls
def earliest(LS,x):
 for a,b in LS:
  if x<=a:return x
  if x<b:x=b+P
 return x
def fixed(Q):return np.c_[Q[:,:2],np.cos(Q[:,2]),np.sin(Q[:,2]),np.full(len(Q),.5)]
def input_side(B,ang=ANGLES,half=None,ys=None,xb=None,real=True):
 c=np.cos(ang);s=np.sin(ang);h=.5*(abs(c)+abs(s));b=np.full(len(h),.5) if half is None else half;ys=W-h if ys is None else ys;xl=h+P if xb is None else xb
 Q=B if B.shape[1]==5 else fixed(B);obs=np.c_[np.zeros(len(h)),ys,c,s,b];LS=[];pair=[]
 for a,t,y in zip(ang,b,ys):
  u,v=ranges(a,y,t,Q,P if real else -5e-9);LS.append(union(u,v))
  # for x increasing (prev x=0), minimum forward distance is the right endpoint for incompatible nearest neighbors.
  u,v=ranges(a,y,t,obs,P if real else -5e-9);assert np.all(u<0) and np.all(v>0);pair.append(v+(P if real else -2e-9))
 pair=np.array(pair)
 # In all cases tested drift <0.22, which with unit inscribed disk (or relaxed square test) prevents nonadjacent overlaps.
 hist=[];pred=[];x=np.array([earliest(k,i) for k,i in zip(LS,xl)]);hist.append(x.copy());pred.append(None)
 for n in range(2,23):
  xx=x[np.newaxis,:]+pair;idx=xx.argmin(1);m=xx[np.arange(len(ang)),idx];x=np.array([earliest(l,v) for l,v in zip(LS,m)])
  hist.append(x.copy());pred.append(idx)
 def describe(corner):
  X=W-h[corner] if real else W-xl[corner];corner_ok=not any(a<X<b0 for a,b0 in LS[corner]);nmax=0;last=0
  if not corner_ok:return None
  for n,x in enumerate(hist,1):
   need=x+pair[corner];j=np.argmin(need)
   if need[j]<=X-2e-9:nmax=n;last=int(j)
   else:break
  j=last;v=[]
  for n in reversed(range(nmax)):v.append((float(hist[n][j]),float(ys[j]),float(ang[j])));j=pred[n][j] if n else 0
  return list(reversed(v))
 return dict(leg=[describe(i) for i in range(len(ang))],LS=LS,base_max=max((n for n,xx in enumerate(hist,1) if np.any(xx<=W-xl)),default=0),pair=pair)
def gap(p,q):
 x,y,a=p;u,v,b=q;dx=x-u;dy=y-v;c=np.cos(a);s=np.sin(a);cc=np.cos(b);ss=np.sin(b);return max(abs(c*dx+s*dy),abs(-s*dx+c*dy),abs(cc*dx+ss*dy),abs(-ss*dx+cc*dy))-.5*(1+abs(c*cc+s*ss)+abs(c*ss-s*cc))
def main(o,src):
 bs=group(src,375);raw=list(csv.DictReader(io.StringIO(bs.decode())));q=np.array([[float(r[u])for u in ['x','y','angle']]for r in raw]);cases=[]
 for xx,yy in itertools.product((1,-1),repeat=2):
  T=pose(q,xx,yy);outer=.5*(abs(np.cos(T[:,2]))+abs(np.sin(T[:,2])));ext=(T[:,:2]+outer[:,None]).max(0);Z=swap(T);row={}
  for name,aa in [('upright',np.array([0.])),('mixed',ANGLES)]:
   t=input_side(T,aa);r=input_side(Z,aa);ans=[];only=[];fixed_pitch=[];audits=[]
   for ci,a in enumerate(aa):
    # Right axis swaps x/y orientation: square-equivalent pi/2-a == -a mod pi/2.
    cj=len(aa)-ci-1;tl=t['leg'][ci];rl=r['leg'][cj]
    if tl is None or rl is None:continue
    zr=[(y,x,np.pi/2-v)for x,y,v in rl];score=len(tl)+len(zr)+1;only.append((score,len(tl),len(zr),float(np.rad2deg(a))))
    anchors=tl+zr;corner=W-.5*(abs(np.sin(a))+abs(np.cos(a)));anchors.append((corner,corner,a))
    # Retain whichever prefix pair is actually compatible at the corner; no full target bytes written.
    tests=[]
    for nr in range(len(zr),max(-1,len(zr)-3),-1):
     for nt in range(len(tl),max(-1,len(tl)-3),-1):
      g=min([gap(p,h)for p in tl[:nt][-3:]for h in zr[:nr][-3:]]+[100])
      if g>0:tests.append([nt+nr+1,nt,nr])
    best=max(tests);ans.append(best+[float(np.rad2deg(a))])
    nv,nt,nr=best;side=tl[:nt]+zr[:nr]+[(corner,corner,a)];newsep=min((gap(u,v) for u,v in itertools.combinations(side,2)),default=100.)
    hostsep=min(gap(u,v) for u in side for v in T);minwall=min(min(x,y,W-x,W-y)-.5*(abs(np.cos(z))+abs(np.sin(z))) for x,y,z in side)
    assert newsep>=-2e-10 and hostsep>=-2e-10 and minwall>=-2e-10
    audits.append(dict(n=nv,corner_angle=float(np.rad2deg(a)),minimum_new_new_SAT=float(newsep),minimum_new_donor_SAT=float(hostsep),min_wall=float(minwall)))
    if name=='upright':
     # Fixed-pitch anchored at outer corner, leave a gap if blocked; benchmark only.
     visible=[]
     for mod in [t,r]:
      visible.append(sum(not any(ll<corner-k<rr for ll,rr in mod['LS'][0]) for k in range(1,20)))
     fixed_pitch.append([sum(visible)+1,*visible])
   row[name]=dict(best_true_corner_frame=max(ans)if ans else None,independent_legs_yield_upper_at_tested_angles=max(only)if only else None,free_leg_counts=[t['base_max'],r['base_max']],fixed_pitch=fixed_pitch,best_added_tile_SAT_audit=(next(h for h in audits if h['n']==max(ans)[0] and h['corner_angle']==max(ans)[-1]) if ans else None))
  cases.append(dict(signs=[xx,yy],span=ext.tolist(),rows=row));print(cases[-1],flush=True)
 j=dict(W=W,comparison_owned_scalar_only='20.840664048104',source_sha=hashlib.sha256(bs).hexdigest(),source_v20=verify(bs,375),required=39,finite_angles='-45,+45 incl 1.5 degree',cases=cases)
 (o/'material.json').write_text(json.dumps(j,indent=2))
if __name__=='__main__':main(*map(Path,sys.argv[1:3]))
