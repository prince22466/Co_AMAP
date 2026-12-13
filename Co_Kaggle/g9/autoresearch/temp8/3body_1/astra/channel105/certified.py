"""Conservative continuous-channel cardinality certificate, interval trig + integer SAT/ordered DP."""
import csv,hashlib,io,itertools,json,math,sys
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import mpmath as mp
iv=mp.iv;iv.dps=55;q=iv.mpf
S=1000000;A=36;du=35000;dv=25000;W=F('10.707107781186556')
# A looser centered box includes ALL translations of the strict target box that keep the 90 fixed tiles.
HALFBOX=5353555; NHOST=90
def floor_checked(x):
 k=math.floor(float(x.mid)*S);assert q(k)/S<=x.a and x.b<q(k+1)/S;return k
def approx(x):
 # Explicitly verify a uniform one-millionth error around each representative.
 k=round(float(x.mid)*S);assert x.a>=q(k-1)/S and x.b<=q(k+1)/S
 return k
def input(src):
 g=[];raw=[]
 with src.open('rb') as f:
  head=f.readline()
  for l in f:
   if l.split(b',',2)[1]==b'104':raw.append(l)
   if len(raw)==104:break
 assert len(raw)==104;rr=list(csv.DictReader(io.StringIO((head+b''.join(raw)).decode())))
 for i,r in enumerate(rr):
  assert int(r['square_id'])==i
  if i not in (45,91) and i<92:assert F(r['angle'])==0;g.append([F(r[k]) for k in ('x','y')])
 assert len(g)==90
 wall=[]
 for k in (0,1):
  l=min(z[k]-F(1,2) for z in g);h=max(z[k]+F(1,2) for z in g)
  # A translated interval of width W containing [l,h] lies inside [h-W,l+W].
  assert F(-HALFBOX,S)<h-W and l+W<F(HALFBOX,S)
  wall.append(dict(fixed_min=str(l),fixed_max=str(h),physical_span=str(h-l),box_center_abs_upper=str(max(abs(l+W/2),abs(h-W/2)))))
 cs=np.array([[int(v*S) for v in z] for z in g],dtype=np.int64)
 return cs,dict(owner_csv='S13 n104, terminating at row id 103',count=90,receiver_group_sha256=hashlib.sha256(head+b''.join(raw)).hexdigest(),held_ids='0..44 and 46..90',removed_ids=[45,91,*range(92,104)],allowed_box_side=str(W),directions=wall)
def trig():
 ph=[-iv.pi/4+(q(j)+q('.5'))*(iv.pi/(2*A)) for j in range(A)];hc=iv.pi/(4*A)
 s=approx(q(1)/iv.sqrt(q(2)));halfinner=floor_checked(q('.5')/(iv.cos(hc)+iv.sin(hc)))-1
 U=[];world=[]
 for a in ph:
  U.append([(approx(iv.cos(a)),approx(iv.sin(a))),(-approx(iv.sin(a)),approx(iv.cos(a)))])
  b=iv.pi/4-a;world.append([approx(iv.cos(b)),approx(iv.sin(b))])
 H=np.zeros((A,A),dtype=np.int64)
 for i,a in enumerate(ph):
  for j,b in enumerate(ph):
   L=abs(iv.cos(a-b))+abs(iv.sin(a-b))
   H[i,j]=halfinner+(halfinner*(approx(L)-1))//S
 return s,halfinner,np.asarray(U,dtype=np.int64),np.array(world,dtype=np.int64),H
def grid(src):
 G,spec=input(src);r,hh,Uax,world,H=trig();scale=7600000
 assert F(scale,S)>F(HALFBOX,S)*F(141422,100000) and q('1.41422')>iv.sqrt(q(2))
 u=np.arange(-math.ceil(scale/du),math.ceil(scale/du)+1,dtype=np.int64)*du;v=np.arange(-math.ceil(scale/dv),math.ceil(scale/dv)+1,dtype=np.int64)*dv
 uu,vv=np.meshgrid(u,v,indexing='ij')
 # True midpoint world components use 1/sqrt(2), which differs from r/S by at most 1/S.
 # Flooring and coefficient error gives component error <17/S throughout these axes.
 X=(uu+vv)*r//S;Y=(uu-vv)*r//S;assert (max(abs(u))+max(abs(v)))/S+1<17
 P=np.c_[X.ravel(),Y.ravel()];del X,Y,uu,vv
 # KD-tree is ONLY an obstacle-label proposal: any subset works for a sound upper. All projections
 # and contact tests following the lookup use integer inequalities; untested obstacles cannot exclude.
 nb=cKDTree(G.astype(float)).query(P.astype(float),k=5,workers=1)[1]
 d=P[:,None,:]-G[nb];cg=S//2-2  # Each square of halfside cg around truncated center lies in real host.
 # For any possible center in a cell, its true radius-1/2 disk contains a midpoint disk
 # after (half diagonal + integer XY conversion error). 26 micro > sqrt(2)*17 micro.
 dr=(math.isqrt(du*du+dv*dv)+2)//2+27;disk=S//2-dr
 dd=np.maximum(abs(d)-cg,0);dist2=(dd*dd).sum(2)
 ok=(np.abs(P).max(1)+disk<=HALFBOX)&(dist2>=disk*disk).all(1);m=np.where(ok)[0];up,vp=np.unravel_index(m,(len(u),len(v)));d=d[m];P=P[m]
 B=np.zeros((len(v),A,len(u)),bool);inner=hh-dr
 for a,(c,s) in enumerate(world):
  # any true tile of this angle class contains a common exact-bearing inner square with halfside
  # >=inner centered at our fixed integer XY; each tabulated basis coordinate has error <=1/S.
  cs=abs(c)+abs(s)-2
  guard=abs(d[:,:,0])+abs(d[:,:,1])
  au=abs(d[:,:,0]*c+d[:,:,1]*s)+guard;av=abs(-d[:,:,0]*s+d[:,:,1]*c)+guard
  overlaps=(abs(d[:,:,0])*S<cg*S+inner*cs)&(abs(d[:,:,1])*S<cg*S+inner*cs)&(au<inner*S+cg*cs)&(av<inner*S+cg*cs)
  allow=(abs(P).max(1)*S+inner*cs<=HALFBOX*S)&(~overlaps.any(1));B[vp[allow],a,up[allow]]=1
 return spec,u,v,B,hh,Uax,H
def reach(u,v,B,Uax,H):
 v_idx,j=np.where(B.any(2));act=B[v_idx,j];Y=v[v_idx];ng=len(j);chunks=[];infty=np.int64(1000000000)
 for k in range(0,ng,80):
  e=min(ng,k+80);dy=Y[None,k:e]-Y[:,None];h=H[j[:,None],j[None,k:e]];lb=np.full(dy.shape,infty,np.int64)
  for ar in [Uax[j][:,None,:,:],Uax[j[k:e]][None,:,:,:]]:
   for n in range(2):
    for sign in (-1,1):
     cx=sign*ar[...,n,0];cy=sign*ar[...,n,1]
     # Normal coefficients true in [(c-1)/S,(c+1)/S]; signed delta-v within ±dv of dy.
     # For du_actual >=0, cx+1 is an upper normal coefficient.
     vy=cy*dy+abs(cy)*dv+abs(dy)+dv;need=h*S-vy
     f=np.where(need<=0,0,np.where(cx+1>0,need//np.maximum(1,cx+1),infty))
     lb=np.minimum(lb,f)
  assert np.max(lb)<2*S;chunks.append((k,e,lb))
 nm=len(u);ind=np.broadcast_to(np.arange(nm),act.shape);nxt=np.minimum.accumulate(np.where(act,ind,nm)[:,::-1],axis=1)[:,::-1];nxt=np.c_[nxt,np.full(ng,nm)];rows=np.arange(ng)
 # E[s] is a proved lower bound on the longitudinal center of tile k in group s, not a pose.
 E=u[act.argmax(1)]-du//2;late=np.where(act,u+du//2,-infty).max(1);stats=[]
 for n in range(1,20):
  mask=E<infty
  stats.append(dict(count=n,possible_groups=int(mask.sum()),earliest_lower_micro=int(E[mask].min()) if mask.any() else None))
  if not mask.any():break
  T=np.concatenate([(E[:,None]+lo).min(0) for k,e,lo in chunks]);z=nxt[rows,np.minimum(nm,np.searchsorted(u+du//2,T))];E=np.where(z<nm,np.maximum(T,u[np.minimum(z,nm-1)]-du//2),infty)
  # Strong scalar diagnostic even ignoring holes in final longitudinal domain.
  stats[-1]['min_next_center_overrun_vs_group_upper_micro']=int(np.min(T-late))
 return dict(continuous_outer_discretization={'u_cell_size':str(F(du,S)),'v_cell_size':str(F(dv,S)),'angle_classes':A,'angle_coverage':'full [−pi/4,+pi/4] relative diagonal, including endpoints','center_groups':ng,'outer_cells':int(act.sum()),'outer_v_halfwidth_micro':int(max(abs(Y))+dv//2)},levels=stats,upper=stats[-1]['count']-1)
def go(src):
 spec,u,v,B,hh,ua,H=grid(src);result=reach(u,v,B,ua,H);assert result['upper']==14 and result['levels'][-1]['possible_groups']==0
 return dict(source=spec,scope='90 fixed source-bank poses; all replacement bearings/translations and any common box placement containing the bank at or below stated width; consecutive-order relaxation, no new poses',int_scale=S,common_angular_inradius_micro=hh,result=result,known_full_count_lower_at_width=104,maximum_with_these_banks=90+result['upper'])
if __name__=='__main__':print(json.dumps(go(Path(sys.argv[1])),indent=2))
