"""Windmill of independent triangular or split-polygon grain chambers."""
import argparse,itertools as it,math,json
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from ..ultra_transfer.experiment import routes
from ..ultra_transfer.score import polish
from autoresearch.common.geometry import groups,grid_side
from autoresearch.common.score_official import verify
EPS=2e-7
def clip(q,n,h):
 out=[]
 for p,r in zip(q,q[1:]+q[:1]):
  a=p@n-h;b=r@n-h
  if a<=1e-12:out.append(p)
  if (a<0<b) or (a>0>b):out.append(p+(r-p)*a/(a-b))
 ans=[]
 for v in out:
  if not ans or np.linalg.norm(v-ans[-1])>1e-10:ans.append(v)
 if len(ans)>1 and np.linalg.norm(ans[0]-ans[-1])<1e-10:ans.pop()
 return ans
def modpoly(A,B,r=None):
 p=[np.array(x) for x in [(0.,0.),(A,0.),(0.,B)]]
 return [p] if not r else [clip(p,np.array([1.,0.]),A*r),clip(p,np.array([-1.,0.]),-A*r)]
def width(p,y):
 along=[]
 for x,z in zip(p,p[1:]+p[:1]):
  d=z[1]-x[1]
  if abs(d)<1e-12:
   if abs(y-x[1])<1e-9:along.extend([x[0],z[0]])
   continue
  t=(y-x[1])/d
  if -1e-9<=t<=1+1e-9:along.append(x[0]+(z[0]-x[0])*t)
 return min(along),max(along)
def poses(p,t):
 # Rotate chamber coordinates to tile orientation, erode by support along each edge.
 c,s=math.cos(t),math.sin(t);D=np.array([[c,s],[-s,c]]);r=[np.asarray(z)@D.T for z in p];q=list(r)
 for a,b in zip(r,r[1:]+r[:1]):
  e=b-a;n=np.array([e[1],-e[0]]);norm=np.linalg.norm(n)
  if norm<=1e-12:continue
  q=clip(q,n,a@n-(.5*sum(abs(n))+EPS*norm))
  if len(q)<3:return []
 y=sorted(set(z[1] for z in q));ws=[b-a for a,b in (width(q,z) for z in y)]
 gap=1+2*EPS;caps=[]
 for m in range(1,2+int(max(ws)/gap)):
  d=(m-1)*gap+EPS;zz=[z for z,w in zip(y,ws) if w>=d]
  for a,b,e,f in zip(y,y[1:],ws,ws[1:]):
   if min(e,f)<d<max(e,f):zz.append(a+(d-e)*(b-a)/(f-e))
  if zz:caps.append((m,min(zz),max(zz)))
 if not caps:return []
 # Earliest reachable last coordinate for each cardinality and rows used.
 row={0:(-np.inf,[])};best=[]
 while row:
  next_={}
  for n,(pos,used) in row.items():
   for m,a,b in caps:
    u=max(a,pos+gap)
    if u>b+1e-10:continue
    if n+m not in next_ or next_[n+m][0]>u:next_[n+m]=(u,used+[(m,u)])
  row=next_
  if row and max(row)>sum(m for m,u in best): best=row[max(row)][1]
 out=[]
 for m,y0 in best:
  a,b=width(q,y0);cen=.5*(a+b)
  for j in range(m):
   x=cen+(j-(m-1)/2)*gap;u,v=np.array([x,y0])@D
   out.append((float(u),float(v),t))
 return out
def panel(p,menu):
 return sorted([(t,poses(p,t)) for t in menu],key=lambda z:(-len(z[1]),min(z[0],np.pi/2-z[0])))
def get_core(L,A,B):
 size=math.hypot(A,B);m=math.floor(size/(1+2*EPS));a=math.atan2(A,B);c,s=math.cos(a),math.sin(a);D=np.array([[c,s],[-s,c]]);g=1+2*EPS
 return m,[(x,y,a) for u,v in it.product(range(m),repeat=2) for x,y in [np.array([g*(u-(m-1)/2),g*(v-(m-1)/2)])@D+L/2]]
def merge(L,A,B,parts):
 m,cores=get_core(L,A,B);Q=list(cores)
 for r,tiles in enumerate(parts):
  for x,y,t in tiles:
   for _ in range(r):x,y=L-y,x
   Q.append((x,y,(t+r*np.pi/2)%(np.pi/2)))
 return Q
def controls():
 out=poses(modpoly(4.01,4.01)[0],0.);assert len(out)==6,len(out)
 pos=routes([tuple(repr(float(v)) for v in x) for x in out]);assert all(pos)
 L=6.02;A=4.01;B=L-A;r=poses(modpoly(A,B)[0],0.);N,Q=get_core(L,A,B)
 assert N==4 and len(r)>=2,(N,len(r))
 y=merge(L,A,B,[r]*4)
 two=routes([tuple(repr(float(v)) for v in x) for x in y]);assert all(two)
 return dict(triangle_n=len(out),triangle_sides=pos,composite_n=len(y),composite_sides=two,composite_witness=y)
def run(L,ang,spacing):
 menu=np.arange(ang)*np.pi/(2*ang);all_=[];tri_bank={}
 b0=F(11,20);l0=F(str(L));h=F(str(spacing))
 values=[float(b0+i*h) for i in range(math.ceil((l0/2-b0)/h)+1) if b0+i*h<=l0/2]
 for m in range(math.ceil(L/math.sqrt(2)),math.floor(L)+1):
  b=.5*(L-math.sqrt(2*m*m-L*L))
  for d in (-.002,-.00001,.00001,.002):
   if 0<b+d<=L/2:values.append(b+d)
 for B in sorted(set(values)):
  A=L-B;p=modpoly(A,B)[0];fits=panel(p,menu);core,N=get_core(L,A,B);base=len(poses(p,0.));best=fits[0];rr=[z for z in fits if len(z[1])>=max(1,len(best[1])-1)] or fits[:1]
  rec=dict(A=A,B=B,core=core,axis_chamber=base,best_chamber=len(best[1]),best_bearing=float(best[0]),total=core*core+4*len(best[1]))
  all_.append(rec);tri_bank[B]=rr
 best_b=sorted(all_,key=lambda t:(-t['total'],t['B']))[:10];tests=[]
 for key in best_b:
  A,B=key['A'],key['B']
  for u in [.22,.35,.47,.58,.7,.81]:
   f,g=modpoly(A,B,u);U,V=panel(f,menu),panel(g,menu);a,p=U[0];b,q=V[0]
   bestpair=max([(x,y) for x,y in it.product(U[:4],V[:4]) if abs(math.sin(2*(x[0]-y[0])))>1e-3 and x[1] and y[1]],key=lambda t:len(t[0][1])+len(t[1][1]),default=None)
   rec=dict(A=A,B=B,split=u,core=key['core'],unit_chamber_count=len(p)+len(q),total=key['core']**2+4*(len(p)+len(q)),independent_bearings=[float(a),float(b)],chamber_poses=p+q)
   if bestpair:
    (p0,P),(q0,Q)=bestpair;rec['mixed_bearings']=[float(p0),float(q0)];rec['mixed_poses']=P+Q;rec['mixed_total']=key['core']**2+4*(len(P)+len(Q))
   tests.append(rec)
 return all_,tri_bank,tests
def witness(L,item,poses_):
 A,B=item['A'],item['B'];Q=merge(L,A,B,[poses_]*4);raw=[tuple(repr(float(x)) for x in q) for q in Q];r=routes(raw);assert all(r),r
 s,w=polish(np.asarray(Q));p=routes(w) if w else None
 return dict(n=len(Q),A=A,B=B,raw_sides=r,raw=raw,polished=s,polished_sides=p,polished_witness=w)
def main():
 a=argparse.ArgumentParser();a.add_argument('output',type=Path);a.add_argument('--L',type=float,default=12.98);a.add_argument('--angles',type=int,default=24);a.add_argument('--B-step',type=float,default=.065)
 a.add_argument('--baseline',type=Path,default=Path('submission_13.csv'));q=a.parse_args();ctl=controls();L=q.L
 rec,pan,splits=run(L,q.angles,q.B_step)
 top=max(rec,key=lambda x:x['total']);w=witness(L,top,pan[top['B']][0][1])
 b=max(splits,key=lambda x:x['total']);u=witness(L,b,b['chamber_poses'])
 mix=max((x for x in splits if 'mixed_total'in x),key=lambda x:x['mixed_total'],default=None)
 out=[w,u]+([witness(L,mix,mix['mixed_poses'])] if mix else [])
 base={n:r for n,r in groups(q.baseline) if n in [x['n'] for x in out]}
 for p in out:
  n=p['n'];p['S13_side']=float(verify((n,base[n]))[2]) if n in base else grid_side(n)
 d=dict(control=ctl,L=L,angle_count=q.angles,unsplit_trials=rec,independent_split_trials=splits,champions=out)
 q.output.write_text(json.dumps(d,indent=2));print([(p['n'],p['polished'],p['S13_side']) for p in out])
if __name__=='__main__':main()
