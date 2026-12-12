"""Fixed, hard, registered n146 end-bearing test. No global angular or side optimization."""
from pathlib import Path
import math,json,sys
import numpy as np
from itertools import product,combinations
from scipy.optimize import linprog
from autoresearch.temp8.dotty_1.astra63_wing146.seats import place,W,L,p,t,AX,TOP,BOT,G,loadspec
CEN=np.setdiff1d(G,np.r_[TOP,BOT]); SW=loadspec()['window_labels']
def groups(ids,a=t,Q=place(W),r=.35,ax=AX):
 ids=list(map(int,ids)); dct={x:i for i,x in enumerate(ids)}
 R=np.repeat([r]*len(ids),2)
 fixed=[]; options=[]
 for x,y in list(combinations(ids,2))+list(product(ids,ax)):
  d=Q[y,:2]-Q[x,:2];f=int(y in dct)
  if max(abs(d))>1.415+r*(1+f):continue
  C=[];theta=a[x]-a[y]; v=.5*(1+abs(np.sin(theta))+abs(np.cos(theta)))
  for k in sorted(set([a[x],a[y]])):
   for aa in [k,k+np.pi/2]:
    u=np.array([np.cos(aa),np.sin(aa)])
    for sg in (-1,1):
     b=v-sg*d@u
     mx=(1+f)*r*abs(u).sum()
     if mx<b-1e-10:continue
     row=np.zeros(len(R))
     row[2*dct[x]:2*dct[x]+2]=-sg*u
     if f:row[2*dct[y]:2*dct[y]+2]=sg*u
     C.append((row,b,(x,y,aa,sg)))
  if len(C)==0:return None,None,R
  if any(-abs(x)@R>=y for x,y,z in C):continue
  if len(C)==1:fixed+=C
  else:options.append(C)
 return fixed,options,R

from autoresearch.temp8.dotty_1.astra63_wing146.seats import polygon,repair_uniform,exact,save,sha,ROOT as WINGROOT
from scipy.optimize import brentq
ROOT=Path(__file__).resolve().parent
SCOPE=json.loads((ROOT/'scope.json').read_text())
TRIPS=SCOPE['changed_triplets']
WINGS=np.r_[TOP,BOT]
def signed(X,A,drop):
 ids=np.setdiff1d(X,drop);f,B,R=groups(ids,A,r=.2499)
 picked=list(f)
 tip={(56,55),(55,56),(88,89),(89,88)}
 for bb in B:
  x,y=bb[0][2][:2]
  if (x,y) in tip:
   c=[u for u in bb if abs(u[2][2]-np.pi/2)<1e-8]
   if not c:raise RuntimeError('missing tip')
   picked.append(c[0])
  else:picked.append(min(bb,key=lambda z:z[1]))
 P=np.array([a for a,b,n in picked]); y=np.array([b for a,b,n in picked])
 ret=linprog(np.r_[np.zeros(len(R)),1],A_ub=-np.c_[P,np.ones(len(y))],b_ub=-y,bounds=[(-r,r)for r in R]+[(None,None)],method='highs',options={'presolve':False,'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})

 assert ret.success
 return ret,ids,picked

def verify_saved(path,width,labels,theta):
    q=np.loadtxt(path,delimiter=',',skiprows=1,usecols=(3,4,5))
    assert len(labels)==len(q)==len(set(labels))
    z=polygon(q,width)
    assert z['SAT']>0. and z['wall']>=-5e-13
    h=(abs(np.cos(q[:,2]))+abs(np.sin(q[:,2])))/2
    q[:,:2]+=.5*(W-(q[:,:2]+h[:,None]).max(0)-(q[:,:2]-h[:,None]).min(0))
    D=abs(q[:,:2]-place(W)[labels,:2])
    z.update(max_angular_error=abs(q[:,2]-theta[labels]).max(),max_center_shift=D[len(AX):].max(),
             max_frame_shift=D[:len(AX)].max())
    assert z['max_angular_error']<1e-10 and z['max_center_shift']<.25 and z['max_frame_shift']<.00005
    return z

def partial(D,name,X,theta,removed):
    m,ids,edges=signed(X,theta,removed)
    assert m.fun<-1e-6
    q=place(W);q[:,2]=theta;q[ids,:2]+=m.x[:-1].reshape(-1,2)
    labels=np.r_[AX,ids].astype(int)
    q=q[labels]
    before=polygon(q,W)
    assert before['SAT']>-1e-10 and before['wall']>-1e-10
    q,width=repair_uniform(q)
    r=exact(q,width,D,name)
    assert r['side'] and r['side']<=SCOPE['width_gate']
    post=verify_saved(D/r['csv'],r['side'],labels,theta)
    return dict(name=name,remaining=len(labels),removed=removed,labels=labels,assigned_margin=-m.fun,
                posed=before,saved=post,exact=r)

def main():
    D=Path(sys.argv[1]);D.mkdir(exist_ok=True,parents=True)
    records=[]
    assert abs(W-SCOPE['working_width'])<1e-12
    for name,bits in zip(SCOPE['arms'],[(0,0),(1,0),(0,1),(1,1)]):
        theta=t.copy();drop=[]
        for k,b in enumerate(bits):
            if b:theta[TRIPS[k]]=math.radians(SCOPE['changed_degrees'])
            else:drop.append([18,128][k])
        fit,idx,edges=signed(G,theta,[])
        # Feasibility diagnostic only, never score or save overlapping poses.
        active=[dict(labels=e[2][:2],weight=-v) for e,v in zip(edges,fit.ineqlin.marginals) if v<-1.e-7]
        assert fit.fun>0
        wing=partial(D,name+'_wing',WINGS,theta,drop)
        reconnected=partial(D,name+'_with_center',G,theta,drop+[56,88])
        assert all(v in reconnected['labels'] for v in CEN)
        records.append(dict(name=name,changed_labels=np.flatnonzero(abs(t-theta)>1e-6),full146_assigned_deficit=fit.fun,
                     full146_pressure_edges=active,wing=wing,center_reconnected=reconnected))
        print(name,wing['remaining'],reconnected['remaining'],reconnected['exact']['side'],fit.fun)
    def proj(a):return (W-10)*math.sin(a)+(W-9)*math.cos(a)-3-math.sin(a)-math.cos(a)
    report=dict(scope_sha=sha(ROOT/'scope.json'),parent_sha=sha(WINGROOT/'scope.json'),old_angle_deg=math.degrees(t[16]),
               limit_degrees=math.degrees(brentq(proj,math.radians(38.),math.radians(39.6))),
               old_span_margin=proj(t[16]),changed_span_margin=proj(math.radians(38.5)),
               records=records,success=False,broad_fit=False)
    save(D/'receipt.json',report)
    print(report['limit_degrees'],report['changed_span_margin'])
if __name__=='__main__':main()

