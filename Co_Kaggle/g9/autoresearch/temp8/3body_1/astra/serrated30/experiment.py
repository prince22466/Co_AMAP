"""Nonconvex five-square modules with translating bodies, independent bearings and continuous sliding tips."""
import sys,itertools,json,math,time,warnings
from pathlib import Path
import numpy as np
from scipy.optimize import minimize,linprog,milp,Bounds,LinearConstraint
from scipy import sparse
from refit import checks
warnings.filterwarnings('ignore',message='Unrecognized options detected:')
PITCH=1+3e-7;PAD=8e-7
def half(t):return .5*(abs(np.cos(t))+abs(np.sin(t)))
def dh(t):return .5*(-np.sign(np.cos(t))*np.sin(t)+np.sign(np.sin(t))*np.cos(t))
def state(mod):
 m=len(mod);gid=np.repeat(np.arange(m),5);q=np.tile([[-.5,-.5],[-.5,.5],[.5,-.5],[.5,.5],[1.5,0.]],(m,1))*PITCH
 a=mod[gid,2];e=np.c_[np.cos(a),np.sin(a)];f=np.c_[-np.sin(a),np.cos(a)]
 v=q[:,0,None]*e+q[:,1,None]*f;s=np.zeros_like(f);s[4::5]=f[4::5]
 d=v+s*mod[gid,3,None]
 return mod[gid,:2]+d,gid,a,v,s,np.c_[-d[:,1],d[:,0]]
def soft(mod,L,steps):
 m=len(mod);n=5*m;i,j=np.triu_indices(n,1);idx=i//5!=j//5;i,j=i[idx],j[idx];old=mod.copy()
 def loss(xx):
    x=xx.reshape(m,4);pos,g,a,_,s,rot=state(x)
    theta=np.c_[a[i],a[i]+np.pi/2,a[j],a[j]+np.pi/2];U=np.stack((np.cos(theta),np.sin(theta)),2)
    d=pos[j]-pos[i];proj=np.einsum('ijk,ik->ij',U,d);win=abs(proj).argmax(1);ii=np.arange(len(i));u=U[ii,win]*np.sign(proj[ii,win])[:,None]
    delta=a[i]-a[j];h=.5+half(delta);gap=abs(proj[ii,win])-h;bad=np.maximum(PAD-gap,0);w=-2*bad
    grad=np.zeros((n,4));np.add.at(grad,i,-w[:,None]*np.c_[u,np.sum(u*rot[i],1),np.sum(u*s[i],1)])
    np.add.at(grad,j,w[:,None]*np.c_[u,np.sum(u*rot[j],1),np.sum(u*s[j],1)])
    np.add.at(grad[:,2],i,-w*dh(delta));np.add.at(grad[:,2],j,w*dh(delta))
    pivot=np.where(win<2,i,j);np.add.at(grad[:,2],pivot,w*(-u[:,1]*d[:,0]+u[:,0]*d[:,1]))
    ext=half(a)[:,None];low=np.maximum(0,ext+PAD-pos);high=np.maximum(0,pos+ext+PAD-L)
    wp=2*(high-low);grad[:,:2]+=wp;grad[:,2]+=np.sum(wp*rot,1)+2*np.sum(low+high,1)*dh(a);grad[:,3]+=np.sum(wp*s,1)
    total=bad@bad+np.sum(low*low)+np.sum(high*high);g0=grad.reshape(m,5,4).sum(1)
    return total+1e-8*np.sum((x-old)**2),(g0+2e-8*(x-old)).ravel()
 lb=old-np.array([.88,.88,.40,2]);ub=old+np.array([.88,.88,.40,2]);lb[:,3]=-PITCH/2;ub[:,3]=PITCH/2
 r=minimize(loss,old.ravel(),jac=True,method='L-BFGS-B',bounds=list(zip(lb.ravel(),ub.ravel())),options={'maxiter':steps,'gtol':1e-9,'ftol':1e-13})
 return r.x.reshape(m,4),float(r.fun)
def hard(m0,box=(6.55,6.55),free=True,disj=False,span=.26,timecap=4):
 mod=m0.copy();m=len(mod);pos,g,a,base,s,_=state(mod);n=len(g);N=3*m+1
 mat=[];lb=[];ub=[];rows=[];rhs=[]
 for pt in mod:
    lb.extend([pt[0]-span,pt[1]-span,-PITCH/2 if free else pt[3]])
    ub.extend([pt[0]+span,pt[1]+span,PITCH/2 if free else pt[3]])
 lb.append(0);ub.append(max(box));lo,hi=np.array(lb),np.array(ub)
 def add(ids,cs,b):rows.append((ids,cs));rhs.append(b)
 def coeff(i,u):
    mid=g[i];z=np.zeros(N);z[3*mid:3*mid+2]=u;z[3*mid+2]=u@s[i];return z
 def row(z,b,bi=None,M=0):
    idx=np.flatnonzero(z).tolist();v=z[idx].tolist()
    if bi is not None:idx.append(bi);v.append(M)
    add(idx,v,b)
 for i in range(n):
    for d in range(2):
        u=np.eye(2)[d];z=coeff(i,u);h=half(a[i])+PAD
        row(-z,base[i,d]-h);row(z,box[d]-base[i,d]-h);z[N-1]=-1;row(z,-base[i,d]-h)
 for i,j in itertools.combinations(range(n),2):
    if g[i]==g[j]:continue
    ang=np.unique(np.round(np.mod([a[i],a[i]+np.pi/2,a[j],a[j]+np.pi/2],np.pi),12));U=np.c_[np.cos(ang),np.sin(ang)];U=np.r_[U,-U]
    target=.5+half(a[i]-a[j])+PAD
    Z=np.array([coeff(j,u)-coeff(i,u) for u in U]);B=target-U@(base[j]-base[i]);mn=Z@((lo+hi)/2)-abs(Z)@((hi-lo)/2)-B;mx=Z@((lo+hi)/2)+abs(Z)@((hi-lo)/2)-B
    if np.max(mn)>=1e-9:continue
    if disj:poss=np.flatnonzero(mx>=-1e-9)
    else:poss=[np.argmax(U@(pos[j]-pos[i]))]
    if not len(poss):return {'status':'no possible separating face'},None
    bs=[]
    for k in poss:
        if len(poss)==1:row(-Z[k],-B[k]);continue
        ix=len(lb);lb.append(0);ub.append(1);bs.append(ix);M=max(0.,-mn[k])+2e-8;row(-Z[k],-B[k]+M,ix,M)
    if bs:add(bs,[-1]*len(bs),-1)
 I=[];J=[];V=[]
 for r,(ix,v) in enumerate(rows):I.extend([r]*len(ix));J.extend(ix);V.extend(v)
 A=sparse.coo_matrix((V,(I,J)),shape=(len(rhs),len(lb))).tocsc();c=np.zeros(len(lb));c[N-1]=1
 if len(lb)>N:r=milp(c,integrality=np.r_[np.zeros(N),np.ones(len(lb)-N)],bounds=Bounds(lb,ub),constraints=LinearConstraint(A,-np.inf,rhs),options={'threads':1,'time_limit':timecap,'mip_feasibility_tolerance':1e-8})
 else:r=linprog(c,A_ub=A,b_ub=rhs,bounds=list(zip(lb,ub)),method='highs',options={'threads':1,'primal_feasibility_tolerance':1e-9})
 out={'status':r.message,'raw_side':r.fun if r.fun is not None else None}
 if r.x is None:return out,None
 y=r.x[:3*m].reshape(m,3);mod[:,:2]=y[:,:2];mod[:,3]=y[:,2];p,g,a,_,_,_=state(mod);v=np.c_[p,a]
 out.update(module_angles=mod[:,2].tolist(),sliders=mod[:,3].tolist());return out,v
def gate():
 m=np.array([[1.03,1.,0.,0.],[3.97,1.,np.pi,0.]])
 out={}
 for name,free in [('fixed',False),('sliding',True)]:
    o,w=hard(m,(5.00002,2.00002),free,True,.30);out[name]=o
    if w is not None:o['v20']=checks(w);np.savetxt('control.csv',w,delimiter=',',fmt='%.16g')
 if out['fixed'].get('raw_side') is not None or not all(v['side'] and float(v['side'])<5.00002 for v in out['sliding']['v20'].values()):raise ValueError(out)
 Path('gate.json').write_text(json.dumps(out,indent=2)+'\n');print(out,flush=True)
def experiment(key,tilt):
 seed=json.load(open('seeds.json'))[key];m=np.array(seed['modules']);m[:,3]*=PITCH
 rng=np.random.default_rng(550+key);sign=np.where(rng.normal(size=len(m))>=0,1,-1);m[:,2]+=np.deg2rad(tilt)*sign
 mid,e1=soft(m,6.005,155);fin,e2=soft(mid,5.98,210)
 o,w=hard(fin);r=dict(key=key,start_degrees=tilt,soft5_98=e2,hard=o,final_modules=fin.tolist())
 if w is not None:r['v20']=checks(w)
 if w is not None and all(v['side'] and float(v['side'])<6 for v in r['v20'].values()):np.savetxt(f'candidate_{key}_{tilt}.csv',w,delimiter=',',fmt='%.16g')
 fn=f'trial_{key}_{tilt}.json';Path(fn).write_text(json.dumps(r,indent=2)+'\n');print(fn,o.get('raw_side'),e2,flush=True)
if __name__=='__main__':
 if sys.argv[1]=='gate':gate()
 else:experiment(int(sys.argv[1]),int(sys.argv[2]))
