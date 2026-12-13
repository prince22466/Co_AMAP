"""Refine genuinely switched layouts while optionally keeping the old normal inadequate."""
import argparse,hashlib,math,json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize,Bounds
from autoresearch.common.geometry import groups
from .hardhinge import PIN,PAD,Model,normalize,share,norm
from ..insert_configuration import fixed_vertices
from .birth import lp

def refine(P,M,N,e,old,hold,T):
 n=len(P);a0=P[:,2];xy=P[:,:2];h0=float(np.max(fixed_vertices(P)))+1e-5
 full_i,full_j=M.i,M.j
 keep=np.linalg.norm(xy[full_j]-xy[full_i],axis=1)<math.sqrt(2)+2*math.sqrt(2)*.16+1e-8
 keep[e]=True
 i,j=full_i[keep],full_j[keep];NN=N[keep];m=len(i);forceold=hold
 if forceold:
  i=np.r_[i,full_i[e]];j=np.r_[j,full_j[e]];NN=np.vstack((NN,old))
 K=len(i);vec=norm(np.column_stack([a0[i]+t*np.pi/2 for t in range(4)]+[a0[j]+t*np.pi/2 for t in range(4)]))
 scores=np.einsum('nk,nak->na',NN,vec)
 labels=np.argmax(scores,axis=1);owner=np.where(labels<4,i,j);point=np.arange(K)
 isrot=scores[point,labels]>1-1e-12
 if forceold:isrot[-1]=False
 own=np.where(isrot,owner,0)
 phi=np.arctan2(NN[:,1],NN[:,0])
 y0=np.r_[P.ravel(),h0];dz=np.zeros(3*n+1);dz[-1]=1.
 limit=np.tile([.16,.16,.055],n)
 def calc(z,jac=False):
  p=z[:-1].reshape(-1,3);q=p[:,:2];a=p[:,2];W=z[-1]
  phi0=phi+np.where(isrot,a[own]-a0[own],0.)
  N1=norm(phi0);V1=np.column_stack((-N1[:,1],N1[:,0]))
  u=norm(a);v=np.column_stack((-u[:,1],u[:,0]))
  dot=lambda q:np.einsum('nk,nk->n',N1,q)
  si,ti,sj,tj=dot(u[i]),dot(v[i]),dot(u[j]),dot(v[j]);D=q[j]-q[i]
  raw=np.einsum('nk,nk->n',N1,D)-.5*(abs(si)+abs(ti)+abs(sj)+abs(tj))
  p0=raw-PAD
  if forceold:p0[-1]=-raw[-1]-1e-6
  c,s=np.cos(a),np.sin(a);w=.5*(abs(c)+abs(s))
  left=(q-w[:,None]-PAD).ravel()
  right=(W-q-w[:,None]-PAD).ravel()
  if not jac:return np.r_[p0,left,right]
  J=np.zeros((K+4*n,3*n+1))
  for d in (0,1):
   J[point,3*i+d]=-N1[:,d];J[point,3*j+d]=N1[:,d]
  h1=.5*(np.sign(si)*ti-np.sign(ti)*si);h2=.5*(np.sign(sj)*tj-np.sign(tj)*sj)
  J[point,3*i+2]=-h1;J[point,3*j+2]=-h2
  J[point,3*own+2]+=np.where(isrot,np.einsum('nk,nk->n',V1,D)+h1+h2,0.)
  if forceold:J[K-1]*=-1.
  mrow=K+np.arange(2*n);k2=np.arange(n).repeat(2);pn=3*k2+np.tile([0,1],n)
  hv=.5*(-s*np.sign(c)+c*np.sign(s))
  J[mrow,pn]=1.;J[mrow+2*n,pn]=-1.;J[mrow,3*k2+2]=-hv[k2];J[mrow+2*n,3*k2+2]=-hv[k2];J[mrow+2*n,-1]=1.
  return J
 bd=Bounds(np.r_[P.ravel()-limit,0.],np.r_[P.ravel()+limit,h0])
 out=minimize(lambda x:x[-1],y0,jac=lambda x:dz,method='SLSQP',bounds=bd,constraints=[{'type':'ineq','fun':calc,'jac':lambda x:calc(x,True)}],
       options=dict(maxiter=T,ftol=1e-11))
 p=out.x[:-1].reshape(-1,3);s=calc(out.x);oldg=float(-s[K-1]-1e-6) if forceold else None
 b=dict(status=int(out.status),steps=int(out.nit),loss=float(out.fun),constraint_minimum=float(min(s)),old_rotating_normal_gap=oldg,enforced_face_change=hold)
 # The smooth solver's last iterate is not a packing. Freeze its proposed bearings and
 # solve *all* linear separator and wall conditions again before publishing any layout.
 angles=p[:,2]
 Nv=N.copy();Nu=norm(phi+np.where(isrot,angles[own]-a0[own],0.))
 Nv[keep]=Nu[:np.count_nonzero(keep)]
 z=lp(angles,M,Nv,P,.16,h0+.05,oldfail=(e,old) if hold else None)
 if z is not None:b['witness']=share(z[0]);b['fixed_angle_repair_bound']=z[1]
 return b
def main():
 a=argparse.ArgumentParser();a.add_argument('input',type=Path);a.add_argument('out',type=Path);a.add_argument('--baseline',type=Path,default=Path('submission_13.csv'));z=a.parse_args();blob=z.baseline.read_bytes();assert hashlib.sha256(blob).hexdigest()==PIN;D=dict(groups(z.baseline));out=[]
 for r in json.loads(z.input.read_text()):
  n=r['n'];p=normalize(D[n]);M=Model(p[:,2]);B=M.choices(p[:,:2]);N=M.uv[np.arange(M.P),B]
  opts=[q for q in r['records'] if q.get('new_endpoint') and q['old_face_gap_on_final']<-1e-6]
  for q in opts:
   X=np.array(q['new_endpoint']['rows'],float);e,k=q['edge'],q['rotated_tile']
   NN=N.copy();U=norm(X[k,2]+np.arange(4)*np.pi/2);NN[e]=U[np.argmax(U@N[e])]
   for hold in (False,True):
    y=refine(X,M,NN,e,N[e],hold,120)
    out.append(dict(n=n,edge=e,arm=q['arm'],tile=k,delta=q['delta'],**y));z.out.write_text(json.dumps(out,indent=2))
    print(n,e,q['arm'],hold,y['status'],y['constraint_minimum'],y.get('witness',{}).get('side'),flush=True)
if __name__=='__main__':main()
