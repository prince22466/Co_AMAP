from solver import *
def local(q,sym,t):
 n=len(q);K=3*n;L=length(q);i,j=cKDTree(q[:,:2]).query_pairs(1.63,output_type='ndarray').T;d=q[i,:2]-q[j,:2];u,H=separating_axes(q,i,j);gap=(d*u).sum(1)-H;keep=gap<.13;i=i[keep];j=j[keep];d=d[keep];u=u[keep];gap=gap[keep]
 ph=np.arctan2(u[:,1],u[:,0]);is_i=abs(np.sin(2*(ph-q[i,2])))<1e-10;o=np.where(is_i,i,j);b=np.where(is_i,j,i);a=q[b,2]-q[o,2];co=np.cos(a);si=np.sin(a);proj=(u*d).sum(1);du=-d[:,0]*u[:,1]+d[:,1]*u[:,0];RR=[];CC=[];VV=[];rhs=[];ind=0
 def add(cols,vals,z):
  nonlocal ind
  k=len(z);A=np.arange(ind,ind+k);ind+=k;rhs.extend(z);RR.extend(np.repeat(A,len(cols)));cc=np.broadcast_arrays(*cols);vv=np.broadcast_arrays(*vals);CC.extend(np.stack(cc,axis=1).ravel());VV.extend(np.stack(vv,axis=1).ravel())
 for s in (-1,1):
  for v in (-1,1):
   rad=.5*(s*co+v*si);rd=.5*(-s*si+v*co);z=proj-.5-rad;use=z-gap<t*3+.005
   h=use;x=u[h,0];y=u[h,1];add([3*i[h],3*i[h]+1,3*j[h],3*j[h]+1,3*o[h]+2,3*b[h]+2],[-x,-y,x,y,-du[h]-rd[h],rd[h]],z[h]-PAD)
 co=np.cos(q[:,2]);si=np.sin(q[:,2]);ix=np.arange(n)
 for s in (-1,1):
  for v in (-1,1):
   rad=.5*(s*co+v*si);rd=.5*(-s*si+v*co)
   for k in (0,1):
    for sign in (-1,1):
     z=L/2-sign*q[:,k]-rad;h=z<.2;ones=np.ones(sum(h));add([3*ix[h]+k,3*ix[h]+2,np.full(sum(h),K)],[sign*ones,rd[h],-.5*ones],z[h]-PAD)
 B=coo_matrix((VV,(RR,CC)),shape=(ind,K+1)).tocsr()@block_diag((sym.M,np.ones((1,1)))).tocsr();ang=np.asarray(sym.M[np.arange(2,K,3)].power(2).sum(0)).ravel()>0;radius=np.where(ang,t,min(.045,3.8*t));J=len(ang)
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');res=linprog(np.r_[np.zeros(J),1.],A_ub=B,b_ub=rhs,bounds=[*zip(-radius,radius),(-.10,.10)],method='highs',options={'threads':1,'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
 if not res.success:return None
 w=q+(sym.M@res.x[:-1]).reshape(-1,3);return fixed(w,sym,.13)
def rounds(q,s,steps):
 trail=[]
 for t in steps:
  w=local(q,s,t)
  if w is not None:
   a=length(w);trail.append(float(a))
   if a<length(q)-2e-10:q=w
  else:trail.append(None)
 return q,trail
