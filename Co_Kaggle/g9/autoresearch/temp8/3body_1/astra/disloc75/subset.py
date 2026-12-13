"""One fixed-target subset lift per already-computed 75-tile state; no new initializations or bearings."""
from experiment import *
from refit import separating_axes
def run(name):
 L=8.98;p=center(np.loadtxt(name+'_soft.csv',delimiter=','),L);n=len(p);h=half(p[:,2,None]);pad=2e-6
 lb=np.maximum(h+pad,p[:,:2]-.82);ub=np.minimum(L-h-pad,p[:,:2]+.82);bad=np.any(lb>ub,1)
 lb[bad]=h[bad]+pad;ub[bad]=L-h[bad]-pad;zl=np.zeros(n);zu=(~bad).astype(float);I=[];J=[];V=[];low=[];high=[]
 def row(js,vs,l,v):I.extend([len(low)]*len(js));J.extend(js);V.extend(vs);low.append(l);high.append(v)
 i,j=np.triu_indices(n,1);u,req=separating_axes(p,i,j);req+=pad # u faces point toward i from j
 for a,b,vec,r in zip(i,j,u,req):
  lo=np.where(vec>=0,lb[a]-ub[b],ub[a]-lb[b])@vec;hi=np.where(vec>=0,ub[a]-lb[b],lb[a]-ub[b])@vec
  if lo>=r:continue
  if hi<r:row([2*n+a,2*n+b],[1.,1.],0,1.);continue
  M=r-lo+1e-8;row([2*a,2*a+1,2*b,2*b+1,2*n+a,2*n+b],np.r_[vec,-vec,-M,-M],r-2*M,np.inf)
 A=sparse.coo_matrix((V,(I,J)),shape=(len(low),3*n)).tocsc()
 c=np.r_[np.zeros(2*n),-np.ones(n)];r=milp(c,integrality=np.r_[np.zeros(2*n),np.ones(n)],bounds=Bounds(np.r_[lb.ravel(),zl],np.r_[ub.ravel(),zu]),constraints=LinearConstraint(A,low,high),options={'threads':1,'time_limit':6,'mip_feasibility_tolerance':1e-8,'mip_rel_gap':0.,'random_seed':19})
 result=dict(status=r.message,upper=None if getattr(r,'mip_dual_bound',None) is None else float(-r.mip_dual_bound),incumbent=None,v20=None)
 if r.x is not None:
  ix=r.x[2*n:]>.5;q=np.c_[r.x[:2*n].reshape(n,2),p[:,2]][ix];ck=checks(q);result.update(incumbent=int(ix.sum()),v20=ck,selected=np.flatnonzero(ix).tolist());print(name,len(q),result['upper'],ck['decimal']['side'],flush=True)
  if all(u['reason']=='ok' for u in ck.values()):np.savetxt(name+'_subset.csv',q,delimiter=',',fmt='%.16g')
 Path(name+'_subset.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':run(sys.argv[1])
