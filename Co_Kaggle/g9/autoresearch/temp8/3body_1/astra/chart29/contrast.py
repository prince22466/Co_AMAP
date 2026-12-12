"""One fixed-mean signed-branch contrast, no other trials or angles."""
import sys,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import linprog
from decimal import Decimal as D
from adequacy import data,axes,clusters,need,route
def system(q,sw):
 n=len(q);a=q[:,2];bearing=a.copy();cl=clusters(a)
 for g in cl:bearing[g]=a[g].mean()
 M=[];rhs=[];Q=3e-7
 for i in range(n):
  for j in range(i):
   d=q[i,:2]-q[j,:2];axs,rad=axes(a[i],a[j],d);k=int((axs@d-rad).argmax());ax,r=axes(bearing[i],bearing[j],d);u=ax[k]
   def row(u):
    v=np.zeros(2*n+1);v[2*i:2*i+2]=u;v[2*j:2*j+2]=-u;return v
   if i==15 and j==14:
    need(k==3,'nominated old face');old=row(ax[k]);new=row(ax[1]);ind=len(M);meta=(old,new,r)
    if sw:
     M.extend([old,-old]);rhs.extend([r-.001-Q,r-.001-Q]);u=ax[1]
   M.append(-row(u));rhs.append(-r-Q)
 h=.5*(np.abs(np.cos(bearing))+np.abs(np.sin(bearing)))
 for k in range(2*n):
  w=np.zeros(2*n+1);w[k]=1;w[-1]=-1;M.append(w);rhs.append(-h[k//2]-Q)
 c=np.r_[np.zeros(2*n),1];return c,np.array(M),np.array(rhs),[(float(v)+Q,None)for v in np.repeat(h,2)]+[(0,None)],bearing,meta,ind
def conduct(f,write):
 q=data(f);out={};hashes={};Z={}
 for sw in [False,True]:
  a='switch'if sw else'old';c,M,b,bd,t,meta,ix=system(q,sw);o=linprog(c,A_ub=M,b_ub=b,bounds=bd,method='highs',options={'primal_feasibility_tolerance':1e-9});z=dict(status=o.message,status_code=o.status,rows=len(M),signed_tile_face_rows=406,wall_and_overlap_rows=len(M)-406);Z[a]=(c,M,b,bd)
  if o.success:
   F=Path(a+'29.csv');xy=np.c_[o.x[:-1].reshape(29,2),t]
   if write:np.savetxt(F,xy,fmt='%.17g',delimiter=',',header='x,y,angle',comments='')
   df=pd.read_csv(F,float_precision='round_trip').to_numpy();need(np.allclose(xy,df,rtol=0,atol=2e-8),'reconstruction');v=np.r_[df[:,:2].ravel(),o.fun];old,new,r=meta;oldgap=abs(old@v)-r;newgap=new@v-r
   if sw:need(oldgap<-.001 and newgap>1e-7,'real switched face')
   z.update(dict(v20=route(F),computed=o.fun,old_unsigned_projected_gap=oldgap,new_signed_projected_gap=newgap,max_lp_violation=float((M@o.x-b).max()),CSV_sha=hashlib.sha256(F.read_bytes()).hexdigest()))
  out[a]=z
 _,m0,b0,bd0=Z['old'];_,m1,b1,bd1=Z['switch'];need(np.array_equal(np.delete(m0,ix,axis=0),np.delete(m1,[ix,ix+1,ix+2],axis=0))and np.array_equal(np.delete(b0,ix),np.delete(b1,[ix,ix+1,ix+2]))and bd0==bd1,'other rows exactly unchanged')
 if out['old'].get('v20')and out['switch'].get('v20'):
  delta=D(out['switch']['v20']['raw'])-D(out['old']['v20']['raw']);out['switch_minus_old']=str(delta)
 return dict(source_SHA=hashlib.sha256(f.read_bytes()).hexdigest(),unchanged_other_pairs=405,guards=3e-7,reference='5.9338334626769332',arms=out)
if __name__=='__main__':print(json.dumps(conduct(Path(sys.argv[1]),'--generate'in sys.argv),indent=2))
