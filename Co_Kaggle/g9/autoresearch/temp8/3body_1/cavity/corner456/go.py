from pathlib import Path
import numpy as np,sys,json,math,hashlib,warnings
from scipy.optimize import linprog
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from decimal import Decimal as DD
from transfer_patch import serialize,verify,group
from transfer import read,length
from choose import align
from cavity import half
from refit import refit
P=np.pi;PAD=2e-7
def lam(c,mode):return c if mode else 1-np.sqrt(1-2*c*c)
def relief(phi,mode):return np.minimum(abs(np.sin(phi)),abs(np.cos(phi))) if mode else half(phi)
def rad(phi,l,mode):return half(phi)-l*relief(phi,mode)
def sep(q,i,j,md,z):
 # z is bevel length or fractional side shrink for the equal-area squares.
 fr=np.array([0,P/4,P/2,3*P/4]) if md and z>0 else np.array([0,P/2]);t=np.c_[q[i,2,None]+fr,q[j,2,None]+fr];d=q[i,:2]-q[j,:2];x=d[:,0,None]*np.cos(t)+d[:,1,None]*np.sin(t);a=t-q[i,2,None];b=t-q[j,2,None];h=half(a)+half(b);rr=relief(a,md)+relief(b,md);g=abs(x)-h+z*rr;o=g.argmax(1);m=np.arange(len(i));phi=t[m,o];return np.c_[np.cos(phi),np.sin(phi)]*np.where(x[m,o]<0,-1.,1.)[:,None],h[m,o],rr[m,o],g[m,o]
def validate(q,L,md,z):
 i,j=cKDTree(q[:,:2]).query_pairs(1.43,output_type='ndarray').T;u,h,rr,g=sep(q,i,j,md,z);walls=L/2-abs(q[:,:2])-rad(q[:,2,None],z,md);return dict(pair_margin=float(g.min()),wall_margin=float(walls.min()),near_pairs=int((g<1e-5).sum()))
def edges(q,md,z):
 i,j=cKDTree(q[:,:2]).query_pairs(1.55,output_type='ndarray').T;u,h,r,g=sep(q,i,j,md,z);return set(map(tuple,np.c_[i[g<1e-5],j[g<1e-5]])),set(map(tuple,np.c_[i[g<.02],j[g<.02]]))
def opt(q,L,md,z,force,restore,R=.24):
 n=len(q);K=2*n;ij=cKDTree(q[:,:2]).query_pairs(1.415+2*np.sqrt(2)*R,output_type='ndarray');i,j=ij.T;u,h,re,g=sep(q,i,j,md,z);k=len(i);rr=np.r_[np.arange(k).repeat(5),np.arange(k,k+2*K).repeat(2)]
 cc=np.r_[np.c_[2*i,2*i+1,2*j,2*j+1,np.full(k,K)].ravel(),np.c_[np.tile(np.arange(K),2),np.full(2*K,K)].ravel()]
 ht=np.tile(np.repeat(half(q[:,2]),2),2);cw=np.tile(np.repeat(relief(q[:,2],md),2),2);vv=np.r_[np.c_[-u,u,-re].ravel(),np.c_[np.repeat([-1.,1.],K),-cw].ravel()]
 A=coo_matrix((vv,(rr,cc)),shape=(k+2*K,K+1)).tocsc();pos=q[:,:2].ravel();obj=np.r_[np.zeros(K) if restore else force.ravel(),float(restore)]
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');res=linprog(obj,A_ub=A,b_ub=np.r_[-h-PAD,L/2-ht-PAD],bounds=[*zip(pos-R,pos+R),(0,z) if restore else (z,z)],method='highs',options={'threads':1,'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
 if not res.success:return None,None,dict(status=int(res.status),reason=res.message)
 z0=res.x[-1];out=np.c_[res.x[:K].reshape(-1,2),q[:,2]];v=validate(out,L,md,z0);assert min(v['pair_margin'],v['wall_margin'])>1e-8
 return out,z0,dict(status=0,proxy_level=float(z0),verified_geometry=v,corner_sensitive_active=int(((res.slack[:k]<1e-6)&(re>.2)).sum()),objective=float(res.fun),support_specific_dual_weight=float((-res.ineqlin.marginals[:k]*re).sum()) if restore else None)
def source(src):
 p=align(read(src,[456])[456]);L=length(p);p[:,:2]-=L/2;return p,L
def planted(out):
 c=.06;r=.675;v=np.array([2**-.5,2**-.5]);w=np.array([-2**-.5,2**-.5]);u=r+.5;hi=np.array([u,-.30,0.]);dj=np.r_[u*v+.30*w,P/4];obs=np.array([hi,[-hi[0],-hi[1],0],dj,[-dj[0],-dj[1],P/4]])
 # Fixed full-size guards. The moving center is pinned for the planted rotational gate.
 # Guard faces cover the corner tip at each forbidden orientation exactly. Verify
 # intersections by SAT including unchanged guards, for the two true end states.
 q=np.r_[obs,[[0.,0.,P/8]]];L=max(2*(abs(q[:,:2])+half(q[:,2,None])).ravel())+1e-5;I,J=np.triu_indices(5,1)
 i,j=np.triu_indices(4,1);u,h,rp,g=sep(obs,i,j,0,0);assert g.min()>1e-5
 bound=np.hypot(.5,.5-c);assert bound<r;side=np.sqrt(1-2*c*c)
 B=[]
 for a in [0.,P/4]:
  q[4,2]=a;u0,h0,r0,g=sep(q,I,J,0,1-side);pair=g[(I==[2,0][int(a>0)])&(J==4)];assert pair[0]<-.02
  B.append(float(pair[0]))
 sides=[]
 for k,a in enumerate([P/8,-P/8]):
  q[4,2]=a;b=serialize(q);v0=verify(b,5);assert all(t['reason']=='ok' for t in v0.values());sides.append(v0);(out/f'fixture_{k}.csv').write_bytes(b)
 return dict(guard_poses=obs.tolist(),guard_min_pair_margin=float(sep(obs,i,j,0,0)[3].min()),pin=[0.,0.],start_end_angles_deg=[22.5,-22.5],bevel=c,guard_inner_face_distance=r,beveled_square_circumradius=float(bound),continuous_rotation_clearance=float(r-bound),equal_area_square_side=float(side),conservative_equal_area_both_mover_and_guards_SAT_gaps_at_0_and_45=B,endpoints_v20=sides,scope='Four guards fixed; only middle tile turns in place. Checked endpoints are genuinely full-size, other t are trimmed-proxy states only.')
def prep(src,out):
 p,s=source(src);b=group(src,456);z=dict(n=456,original=verify(b,456),source_sha=hashlib.sha256(b).hexdigest(),strict_target=s-.0002,analytic_control=planted(out),tapes=[dict(c=c,sign=t,phase=ph) for c in [.025,.055] for t in [-1,1] for ph in [0.,1.57]])
 (out/'plan.json').write_text(json.dumps(z,indent=2))
def run(src,out,md):
 p,s=source(src);z=json.loads((out/'plan.json').read_text());L=z['strict_target'];i,j=cKDTree(p[:,:2]).query_pairs(1.43,output_type='ndarray').T;u,h,rel,g=sep(p,i,j,1,1e-10);wt=np.zeros(len(p));idx=g<.015;np.add.at(wt,i[idx],rel[idx]);np.add.at(wt,j[idx],rel[idx]);wt=np.minimum(wt,1.)
 old,weak=edges(p,0,0);rr=[];best=None
 for k,job in enumerate(z['tapes']):
  c=job['c'];sg=job['sign'];ph=job['phase'];ell=lam(c,md);q=p.copy();stages=[];snap=[];val=None
  for t in range(3):
   xy=q[:,:2]/L
   if t:
    delta=sg*np.deg2rad(.32 if t==1 else -.19)*wt*np.sin(4*np.pi*xy[:,0]-2*np.pi*xy[:,1]+ph);q=q.copy();q[:,2]+=delta
   force=sg*np.c_[np.sin(2*np.pi*xy[:,1]+ph+.65*t),np.cos(2*np.pi*xy[:,0]-ph+.81*t)]*(.2+wt[:,None])
   w,v,row=opt(q,L,md,ell,force,False,R=.15);stages.append(row)
   if w is None:break
   q=w;snap.append(q.copy());finish,vv,record=opt(q,L,md,ell,force,True,R=.32);stages.append(record)
   if finish is None:continue
   if val is None or vv<val[0]:val=(vv,finish.copy(),q.copy(),t)
  rec=dict(i=k,stages=stages)
  if val is not None:
   vv,q,ap,ti=val;aa,aw=edges(ap,md,ell);act,ww=edges(q,md,vv);bad=validate(q,L,0,0);np.savez_compressed(out/f'proxy_{md}_{k}.npz',apex=ap,restored=q,level=vv,apexlevel=ell);rec.update(restored_level=float(vv),cut_or_square_shrink='absolute_corner_cut' if md else 'fractional_side_loss',minimum_recovered_area=1-2*vv**2 if md else (1-vv)**2,apex_new=len(aa-weak),apex_lost=len(old-aw),new_pairs=[list(map(int,t)) for t in sorted(aa-weak)],final_true_max_pair_penetration=max(0.,-bad['pair_margin']),final_true_max_wall_penetration=max(0.,-bad['wall_margin']),best_stage=ti)
   # Independent full-unit refit in an unconstrained size solely for diagnostics.
   rt=refit(align(q),s+.45,.65,clearance=1.5e-7)
   if rt:
    b=serialize(rt[1]);ck=verify(b,len(p));assert all(t['reason']=='ok' for t in ck.values());rec.update(legal_full_side=length(rt[1]),v20=ck)
    (out/f'full_{md}_{k}.csv').write_bytes(b);key=length(rt[1])
    if best is None or key<best[0]:best=key,k;np.savez_compressed(out/f'best_proxy_{md}.npz',apex=ap,restored=q,level=vv,apexlevel=ell)
  rr.append(rec);(out/f'arm_{md}.json').write_text(json.dumps(dict(best=best,rows=rr),indent=2))
if __name__=='__main__':
 src,out=map(Path,sys.argv[1:3])
 if sys.argv[3]=='prep':prep(src,out)
 else:run(src,out,int(sys.argv[3]))
