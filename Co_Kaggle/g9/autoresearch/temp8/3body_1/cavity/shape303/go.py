import os,sys,json,hashlib,math,warnings
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from transfer_patch import serialize,verify,group
from transfer import read,length
from choose import align
from cavity import half
from refit import separating_axes
PAD=4e-7;SCHEDULE=[(.5,.52,1,0),(1.,1.,1,1),(1.,1.,1,2),(.55,1.,1,3),(0.,1.,1,4),(0.,1.,0,5)]
def start(src):
 raw=group(src,303);z=read(src,[303])[303];z[:,:2]*=1.0000008;z=align(z);L=length(z)+5e-6;z[:,:2]-=L/2-2e-6;return z,L,raw
def controls():
 base=np.array([[.6+i*1.000002,1.57,0.] for i in range(3)]+[[2.9,.55,0.]])
 q=base.copy();st=[q.copy()];dims=[[3.6,3.6]];r=[]
 for x,y,W,H in [(3.62,.55,4.14,3.6**2/4.14),(3.62,2.59,4.14,3.6**2/4.14),(.65,2.59,3.2,3.2)]:
  q=q.copy();q[3,:2]=[x,y];a=st[-1];w0=np.array(dims[-1]);w1=np.array([W,H]);i,j=np.triu_indices(4,1);u,h=separating_axes(a,i,j);u2,h2=separating_axes(q,i,j)
  # A possibly different common separating axis per pair preserves whole linear segment.
  uu=np.eye(2);d00=a[i,:2]-a[j,:2];d11=q[i,:2]-q[j,:2];mc=float(np.max(np.maximum(np.minimum(d00,d11),np.minimum(-d00,-d11)),axis=1).min()-1)
  bx=min((a[:,:2]-.5).min(),(q[:,:2]-.5).min(),(w0-a[:,:2]-.5).min(),(w1-q[:,:2]-.5).min());assert mc>1e-6 and bx>1e-4
  ck=verify(serialize(q),len(q));assert all(t['reason']=='ok' for t in ck.values());r.append(dict(translation_min_axis_gap=mc,min_endpoint_wall_gap=float(bx),end_v20=ck));st.append(q);dims.append([W,H])
 return dict(initial=base.tolist(),moving_centers=[a[3,:2].tolist() for a in st],dims=dims,checks=r,square_only_same_area_side_max=3.6,semantics='Gate is reaching the opposite side of the three fixed blockers before returning to a smaller square; not an unrestricted area optimum.')
def step(p,ext,aspect,cap,R,dt,field,minimize):
 n=len(p);i,j=cKDTree(p[:,:2]).query_pairs(1.415+2*np.sqrt(2)*R+1e-5,output_type='ndarray').T;u,h0=separating_axes(p,i,j);phi=np.arctan2(u[:,1],u[:,0]);new=p[:,2]+dt;h1=half(new[i]-phi)+half(new[j]-phi)
 # Curvature upper for support minus its endpoint chord: h''>=-sqrt(.5) (between
 # cusps h''=-h, cusp jumps in h' are positive). Apply endpoint margin for all t.
 fudge=.5*np.sqrt(.5)*dt**2;k=len(i);K=2*n;row=np.r_[np.arange(k).repeat(4),np.arange(k,k+2*K).repeat(2)];col=np.r_[np.c_[2*i,2*i+1,2*j,2*j+1].ravel(),np.c_[np.tile(np.arange(K),2),np.full(2*K,K)].ravel()]
 wh=np.array([np.exp(aspect),np.exp(-aspect)]);ht=np.repeat(half(new)+fudge,2);vv=np.r_[np.c_[-u,u].ravel(),np.c_[np.repeat([-1.,1.],K),-np.tile(wh/2,2*n)].ravel()]
 A=coo_matrix((vv,(row,col)),shape=(k+2*K,K+1)).tocsc();pos=p[:,:2].ravel();lb=pos-R;ub=pos+R;bd=[*zip(lb,ub),(0,cap) if minimize else (cap,cap)]
 obj=np.r_[np.zeros(K) if minimize else field.ravel(),1. if minimize else 0.]
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');res=linprog(obj,A_ub=A,b_ub=np.r_[-h1-fudge[i]-fudge[j]-PAD,-np.tile(ht,2)-PAD],bounds=bd,method='highs',options={'threads':1,'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
 if not res.success:return None,dict(status=int(res.status),reason=res.message)
 q=np.c_[res.x[:K].reshape(-1,2),new];W=res.x[-1]*wh
 g0=((p[i,:2]-p[j,:2])*u).sum(1)-h0;g1=((q[i,:2]-q[j,:2])*u).sum(1)-h1-fudge[i]-fudge[j];wall0=(ext/2-abs(p[:,:2])-half(p[:,2,None])).min();wall1=(W/2-abs(q[:,:2])-half(q[:,2,None])-fudge[:,None]).min()
 assert min(g0.min(),g1.min(),wall0,wall1)>1e-8,(g0.min(),g1.min(),wall0,wall1)
 return q,dict(status=0,wall=W.tolist(),area=np.prod(W),normalized_side=float(res.x[-1]),candidate_pairs=k,max_center_displacement=float(np.linalg.norm(q[:,:2]-p[:,:2],axis=1).max()),max_tile_angle_step_deg=float(np.rad2deg(max(abs(dt)))),gap_before=float(g0.min()),gap_after_minus_curvature=float(g1.min()),walls_before=float(wall0),walls_after_minus_curvature=float(wall1))
def graph(p):
 i,j=cKDTree(p[:,:2]).query_pairs(1.46,output_type='ndarray').T;u,h=separating_axes(p,i,j);g=((p[i,:2]-p[j,:2])*u).sum(1)-h
 return set(map(tuple,np.c_[i[g<1e-5],j[g<1e-5]])),set(map(tuple,np.c_[i[g<.02],j[g<.02]]))
def run(src,out,arm):
 p,L,raw=start(src);old,weak=graph(p);plan=json.loads((out/'plan.json').read_text());rr=[];best=None
 for index,j in enumerate(plan['schedules']):
  q=p.copy();W=np.array([L,L]);tr=[];snap=[q.copy()];ws=[W.copy()];sign=j['sign'];a=j['aspect'];extra=j['extra'];phase=j['phase'];R=.19
  for f,e,tilt,k in SCHEDULE:
   xy=q[:,:2]/L;v=sign*(xy[:,0]+.65*xy[:,1]);ang=q[:,2];dt=tilt*np.deg2rad(.32 if k%2==0 else -.22)*sign*np.sin(2*ang+.23)*np.cos(2*np.pi*v+phase)
   force=np.c_[np.sin(2*np.pi*(xy[:,1]+.28*xy[:,0])+phase+.7*k),.87*np.cos(2*np.pi*(xy[:,0]-.2*xy[:,1])+phase-.6*k)]*sign
   cap=L+extra*e if k!=5 else L+extra+.25
   qq,rc=step(q,W,arm*sign*a*f,cap,R,dt,force,k==5);tr.append(rc)
   if qq is None:break
   q=qq;W=np.array(rc['wall']);snap.append(q.copy());ws.append(W.copy())
  rec=dict(i=index,completed=len(tr)==6 and tr[-1]['status']==0,stages=tr);rr.append(rec)
  if rec['completed']:
   b=serialize(q);ck=verify(b,len(q));assert all(t['reason']=='ok' for t in ck.values());act,aw=graph(q);val=length(q);born=act-weak;lost=old-aw
   np.savez_compressed(out/f'swept_{arm}_{index}.npz',poses=snap,walls=ws);(out/f'endpoint_{arm}_{index}.csv').write_bytes(b);rec['born_pairs']=[list(map(int,k)) for k in sorted(born)]
   rec.update(exact_v20=ck,registered_square_side=tr[-1]['normalized_side'],actual_v20_side=float(ck['decimal']['side']),new_robust_contacts=len(born),lost_robust_contacts=len(lost))
   if best is None or val<best[0]:
    best=val,index;(out/f'best_{arm}.csv').write_bytes(b);np.savez_compressed(out/f'path_{arm}.npz',poses=snap,walls=ws)
  (out/f'arm_{arm}.json').write_text(json.dumps(dict(best=best,rows=rr),indent=2))
def prep(src,out):
 p,L,raw=start(src);ck=verify(raw,303);s=controls();jobs=[dict(sign=sg,aspect=a,extra=e,phase=ph) for a,e in [(.012,.19),(.018,.39),(.035,.38)] for sg in (-1,1) for ph in (0.,1.7)]
 z=dict(source_sha=hashlib.sha256(raw).hexdigest(),incumbent=ck,registered_start_side=L,explicit_strict_s13=float(ck['decimal']['side'])-1e-5,fixture=s,schedules=jobs);(out/'plan.json').write_text(json.dumps(z,indent=2))
if __name__=='__main__':
 src,out=map(Path,sys.argv[1:3])
 if sys.argv[3]=='prep':prep(src,out)
 else:run(src,out,int(sys.argv[3]))
