"""Finite rounded-shell constructor plus guarded geometric clique bounds; independently selectable phases on each shell."""
from pathlib import Path
import numpy as np,json,sys,itertools,warnings
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.spatial import cKDTree
from scipy import sparse
from refit import checks
from pilot import margin,half
warnings.filterwarnings('ignore',message='Unrecognized options detected:')
L=8.98;GUARD=2e-6
def gate():
 # Center separation for two neighboring tangent squares on a k-gon: best face projects R sin(delta).
 # Contact radius* = (1+cot(pi/k))/2 for k>=8. Below it they overlap; above it all eight plus center fit.
 n=8;phi=2*np.pi*np.arange(n)/n;rstar=.5*(1+1/np.tan(np.pi/n));out={}
 for bump in [-.003,.003]:
  r=rstar+bump;p=np.r_[np.c_[r*np.cos(phi),r*np.sin(phi),phi+np.pi/2],[[0.,0.,0.]]];ck=checks(p);out[str(bump)]={'radius':r,'v20':ck}
  if all(v['reason']=='ok' for v in ck.values())!=(bump>0):raise ValueError(ck)
  if bump>0:np.savetxt('control.csv',p,delimiter=',',fmt='%.16g')
 Path('control.json').write_text(json.dumps(out,indent=2));print('gate',rstar,flush=True)
def quarter(R,r,arc,bow):
 # First quadrant: east midpoint -> east vertical side -> rounded corner -> top side end north midpoint.
 # Nonzero bow gives both straight-segment nominal sides a smooth outward/inward curvature, no fixed full straight run.
 q=R-r;arc%=2*q+r*np.pi/2
 if arc<q:
  z=arc/q;t=np.pi*z;return np.array([R+bow*np.sin(t)**2,arc]),np.array([bow*np.pi*np.sin(2*t)/q,1])
 if arc<q+r*np.pi/2:
  t=(arc-q)/r;return q+np.array([r*np.cos(t),r*np.sin(t)]),np.array([-np.sin(t),np.cos(t)])
 z=(arc-q-r*np.pi/2)/q;t=np.pi*z;return np.array([q*(1-z),R+bow*np.sin(t)**2]),np.array([-1,bow*np.pi*np.sin(2*t)/q])
def generate(spec):
 P=[];ids=[];order=[]
 for ell,(R,rad,bow,phase,centerx,centery,spin) in enumerate(spec):
  qlen=2*(R-rad)+rad*np.pi/2;ns=4*int(np.ceil(qlen*8));rot=np.deg2rad(spin)
  for ii in range(ns):
   u=((ii+phase)%ns)*4*qlen/ns;k=int(u//qlen);p,v=quarter(R,rad,u-k*qlen,bow);a=rot+k*np.pi/2;rot2=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
   xy=rot2@p+np.array([L/2+centerx,L/2+centery]);ang=(np.arctan2(v[1],v[0])+a+np.pi/4)%(np.pi/2)-np.pi/4;h=half(ang)
   if (xy-h>=GUARD).all() and (xy+h<=L-GUARD).all():P.append([*xy,ang]);ids.append(ell);order.append(ii)
 P.append([L/2,L/2,np.pi/4]);ids.append(len(spec));order.append(0)
 return np.array(P),np.array(ids),np.array(order)
def graph(p):
 pairs=cKDTree(p[:,:2]).query_pairs(1.415,output_type='ndarray');i,j=pairs.T;bad=margin(p[i],p[j])<GUARD
 g=np.zeros((len(p),len(p)),bool);g[i[bad],j[bad]]=True;return g|g.T
def clique_path(nodes,g):
 # Ordered greedy cover: every listed block is checked as a clique before accepted.
 C=[]
 for i in nodes:
  if C and np.all(g[i,C[-1]]):C[-1].append(int(i))
  else:C.append([int(i)])
 return C
def shellbound(g,idx):
 if len(idx)==1:return [list(map(int,idx))]
 return min([clique_path(np.roll(idx,s),g) for s in range(len(idx))],key=len)
def greed(g,ids,p):
 pool=[];rng=np.random.default_rng(77);deg=g.sum(1)
 for z in range(120):
  ranks=(deg*(.05+.6*rng.random())+rng.normal(0,4,len(p)) if z else deg)
  order=np.argsort(ranks);free=np.ones(len(p),bool);sel=[]
  for j in order:
   if free[j]:sel.append(int(j));free[g[j]]=False
  if len(sel)>1:pool.append(sel)
 return max(pool,key=len)
def solve(name,spec):
 p,lab,idx=generate(spec);n=len(p);g=graph(p);groups=[np.flatnonzero(lab==i) for i in range(len(spec)+1)];blocks=[shellbound(g,z) for z in groups]
 # All clique bound terms independently checkable as collision (or sub-pad separation) pairs of these finite candidates.
 for b in sum(blocks,[]):
  if len(b)>1 and not g[np.ix_(b,b)][np.triu_indices(len(b),1)].all():raise ValueError(b)
 cover=sum(map(len,blocks));gc=greed(g,lab,p);z=dict(profile=name,params=spec,candidate_counts=[len(v) for v in groups],shell_clique_bounds=[len(v) for v in blocks],separate_bound=cover,greedy=len(gc));print(name,cover,z['shell_clique_bounds'],len(gc),flush=True)
 # Inclusive unpadded true-conflict check for the finite bound; these report explicit max SAT margins per cover.
 z['cover_indices']=blocks;z['cover_max_signed_margin']=[float(max((margin(p[np.array(b)[np.triu_indices(len(b),1)[0]]],p[np.array(b)[np.triu_indices(len(b),1)[1]]]).max() for b in bs if len(b)>1),default=-1)) for bs in blocks]
 # Do not require 73 if the clique cover excludes it: maximize eligible occupancy, with ≥9 genuinely tilted.
 J=[];I=[];V=[];lb=[];ub=[]
 def add(js,vs,lo,hi):I.extend([len(lb)]*len(js));J.extend(js);V.extend(vs);lb.append(lo);ub.append(hi)
 i,j=np.where(np.triu(g,1));num=len(i)
 for h,k in zip(i,j):add([h,k],[1.,1.],-np.inf,1.)
 for b in sum(blocks,[]):add(b,np.ones(len(b)),-np.inf,1.)
 # Extra shifted cyclic clique inequalities improve relaxation without excluding valid options.
 for nodes in groups:
  if len(nodes)<2:continue
  for sh in [2,4,6]:
   for b in clique_path(np.roll(nodes,sh),g):
    if len(b)>2:add(b,np.ones(len(b)),-np.inf,1.)
 pos=np.flatnonzero(abs(p[:,2])>1e-5);add(pos,np.ones(len(pos)),9,np.inf)
 A=sparse.coo_matrix((V,(I,J)),shape=(len(lb),n)).tocsc()
 r=milp(-np.ones(n),integrality=np.ones(n),bounds=Bounds(0,1),constraints=LinearConstraint(A,lb,ub),options={'threads':1,'time_limit':6,'mip_rel_gap':0.,'random_seed':1})
 sol=[] if r.x is None else list(np.flatnonzero(r.x>.5));alts=[s for s in [sol,gc] if len(s) and (abs(p[s,2])>1e-5).sum()>=9]
 if not alts:raise ValueError('no tilted incumbent')
 best=max(alts,key=len);w=p[best];ck=checks(w);assert all(t['reason']=='ok' for t in ck.values())
 np.savetxt(f'{name}.csv',w,delimiter=',',fmt='%.16g');z.update(mip_status=r.message,mip_incumbent=len(sol),mip_upper=None if getattr(r,'mip_dual_bound',None) is None else float(-r.mip_dual_bound),best=len(best),shell_occupancies=np.bincount(lab[best],minlength=len(groups)).tolist(),n_tilt_3deg=int(sum(abs(w[:,2])>=np.deg2rad(3))),n_nonaxis=int(sum(abs(w[:,2])>1e-5)),v20=ck,pts_sha=None)
 Path(f'{name}.json').write_text(json.dumps(z,indent=2));print('finished',name,len(best),z['n_tilt_3deg'],z['mip_upper'],flush=True)
configs={
 'tight':[(3.982,.52,-.045,.17,0,0,0),(3.025,.58,.055,.49,.02,-.018,.6),(2.065,.47,-.07,.75,-.018,.02,-2),(1.095,.43,.09,.13,.025,.02,3)],
 'curvy':[(3.982,.90,-.055,.33,0,0,0),(3.050,.81,-.085,.63,.03,.005,1.3),(2.115,.62,.08,.23,-.025,.025,-2.5),(.99,.50,-.08,.87,.02,.025,4)],
 'stagger':[(3.982,.52,-.025,.78,0,0,0),(3.12,.64,.075,.29,-.06,.02,-2),(2.16,.54,-.055,.13,.045,-.065,3.8),(1.18,.49,.105,.62,-.04,.04,-6.2)]}
if __name__=='__main__':
 if sys.argv[1]=='gate':gate()
 else:solve(sys.argv[1],configs[sys.argv[1]])
