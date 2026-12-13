"""Five solid macro islands and four symmetry-related channels; no donor coordinates."""
import math, json, itertools, sys, pathlib
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.optimize import milp,Bounds,LinearConstraint
from refit import checks
P=1.0000008; EPS=1e-6
def geom(a,k,L):
 c=L/2; one=np.arange(a)*P+.5+EPS
 xy=np.array([(x,y,0) for x in one for y in one])
 blocks=[]
 for _ in range(4):
  blocks.extend(xy);xy=np.c_[L-xy[:,1],xy[:,0],xy[:,2]]
 u=(np.arange(k)-(k-1)/2)*P
 blocks.extend((c+(i-j)/math.sqrt(2),c+(i+j)/math.sqrt(2),math.pi/4) for i in u for j in u)
 return np.array(blocks)
def matrix(x,y):
 # SAT separation for all geometric pairs, positive is disjoint
 A,B=x[:,2,None],y[:,2][None,:]; DX=x[:,0,None]-y[:,0]; DY=x[:,1,None]-y[:,1]
 res=np.full(DX.shape,-np.inf)
 for v in [A,A+np.pi/2,B,B+np.pi/2]:
  rad=(abs(np.cos(A-v))+abs(np.sin(A-v))+abs(np.cos(B-v))+abs(np.sin(B-v)))/2
  res=np.maximum(res,abs(DX*np.cos(v)+DY*np.sin(v))-rad)
 return res
def centers_grid(blocks,L,h=0.035):
 # For each point in closest-to-bottom wall sector, some cell with this center contains it.
 # A true center's incircle must miss every fixed tile. Widen all bounds by a cell circumradius.
 r=h/math.sqrt(2);u=(np.arange(math.ceil(L/h))+.5)*h
 X,Y=np.meshgrid(u,u);x=X.ravel();y=Y.ravel()
 m=(np.minimum.reduce([x,y,L-x,L-y])>=.5-r-1e-7)&(y<=x+2*r+1e-7)&(y+x<=L+2*r+1e-7)
 x=x[m];y=y[m]
 for bx,by,t in blocks:
  d=x-bx;e=y-by
  du=np.maximum(0,abs(np.cos(t)*d+np.sin(t)*e)-.5)
  dv=np.maximum(0,abs(-np.sin(t)*d+np.cos(t)*e)-.5)
  m=(du**2+dv**2)>=(.5-r-1e-7)**2
  x=x[m];y=y[m]
 return np.c_[x,y],r
def cover(blocks,L):
 # cover all conservatively retained cells by disks of radius <.5 (full cell included);
 # one arbitrary-bearing square center at most per disk, since separation at least 1.
 x,r=centers_grid(blocks,L); tree=cKDTree(x)
 lo,hi=x.min(0),x.max(0); step=.075
 axes=[np.arange(l-.42,t+.43,step) for l,t in zip(lo,hi)]
 centers=np.array(list(itertools.product(*axes)))
 subsets=tree.query_ball_point(centers,.5-r-3e-7)
 cat={}
 for i,s in enumerate(subsets):
  if s:cat.setdefault(tuple(sorted(s)),i)
 # fast greedy cap then optimize to avoid infeasible result when time limited
 sets=list(cat.keys());ids=list(cat.values())
 def quick():
  avail=set(range(len(x))); sel=[]
  ss=[set(s) for s in sets]
  while avail:
   i=max(range(len(ss)),key=lambda i:len(ss[i]&avail)); assert avail&ss[i];avail-=ss[i];sel.append(i)
  return sel
 sel=quick()
 rows=np.concatenate(sets);cols=np.repeat(np.arange(len(sets)),list(map(len,sets))); mat=coo_matrix((np.ones(len(rows)),(rows,cols)),shape=(len(x),len(sets))).tocsc()
 z=milp(np.ones(len(sets)),integrality=np.ones(len(sets)),bounds=Bounds(0,1),constraints=LinearConstraint(mat,1,np.inf),options={'time_limit':6,'threads':1})
 if z.x is not None:
  alt=np.flatnonzero(z.x>.5)
  if len(alt)<len(sel) and np.min(mat[:,alt].sum(1))>=1:sel=alt
 p=centers[[ids[i] for i in sel]]
 md=cKDTree(p).query(x)[0].max()+r
 assert md<.5-1e-7
 return dict(ncells=len(x),h=.035,cover_count=len(p),centers=p.tolist(),max_distance_incl_cell_radius=md,all_four_capacity=len(blocks)+4*len(p),status=str(z.message))
def select(blocks,L):
 # Legal placements in one flexible channel. Enforce fourfold nonoverlap exactly on full output.
 # Jointly optimize a palette of seeds on channel-specific, wall-anchored and mid-mouth site rows.
 modes=[0,np.pi/4,np.arctan(1/3),-np.arctan(1/3)]
 cand=[]
 B=L/2
 for t in modes:
  hw=(abs(np.cos(t))+abs(np.sin(t)))/2+EPS
  # Rows anchored to corner-block faces/centerline or wall; discrete, no completeness claim.
  xs=np.unique(np.round(np.r_[np.arange(hw,L-hw+1e-12,.12),B,np.arange(-5,6)*P+B,np.arange(-5,6)*P+B-P/2,hw+np.arange(12)*P,L-hw-np.arange(12)*P, blocks[blocks[:,2]==0,0]+hw+.5+EPS,blocks[blocks[:,2]==0,0]-hw-.5-EPS],10))
  ys=np.unique(np.round(np.r_[np.arange(hw,B,.105),hw+np.arange(6)*P],10))
  q=np.array([(x,y,t) for x in xs for y in ys if hw-1e-9<=x<=L-hw+1e-9 and y<=min(x,L-x)])
  q=q[np.min(matrix(q,blocks),axis=1)>2e-7];cand.extend(q)
 q=np.array(cand)
 if len(q)==0:return q.reshape(0,3),0,'no sites'
 # generate rotations, require manifold constraints for each rotated copy including near wedges
 qo=[q]
 for _ in range(3): qo.append(np.c_[L-qo[-1][:,1],qo[-1][:,0],qo[-1][:,2]])
 bad=np.logical_or.reduce([matrix(q,b)<2e-7 for b in qo[1:]])
 valid=~np.diag(bad);q=q[valid];qo=[b[valid] for b in qo];bad=bad[np.ix_(valid,valid)]
 conflicts=np.logical_or(bad,matrix(q,q)<2e-7)
 # Enumerate graph independent set exactly by maximum clique using networkx, alternate cheap MIP unnecessary.
 # Exact maximum clique with a greedy coloring bound; each color is independent.
 ok=~conflicts; n=len(q);nb=[sum(1<<int(j) for j in np.flatnonzero(row)) for row in ok];best=[]
 def visit(P,so):
  nonlocal best
  if len(so)>len(best):best=so.copy()
  vs=[];bs=[];k=0;left=P
  while left:
   k+=1;avail=left
   while avail:
    a=avail&(-avail);i=a.bit_length()-1;vs.append(i);bs.append(k);left^=a;avail&=~(a|nb[i])
  for i,b in zip(vs[::-1],bs[::-1]):
   if len(so)+b<=len(best):return
   visit(P&nb[i],so+[i]);P&=~(1<<i)
 visit((1<<n)-1,[]);cl=best
 p=np.vstack([b[cl] for b in qo])
 return p,len(q),'finite exact maximum with fourfold replication'
def run(a,k,L):
 b=geom(a,k,L); c=checks(b); assert all(v['side'] and float(v['side'])<L+1e-7 for v in c.values())
 cov=cover(b,L); add,ns,stat=select(b,L);full=np.vstack([b,add]);chk=checks(full);assert all(v['side'] and float(v['side'])<L+1e-7 for v in chk.values())
 out=dict(a=a,k=k,L=L,base=len(b),cover=cov,legal=len(full),mixed_channel_angles=[float(t) for t in np.unique(add[:,2])],channel_sites=ns,individual_channel_count=len(add)//4,construction_scope=stat,checks=chk)
 np.savetxt(f'pack_{a}_{k}_{L}.csv',full,header='x,y,angle',comments='',delimiter=',',fmt='%.16g');pathlib.Path(f'res_{a}_{k}.json').write_text(json.dumps(out,indent=2)+'\n');print({k:v for k,v in out.items() if k not in ('cover','checks')},'cap',cov['all_four_capacity'],'side',chk['decimal']['side'],flush=True)
if __name__=='__main__':run(int(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]))
