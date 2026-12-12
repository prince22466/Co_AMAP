from model import *
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import lil_matrix
def cost(p,i,j,nrm):
 delta=p[i,:2]-p[j,:2];phi=np.arctan2(nrm[1],nrm[0]);candidates=[p[i,2],p[j,2],p[i,2]+np.pi/2,p[j,2]+np.pi/2,*[phi+np.deg2rad(t) for t in (15,-15,30,-30,45,-45,60,-60,90)]]
 opts=[]
 for a in candidates:
  u=np.array([np.cos(a),np.sin(a)]);u*=1 if delta@u>=0 else -1
  ang=np.degrees(np.arccos(np.clip(u@(np.array(nrm)/np.linalg.norm(nrm)),-1,1)))
  if ang<12:continue
  h=.5*sum(abs(np.cos(p[s,2]-a))+abs(np.sin(p[s,2]-a)) for s in (i,j));miss=float(h-delta@u)
  if not any(abs(ang-e[1])<1e-8 and np.linalg.norm(u-e[2])<1e-8 for e in opts):opts.append([miss,float(ang),u.tolist()])
 return sorted(opts,key=lambda x:x[0])
def edges(rc):return frozenset((r[1],r[2]) for r in rc['rows'] if r[2]>=0)
def optset(certs,price):
 all_edges=sorted(set.union(*[set(z) for z in certs]));A=np.array([[float(e in z) for e in all_edges] for z in certs]);c=np.array([1+1e-3*min(5.,max(0.,price[e][0][0]))+1e-9*i for i,e in enumerate(all_edges)])
 rr=milp(c,integrality=np.ones(len(c)),bounds=Bounds(0,1),constraints=LinearConstraint(A,1,np.inf),options=dict(time_limit=8))
 assert rr.x is not None and rr.mip_dual_bound>(int(sum(rr.x>.5))-1)*max(c)+1e-8
 return [e for e,x in zip(all_edges,rr.x) if x>.5]
def main(src,out):
 out.mkdir(parents=True,exist_ok=True);p=read(src,[332])[332];M=build(p,.32);q,spec=M[:2];orig=optimize(M);E0=sorted(edges(orig));assert len(E0)==32
 nm={(i,j):(x,y) for i,j,x,y,f in spec if j>=0};price={e:cost(q,*e,nm[e]) for e in nm};assert all(z for z in price.values())
 gate=F('18.739305512003614');strong=lambda r:F(r['exact_lower_fraction'])>gate
 cuts=[edges(orig)];outcert=[orig];seen={cuts[0]};singles=[]
 for i,e in enumerate(E0):
  r=optimize(M,{e});ee=edges(r);assert e not in ee
  if strong(r) and ee not in seen:outcert.append(r);cuts.append(ee);seen.add(ee)
  singles.append(dict(edge=e,lower=r['exact_lower'],strong=strong(r),graph_edges=len(ee)))
  if i%6==0:print('single',i,r['exact_lower'],len(cuts),flush=True)
 loops=[]
 for k in range(24):
  sel=optset(cuts,price);r=optimize(M,set(sel));ee=edges(r);assert not(set(sel)&ee);loops.append(dict(released=sel,lower=r['exact_lower'],strong=strong(r)))
  if not strong(r):break
  assert ee not in seen;seen.add(ee);outcert.append(r);cuts.append(ee)
  print('loop',k,len(sel),r['exact_lower'],len(cuts),flush=True)
 # If bounded separation-oracle iteration never escapes, make no false hitting-set claim.
 bb=[e for e in nm if e not in set().union(*cuts)]
 oldw=np.array(q[:,2]);rng=np.random.default_rng(1523332);decoy=[]
 for e in sel:
  opts=[x for x in bb if x not in decoy]
  dnorm=lambda uv:np.linalg.norm(q[uv[0],:2]-q[uv[1],:2])
  def cc(v):
   pa,pb=price[e][0],price[v][0];degt=lambda ed:sum(abs((oldw[i]+np.pi/4)%(np.pi/2)-np.pi/4)>.1 for i in ed)
   return 4*abs(pa[0]-pb[0])+.2*abs(pa[1]-pb[1])/15+abs(dnorm(e)-dnorm(v))+.35*abs(degt(e)-degt(v))+.06*rng.random()
  decoy.append(min(opts,key=cc))
 import gzip
 (out/'trees.json.gz').write_bytes(gzip.compress(json.dumps(outcert).encode(),mtime=0));res=dict(source_side=length(p),strict_goal=float(gate),singles=singles,distinct_verified_trees=len(outcert),mincut_steps=loops,escape=not loops[-1]['strong'],selected=[dict(edge=e,old=nm[e],alternatives=price[e][:3]) for e in sel],decoy=[dict(edge=e,old=nm[e],alternatives=price[e][:3]) for e in decoy])
 (out/'selection.json').write_text(json.dumps(res,indent=2));print('DONE',res['escape'],sel,decoy,loops[-1],len(cuts),flush=True)
if __name__=='__main__':main(*map(Path,sys.argv[1:3]))
