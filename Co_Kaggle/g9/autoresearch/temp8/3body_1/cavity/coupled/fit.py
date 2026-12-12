from dualrank import *
from scipy.optimize import Bounds,LinearConstraint,milp
from itertools import permutations
from transfer_patch import serialize,verify,group
from decimal import Decimal as DD
EPS=2e-7
def evalpair(p,e,step):
 i,j=e['ij'];v=np.array(e['normal']);dx=p[i,:2]-p[j,:2];D=dx@v;T=dx@np.array([-v[1],v[0]]);d=p[j,2]-np.arctan2(v[1],v[0]);y,z=step;h=half(d);hp=.5*(-np.sign(np.cos(d))*np.sin(d)+np.sign(np.sin(d))*np.cos(d));v0=calc(0,0,D,T,d);a=(T+hp)*y;b=-hp*z;gg=calc(y,z,D,T,d)-v0;mx=gg-(calc(y,0,D,T,d)-v0)-(calc(0,z,D,T,d)-v0)
 return dict(steps=list(step),axis_gap_initial=float(v0),first_derivative_contributions=[float(a),float(b)],linear=float(a+b),normalized_cancellation=float(abs(a+b)/max(1e-14,abs(a)+abs(b))),mixed_curvature=float(-h*y*z),quadratic=float(.5*(-D*y*y+h*(z-y)**2)),actual_finite=float(gg),actual_mixed_surplus=float(mx))
def assign(p,es):
 g=np.array(es[0]['steps']+es[1]['steps']);arr=[]
 for seq in sorted(set(permutations(g))):
  v=np.array(seq)
  if min(np.linalg.norm(v-g),np.linalg.norm(v+g))<.22*np.linalg.norm(g):continue
  info=[evalpair(p,e,v[2*k:2*k+2]) for k,e in enumerate(es)];arr.append((max(abs(t['linear']) for t in info),seq))
 if not arr:raise ValueError('degenerate multiset')
 return g,np.asarray(min(arr)[1])
def fixture(out):
 # Two separated engineered contacts. One owner faces along x, other carrier has
 # a positive, nonparallel bearing. Distinct tangent ratios prevent phase swapping.
 p=[];es=[];idx=0
 for d,rate,t,yy in [(0.407,-.67,.031,0.),(.469,-1.92,.020,3.8)]:
  h=half(d);hp=.5*(np.cos(d)-np.sin(d));D=.5+h;T=(rate-1)*hp;p.extend([[D+2e-6,T+yy,0.],[0,yy,d]]);es.append(dict(ij=[idx,idx+1],normal=[1.,0.],steps=[t,t*rate]));idx+=2
 p=np.array(p);g,dec=assign(p,es);R=[]
 for name,m in [('guided',g),('shuffled',dec),('unmoved',g*0)]:
  q=p.copy();q[:,2]+=m;A=[]
  for k,e in enumerate(es):A.append(evalpair(p,e,m[2*k:2*k+2]))
  # Solve maximum COMMON positive advance of the two left-facing axes
  # using true SAT, not just the preselected branch. Bisection in a small range around the original contact.
  def at(t):
   z=q.copy();z[[0,2],0]-=t;i,j=np.triu_indices(4,1);u,gs=allsep(z,i,j);return z,gs.max(1).min()
  lo,hi=-.09,.09
  for _ in range(60):
   t=(lo+hi)/2
   if at(t)[1]>=2e-7:lo=t
   else:hi=t
  z,_=at(lo);bb=serialize(z);v=verify(bb,4);assert all(t['reason']=='ok' for t in v.values());(out/f'fixture_{name}.csv').write_bytes(bb);R.append(dict(name=name,advance=lo,curvatures=A,v20=v))
 assert R[0]['advance']>max(R[1]['advance'],R[2]['advance'])+.0001,R
 return dict(pairs=es,source=p.tolist(),arms=R,scope='Two distant pairs must tolerate a common, prescribed inward translation at unchanged transverse centers. This is a gate, not a competitive n4 packing.')
def hard(p,ids,dt,rec):
 n=len(p);K=2*n;W=K;q=p.copy();q[ids,2]+=dt;R=np.full(n,.29);R[ids]=.66;pos=p[:,:2];h=half(q[:,2]);lo=pos-R[:,None];hi=pos+R[:,None];lb=[*lo.ravel(),0.];ub=[*hi.ravel(),length(p)+1.4];ig=[0]*len(lb);row=[];col=[];vv=[];bot=[];top=[]
 def add(inds,y,l=-np.inf,u=np.inf):
  row.extend([len(bot)]*len(inds));col.extend(inds);vv.extend(y);bot.append(l);top.append(u)
 for i in range(n):
  for j in (0,1):
   for s in (-1,1):add([2*i+j,W],[s,-.5],u=-h[i]-EPS)
 pairs=cKDTree(pos).query_pairs(1.415+2*np.sqrt(2)*R.max(),output_type='ndarray');i,j=pairs.T;U,G=allsep(q,i,j);u0,g0=allsep(p,i,j);H1=np.empty_like(G)
 zz=np.arange(len(i))
 for k in range(4):v=U[:,k,:];H1[:,k]=((pos[i]-pos[j])*v).sum(1)-G[:,k]
 # allow the actual SAT alternatives, with the original maximizing direction only
 # as default. Distinct faces selected near the four movers' neighborhoods.
 inter=np.isin(i,ids)|np.isin(j,ids);aff=cKDTree(pos[ids]).query(pos)[0]<1.9;ll=lo[i]-hi[j];uu=hi[i]-lo[j];Lmin=np.where(U>=0,U*ll[:,None,:],U*uu[:,None,:]).sum(2);Lmax=np.where(U>=0,U*uu[:,None,:],U*ll[:,None,:]).sum(2)
 skip=(Lmin>H1+EPS).any(1);sort=np.argsort(-G,axis=1);priority=(G[zz,sort[:,0]]-G[zz,sort[:,1]])-1.6*inter-.4*np.maximum(0,g0.max(1)-G.max(1));priority[~(aff[i]|aff[j])|skip]=1e6;flex=set(np.argsort(priority)[:32]);modified_pairs=0
 for z in np.flatnonzero(~skip):
  # All eight signs allowed under the bounds for selected pairs, not just signs at source.
  if z in flex:
   kks=[(a,s) for a in range(4) for s in (-1,1) if (Lmax[z,a] if s==1 else -Lmin[z,a])>=H1[z,a]+EPS];filtered=[];seen=set()
   for k,s in sorted(kks,key=lambda ks:-(((pos[i[z]]-pos[j[z]])*U[z,ks[0]]).sum()*ks[1]-H1[z,ks[0]])):
    vec=tuple(np.round(s*U[z,k],10))
    if vec not in seen:seen.add(vec);filtered.append((k,s))
   kks=filtered
  else:kks=[(sort[z,0],1)]
  if not kks:return None,dict(status='no_possible_axis_in_reach')
  sw=[]
  for k,s in kks:
   x,y=U[z,k]*s;cols=[2*i[z],2*i[z]+1,2*j[z],2*j[z]+1];coef=[x,y,-x,-y];rhs=H1[z,k]+EPS
   if len(kks)>1:
    f=len(lb);sw.append(f);lb.append(0);ub.append(1);ig.append(1);M=max(1e-9,rhs-(Lmin[z,k] if s==1 else -Lmax[z,k])+1e-8);cols.append(f);coef.append(-M);rhs-=M
   add(cols,coef,l=rhs)
  if sw:add(sw,[1.]*len(sw),1,1);modified_pairs+=1
 B=coo_matrix((vv,(row,col)),shape=(len(bot),len(lb))).tocsc();c=np.zeros(len(lb));c[W]=1.
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');res=milp(c,integrality=ig,bounds=Bounds(lb,ub),constraints=LinearConstraint(B,bot,top),options={'threads':1,'time_limit':2.8,'mip_rel_gap':0.,'mip_feasibility_tolerance':1e-9})
 r=dict(status=int(res.status),nodes=getattr(res,'mip_node_count',None),disjunctive_pairs=modified_pairs,integer_variables=sum(ig),dual_bound=getattr(res,'mip_dual_bound',None))
 if res.x is None:return None,r
 z=np.c_[res.x[:K].reshape(-1,2),q[:,2]];bb=serialize(z);ck=verify(bb,n)
 if not all(t['reason']=='ok' for t in ck.values()):r['rejection']=ck;return None,r
 r['v20']=ck;return z,r
def load(src,out):
 z=json.loads((out/'selection.json').read_text());r=next(r for r in z['screen'] if r['n']==z['selected']);p=align(read(src,[r['n']])[r['n']]);p[:,:2]-=length(p)/2;return p,r
def prep(src,out):
 p,r=load(src,out);f=fixture(out);z=dict(n=len(p),source_v20=verify(group(src,len(p)),len(p)),fixture=f,ops=len(r['top']),gate=length(p)-.0001);(out/'plan.json').write_text(json.dumps(z,indent=2))
def main(src,out,arm):
 p,r=load(src,out);rr=[];best=None
 for k,(wt,ds,a,b) in enumerate(r['top']):
  es=[r['pairs'][a],r['pairs'][b]];steps=assign(p,es)[1-arm];ids=sum((e['ij'] for e in es),[]);st=[evalpair(p,e,steps[2*z:2*z+2]) for z,e in enumerate(es)]
  q=p.copy();q[ids,2]+=steps;i,j=cKDTree(p[:,:2]).query_pairs(1.52,output_type='ndarray').T;u,hh=allsep(q,i,j);g=hh.max(1);U,G=allsep(p,i,j);v,rec=hard(p,ids,steps,st);rec.update(i=k,ids=ids,steps=steps.tolist(),pair_preflight=st,source_faces=[e['normal'] for e in es],pair_ids=[e['ij'] for e in es],new_collisions_at_frozen_centers=int((g<-.00001).sum()),lost_slack_at_frozen_centers=float(np.maximum(0,-g).sum()),max_pre_repair_penetration=float(-g.min()))
  if v is not None:
   bb=serialize(v);(out/f'hard_{arm}_{k}.csv').write_bytes(bb);side=length(v)
   if best is None or side<best[0]:best=side,k
  rr.append(rec)
 (out/f'arm_{arm}.json').write_text(json.dumps(dict(best=best,rows=rr),indent=2))
if __name__=='__main__':
 src,out=map(Path,sys.argv[1:3])
 if sys.argv[3]=='prep':prep(src,out)
 else:main(src,out,int(sys.argv[3]))
