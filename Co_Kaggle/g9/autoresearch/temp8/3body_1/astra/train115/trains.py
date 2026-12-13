"""Variable dense train lengths + joint endpoint phases on both sides of a ragged two-bearing interface."""
import sys,json,time,itertools,warnings
from pathlib import Path
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.spatial import cKDTree
from scipy import sparse
from refit import checks
from pilot import margin,half
warnings.filterwarnings('ignore',message='Unrecognized options detected:')
PITCH=1.000012;EPS=3e-6
def rotate(a):return np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
def bank(a,L,b,sigma,phases):
 e=np.array([np.cos(a),np.sin(a)]);f=np.array([-np.sin(a),np.cos(a)]);c=L/2;h=half(a)+EPS;rows=[]
 for j in range(-20,21):
  v=(j+sigma)*PITCH;mid=np.array([c,c])+v*f;low=-30.;hi=30.
  for d in [0,1]:
   if abs(e[d])<1e-10:
    if mid[d]<h or mid[d]>L-h:low=10;hi=-10
   else:
    x,y=sorted([(h-mid[d])/e[d],(L-h-mid[d])/e[d]]);low=max(low,x);hi=min(hi,y)
  if low>hi:continue
  # Each train grows into the common box from its own bank boundary (left for A/right for B).
  opts=[]
  for phase in phases:
   n=int(np.floor((hi-low-phase)/PITCH))+1
   if n<=0:continue
   t=low+phase+np.arange(n)*PITCH if not b else hi-phase-np.arange(n)*PITCH
   opts.append(np.c_[mid+t[:,None]*e,np.full(n,a)])
  if opts:rows.append((b,j,opts))
 return rows
def fixture(fA,fB):
 rows=[]
 for b,lens,ph in [(0,[1,2],fA),(1,[3,2],fB)]:
  for j,m in enumerate(lens):
   opts=[]
   for phase in ph:
    a=b*np.deg2rad(1.5);x=.51+phase+np.arange(m)*PITCH if b==0 else 3.63-phase-np.arange(m)*PITCH
    p=np.c_[x,np.full(m,.62+1.12*j)]
    if b:p=(p-[4.15,1.])+[0.,0.];p=p@rotate(a).T+[4.15,1.]
    opts.append(np.c_[p,np.full(m,a)])
   rows.append((b,j,opts))
 return rows
def solve(rows,withphase,threshold=0,sec=6):
 table=[];ps=[];L=[];H=[];I=[];J=[];V=[];first={};gid=[];stage=[]
 def add(js,vs,lo,hi):I.extend([len(L)]*len(js));J.extend(js);V.extend(vs);L.append(lo);H.append(hi)
 for r,(b,j,opts) in enumerate(rows):
  first[r]=[]
  for g,p in enumerate(opts):
   le=len(ps);hits=list(range(le,le+len(p)));first[r].append(le);ps.extend(p);gid.extend([r]*len(p));stage.extend(range(len(p)))
   for i in hits[1:]:add([i,i-1],[1.,-1.],-np.inf,0.)
   table.append((r,b,j,g,hits))
  add(first[r],np.ones(len(first[r])),0,1)
 P=np.array(ps);N=len(P);gr=np.array(gid);depth=np.array(stage);b=np.array([v[0] for v in rows])[gr]
 pairs=cKDTree(P[:,:2]).query_pairs(1.415,output_type='ndarray');u,v=pairs.T;q=(gr[u]!=gr[v])&(margin(P[u],P[v])<EPS);u,v=u[q],v[q]
 # For monotone contiguous prefixes, a conflict of endpoints (i,j) dominates all deeper pairs in that phase pair.
 opt=np.zeros(N,int)
 for k,t in enumerate(table):opt[t[-1]]=k
 seen={}
 for i,j in zip(u,v):
  if opt[i]>opt[j]:i,j=j,i
  seen.setdefault((opt[i],opt[j]),[]).append((int(i),int(j)))
 for cs in seen.values():
  last=1<<30
  for i,j in sorted(cs,key=lambda t:(depth[t[0]],depth[t[1]])):
   if depth[j]>=last:continue
   add([i,j],[1,1],-np.inf,1);last=depth[j]
 # Force each active bank's train rows to be consecutive. For each adjacent occupied pair
 # require overlapping longitudinal projections (neighboring intact rows touch within 12 microunits).
 extra=0
 for bank0 in (0,1):
  rr=[r for r,z in enumerate(rows) if z[0]==bank0];ss=[]
  for seq,r in enumerate(rr):
   st=N+extra;extra+=1;ss.append(st);js=first[r]+([*first[rr[seq-1]]] if seq else [])+[st]
   vs=[1]*len(first[r])+([-1]*len(first[rr[seq-1]]) if seq else [])+[-1];add(js,vs,-np.inf,0)
  add(ss,np.ones(len(ss)),0,1)
 for q,(r,b0,j,phase,ids) in enumerate(table):
  for r2,b2,j2,phase2,ids2 in table:
   if b0!=b2 or j2!=j+1:continue
   e=np.array([np.cos(P[ids[0],2]),np.sin(P[ids[0],2])]);t1=P[ids,:2]@e;t2=P[ids2,:2]@e
   # To connect both trains, each root must be within length 1 of at least one unit of the other train,
   # or the other root already lies behind it. Monotone tangent coordinate increases with depth in this frame.
   t1*=1 if b0==0 else -1;t2*=1 if b0==0 else -1
   if t1[0]>t2[0]:src,other,target=ids,ids2,t1[0];tt=t2
   else:src,other,target=ids2,ids,t2[0];tt=t1
   needed=np.flatnonzero(tt>target-.98)
   if not len(needed):add([src[0],other[0]],[1,1],-np.inf,1)
   elif needed[0]>0:add([src[0],other[0],other[int(needed[0])]],[1,1,-1],-np.inf,1)
 if threshold:
  for bb in (0,1):
   ix=np.where(b==bb)[0];add(ix,np.ones(len(ix)),threshold,np.inf)
 A=sparse.coo_matrix((V,(I,J)),shape=(len(L),N+extra)).tocsc()
 z=milp(np.r_[-np.ones(N),np.zeros(extra)],integrality=np.ones(N+extra),bounds=Bounds(0,1),constraints=LinearConstraint(A,L,H),options={'threads':1,'time_limit':sec,'mip_rel_gap':0.,'random_seed':32})
 if z.x is None:return dict(status=z.message,bound=getattr(z,'mip_dual_bound',None)),None
 pick=np.where(z.x[:N]>.5)[0];p=P[pick];ck=checks(p);out=dict(status=z.message,count=len(pick),finite_bound=None if getattr(z,'mip_dual_bound',None) is None else float(-z.mip_dual_bound),num_sites=N,num_rows=len(rows),bank_counts=[int(sum(b[pick]==bb)) for bb in (0,1)],v20=ck,non_axis=int(sum(abs(p[:,2])>1e-8)),row_choices=[dict(bank=t[1],row=t[2],phase_index=t[3],count=int(sum(z.x[t[-1]]>.5))) for t in table if z.x[t[-1][0]]>.5])
 if not all(x['reason']=='ok' for x in ck.values()):raise ValueError(out)
 return out,p
def gate():
 out={}
 for a,b in itertools.product((0,1),repeat=2):
  rows=fixture([.26,0.] if a else [.26],[.26,0.] if b else [.26]);z,p=solve(rows,True,0);out[f'{a}{b}']=z;print(f'gate{a}{b}',z['count'],flush=True)
  if a==b==1:np.savetxt('control.csv',p,delimiter=',',fmt='%.16g')
 if out['11']['count']!=8 or any(out[k]['count']>=8 for k in ('00','10','01')):raise ValueError('bad gate')
 Path('gate.json').write_text(json.dumps(out,indent=2))
def actual(key):
 # Two density-first banks, not donor-derived. Each individual bank is an explicitly legal dense construction.
 L=10.98;a,b,pa,pb=cases[key];result={}
 for name,ph in [('fixed',[.38]),('free',[.38,.0,.22,.59,.78])]:
  A=bank(np.deg2rad(a),L,0,pa,ph);B=bank(np.deg2rad(b),L,1,pb,ph)
  bankmax=[sum(max(len(p) for p in row[2]) for row in rr) for rr in (A,B)]
  z,p=solve(A+B,name=='free',13,8);z['unmixed_bank_sizes']=bankmax;result[name]=z
  if p is not None:np.savetxt(key+'_'+name+'.csv',p,delimiter=',',fmt='%.16g')
  print(key,name,z.get('count'),z.get('finite_bound'),bankmax,flush=True)
 Path(key+'.json').write_text(json.dumps(result,indent=2))
cases={'counter':(12.,-27.,.21,.56),'axis_tilt':(0.,36.,.51,.19),'gentle_steep':(5.,-40.,.22,.71)}
if __name__=='__main__':
 if sys.argv[1]=='gate':gate()
 else:actual(sys.argv[1])
