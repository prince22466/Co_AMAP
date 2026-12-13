"""Hard finite true-orientation branch changes, with a second LP on chosen angles and receipts."""
from selection import *
from scipy.optimize import linprog,milp,Bounds,LinearConstraint
from scipy.sparse import coo_matrix
from scipy.spatial.distance import cdist
from transfer_patch import serialize,verify
import time
def calc(p,which,choices,menu,T,exact=(),tlimit=5.):
 md=Model(p,.78);p=md.p;n=md.n;L=md.L;sp={tuple(v['edge']):v for v in which};new={tuple(v['edge']):np.array(v['alternatives'][k][2]) for v,k in zip(which,choices)}
 # Build orientation choices from local new-plane cues, not other packings.
 orient=[[float(a)] for a in p[:,2]]
 if len(exact):orient=[[float(a)] for a in exact]
 elif menu:
  for (i,j),u in new.items():
   nn=np.arctan2(u[1],u[0]);active=np.flatnonzero(cdist(p[:,:2],p[[i,j],:2]).min(1)<1.50)
   for h in active:
    da=(nn-p[h,2]+np.pi/4)%(np.pi/2)-np.pi/4
    for fac in (1.,.5):
     th=p[h,2]+fac*da
     if min(abs(th-np.array(orient[h])))>1e-5:orient[h].append(float(th))
 offs=np.r_[0,np.cumsum([len(x) if len(x)>1 else 0 for x in orient])];N=2*n+1+int(offs[-1]);Lidx=2*n
 rows=[];cols=[];vals=[];low=[];high=[];pad=7e-8 if len(exact) else 5e-9;fail=.003
 def row(coeff,b,lb=-np.inf):
  for it,w in coeff:
   if w!=0:rows.append(len(low));cols.append(it);vals.append(w)
  low.append(lb);high.append(b)
 def coeff(i,u,f):
  th=np.array(orient[i]);s=.5*(abs(np.cos(th)*u[0]+np.sin(th)*u[1])+abs(-np.sin(th)*u[0]+np.cos(th)*u[1]));return ([],s[0]*f) if len(th)==1 else (list(zip(range(Lidx+1+offs[i],Lidx+1+offs[i+1]),s*f)),0.)
 for (i,j),u in zip(md.ij,md.U):
  for v,sg in [(new[(i,j)],1),(np.array(sp[(i,j)]['old'])/D,-1)] if (i,j) in sp else [(u,1)]:
   ai,bi=coeff(i,v,sg);aj,bj=coeff(j,v,sg);xy=[(2*i,-sg*v[0]),(2*i+1,-sg*v[1]),(2*j,sg*v[0]),(2*j+1,sg*v[1])]
   row(xy+ai+aj,sg*(p[i,:2]-p[j,:2])@v-bi-bj-(pad if sg==1 else fail+pad))
 for i in range(n):
  a,b=coeff(i,np.array([1.,0.]),1.)
  for k in (0,1):
   row([(2*i+k,-1)]+a,p[i,k]-b-pad)
   row([(2*i+k,1),(Lidx,-1)]+a,L-p[i,k]-b-pad)
  if len(orient[i])>1:row([(j,1.) for j in range(Lidx+1+offs[i],Lidx+1+offs[i+1])],1.,1.)
 A=coo_matrix((vals,(rows,cols)),shape=(len(low),N)).tocsr();c=np.zeros(N);c[Lidx]=1.;lb=[-.78]*(2*n)+[-.06]+[0]*int(offs[-1]);ub=[.78]*(2*n)+[1.20]+[1]*int(offs[-1])
 if offs[-1]:
  r=milp(c,integrality=np.r_[np.zeros(Lidx+1),np.ones(offs[-1])],bounds=Bounds(lb,ub),constraints=LinearConstraint(A,low,high),options=dict(time_limit=tlimit,mip_rel_gap=1e-7));lbsol=getattr(r,'mip_dual_bound',None)
 else:r=linprog(c,A_ub=A,b_ub=high,bounds=list(zip(lb,ub)),method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9});lbsol=None
 info=dict(code=int(r.status),message=r.message,feasible=r.x is not None,angle_binary_count=int(offs[-1]),changes=len(sp),dual_L=(L+lbsol if lbsol is not None else None))
 if r.x is None:return info,None
 x=r.x;q=p.copy();q[:,:2]+=x[:2*n].reshape(n,2)
 for i,a in enumerate(orient):q[i,2]=a[0] if len(a)==1 else a[np.argmax(x[Lidx+1+offs[i]:Lidx+1+offs[i+1]])]
 info['lp_L']=L+x[Lidx];return info,q
def go(src,out,m):
 st=time.monotonic();z=json.loads((out/'selection.json').read_text());p=read(src,[332])[332];T=z['strict_goal'];which=z[['selected','decoy'][m]];K=len(which)
 combos=[tuple([0]*K)]+[tuple(1 if j==i else 0 for j in range(K)) for i in range(min(4,K))]
 rows=[];best=None
 for ks in combos:
  for menu in [0,1]:
   info,q=calc(p,which,ks,menu,T);info['ks']=ks;info['menu']=menu
   if q is not None:
    re,qp=calc(p,which,ks,False,T,q[:,2]);info['hard_refit']=re
    if qp is not None:
     bb=serialize(qp);ck=verify(bb,332);info['v20']=ck
     if all(t['reason']=='ok' for t in ck.values()):
      vals=[]
      for d,k in zip(which,ks):
       i,j=d['edge'];u=np.array(d['old'])/D;nv=np.array(d['alternatives'][k][2])
       def gap(v):
        rr=qp[[i,j],2];rad=.5*sum(abs(np.cos(rr)*v[0]+np.sin(rr)*v[1])+abs(-np.sin(rr)*v[0]+np.cos(rr)*v[1]));return float((qp[i,:2]-qp[j,:2])@v-rad)
       vals.append([gap(u),gap(nv)])
      assert max(x[0] for x in vals)<-.002999 and min(x[1] for x in vals)>0;info['verified_old_new_gaps']=vals
      s=max(DD(t['side']) for t in ck.values())
      if best is None or s<best[0]:best=s,bb,ck,ks,menu
   rows.append(info);print(m,ks,menu,info['code'],info.get('lp_L'),round(time.monotonic()-st,2),flush=True)
 result=dict(name=['targeted','decoy'][m],rows=rows,elapsed_s=time.monotonic()-st)
 if best:
  s,b,ck,ks,me=best;result.update(side=str(s),sha=hashlib.sha256(b).hexdigest(),v20=ck,combination=ks,menu=me);(out/f'best_{m}.csv').write_bytes(b)
 (out/f'arm_{m}.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':go(*map(Path,sys.argv[1:3]),int(sys.argv[3]))
