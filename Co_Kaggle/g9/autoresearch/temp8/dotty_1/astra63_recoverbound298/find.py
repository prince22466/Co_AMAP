"""Optional discovery only. python -B dotty_1/astra63_recoverbound298/find.py /tmp/witness.json"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import math,numpy as np, collections,itertools,csv
A=np.array([[float(r[x])for x in ['x','y','angle']]for r in csv.DictReader(open("submissions/submission_13.csv"))if r['n']=='299'])
A[:,2]=(A[:,2]+math.pi/4)%(math.pi/2)-math.pi/4
H=lambda P:.5*(np.abs(np.cos(P[:,2]))+np.abs(np.sin(P[:,2])))
A[:,:2]-=np.min(A[:,:2]-H(A)[:,None],axis=0)
L=(A[:,:2]+H(A)[:,None]).max()
C=17.7776

from scipy.optimize import linprog
from scipy import sparse
import os,sys

def model(A,delta=.035,r=0):
 n=len(A)
 x,y,t=A.T
 a,b=np.cos(t),np.sin(t)
 hs=np.abs(t)-r;hs=np.clip(hs,0,np.pi/4);H=(np.cos(hs)+np.sin(hs))*.5
 E=np.array([a,b]).T
 V=np.array([-b,a]).T
 u,v=np.where(np.triu(((x[:,None]-x)**2+(y[:,None]-y)**2<4),1))
 D=np.stack([E[u],V[u],E[v],V[v]],axis=1)
 d=A[v,:2]-A[u,:2]
 dp=(d[:,None,:]*D).sum(-1)
 D*=np.sign(dp[:,:,None]);dp=np.abs(dp)
 dv=np.abs((d[:,None,1]*D[:,:,0]-d[:,None,0]*D[:,:,1]))
 f=np.maximum(0,np.abs((t[u]-t[v]+math.pi/4)%(math.pi/2)-math.pi/4)-2*r)
 R=.5*(1+np.cos(f)+np.sin(f))
 gap=dp-R[:,None]+r*(dv+2*delta*np.abs(D).sum(-1))
 rows=[];sec={};used=[]
 for z,(i,j) in enumerate(zip(u,v)):
    ok=np.where(gap[z]+2*delta*np.abs(D[z]).sum(-1)>=-1e-8)[0]
    if np.max(gap[z]-2*delta*np.abs(D[z]).sum(-1))>=0:continue
    common=set()
    for k in ok:
        q,p=D[z,k]
        if (round(q,10),round(p,10))in common:continue
        common.add((round(q,10),round(p,10)))
    sec[i,j]=[(D[z,k],gap[z,k])for k in ok]
    normals=[D[z,k]for k in ok]
    # candidate relaxed support inequalities
    test=[*normals]
    if len(common)>1:
      for g,h in itertools.combinations(normals,2):
        test.append((g+h)/2)
    T=[]
    for p in test:
       B=min(max(-2*delta*abs(p).sum(),max(-1e9,-max(0,np.dot(p,Q)/np.dot(Q,Q))*gap[z,k]-2*delta*np.abs(p-Q*max(0,np.dot(p,Q)/np.dot(Q,Q))).sum(),*[ -p[a]/Q[a]*gap[z,k]-2*delta*np.abs(p-Q*p[a]/Q[a]).sum() for a in range(2)if abs(Q[a])>1e-10 and p[a]*Q[a]>0] )) for k,Q in zip(ok,normals))
       if B<=-2*delta*abs(p).sum()+1e-12:continue
       if any(np.linalg.norm(p-b[0])<1e-10 for b in T):continue
       T.append((p,B))
       rows.append((i,j,*p,-B,0.))
 for i in range(n):
    for k in range(2):
      for sign in (-1,1):
        gap=L/2+sign*(A[i,k]-L/2)-H[i]
        if gap<2*delta:
          rows.append((n+k*2+int(sign>0),i,sign*(k==0),sign*(k==1),gap,H[i]))

 I=[];J=[];Z=[]
 for m,(i,j,q,p,g,h)in enumerate(rows):
   I.extend((m,m,m,m));J.extend((2*i,2*i+1,2*j,2*j+1));Z.extend((q,p,-q,-p))
 W=sparse.csr_matrix((Z,(I,J)),shape=(len(rows),2*(n+4)))[:,:2*n]
 extra=-np.array([.5*(i>=n)for i,j,*_ in rows])
 W=sparse.hstack([W,extra[:,None]]).tocsr()
 gaps=np.array([r[-2]for r in rows])
 return W,gaps,rows,sec


from time import process_time
class Chart:
 def __init__(self,d,r):
    self.delta=d;self.rad=r
    self.W,self.gaps,self.base,self.sec=model(A,d,r)
    self.rows=self.base.copy()
    self.lookup={}
    self.n=len(A)
    for (i,j),v in self.sec.items():
       normals=[]
       for q,g in v:
          if any(np.linalg.norm(q-p)<1e-10 for p,w,k in normals):continue
          k=len(self.rows)
          normals.append((q,g,k));self.rows.append((i,j,*q,g,1))
       if len(normals)>1:self.lookup[i,j]=normals
    self.cost=np.r_[np.zeros(2*self.n),1]
    self.bounds=[(-d,d)]*(2*self.n)+[(None,None)]
    self.G=np.array([r[-2]+(.5*(C-L) if r[0]>=self.n else 0)for r in self.rows])
    ZZ=np.zeros((len(self.rows)-len(self.base),self.n*2+1))
    for k,(i,j,x,y,g,b)in enumerate(self.rows[len(self.base):]):
       ZZ[k,2*i:2*i+2]=x,y;ZZ[k,2*j:2*j+2]=-x,-y
    self.M=sparse.hstack([sparse.vstack([self.W,sparse.csr_matrix(ZZ)])[:,:-1],-np.ones((len(self.rows),1))]).tocsr()
    self.pairs=np.array([r[:2]for r in self.rows])
    pj=self.lookup
    self.ij=np.array(list(pj))
    self.K=np.array([[vals[min(j,len(vals)-1)][2]for j in range(4)]for vals in pj.values()])
 def LP(self,single=-1,forced=(),detail=0):
    base=np.flatnonzero(~np.isin(self.pairs[:len(self.base)],single).any(axis=1))
    sel=np.array(list(base)+list(forced),dtype=int)
    sol=linprog(self.cost,A_ub=self.M[sel],b_ub=self.G[sel],bounds=self.bounds,method='highs-ds',options={'threads':1,'primal_feasibility_tolerance':1e-8,'dual_feasibility_tolerance':1e-8})
    if not sol.success: return None
    K=sel[sol.ineqlin.marginals<-1e-8]
    U=set(self.pairs[K].ravel())-set(range(299,303))
    bounds=(self.M@sol.x-self.G)[self.K].min(axis=1)
    order=np.argsort(-bounds)
    V=[(round(float(bounds[k]),6),tuple(map(int,self.ij[k])))for k in order if bounds[k]>2e-8]
    if detail:print('lower',round(L+sol.fun,8),'K',len(K),'viol',len(V),'top',V[:8])
    return sol.fun,U,K,V,sol,sel


import json
from pathlib import Path
src=Path(__file__).resolve().parent
R=10**11
pa=[(45,82),(257,261),(89,156),(136,174),(262,280)]
def roundrow(row):
 i,j,x,y,*_=row
 return (int(i),int(j),round(float(x)*R),round(float(y)*R))
def lift(c,pair,skip=()):
 out=[];U=set(pair)
 for Q,G,k in c.lookup[pair]:
    s=c.LP(skip,[k])
    if s[0]<.0000005:return None
    b,u,K,V,res,sel=s
    K={int(j):round(-w*R)for j,w in zip(sel,res.ineqlin.marginals)if w<-1e-8}
    rows=[(*roundrow(c.rows[j]),v)for j,v in sorted(K.items())]
    U.update(i for row in rows for i in row[:2]if i<299)
    out.append(dict(rows=rows,face=roundrow(c.rows[k])[-2:]))
 return sorted(U),dict(pair=pair,branches=out)

if __name__=='__main__':
    sname=sys.argv[1]
    c=Chart(.12,.0005)
    s=c.LP()
    print('relax',s[0])
    ev=np.clip(np.rint(s[4].x[:-1]*R).astype('int64'),-round(c.delta*R),round(c.delta*R))
    result=dict(rows=[roundrow(row)for row in c.base],witness=ev.tolist())
    U,p=lift(c,(45,82),[24]);print('U',U)
    def trial(P,U,skip=()):
     out=set(skip)
     t=lift(c,P,skip)
     if not t:return None
     B,Q=t;B=set(B)
     k=0
     while True:
        for m in sorted(B&set(U)):
           if m in P:continue
           k+=1
           r=lift(c,P,list(out|{m}))
           if r:
              B,Q=r;B=set(B);out.add(m);break
        else:break
     print('B',P,'len',len(B),'skip',len(skip),'common',[(i,round(A[i,:2].sum()-L,4))for i in B&set(U)],'trials',k,'time',process_time())
     return B,Q
    wp=[i for i in U if A[i,0]+A[i,1]>L+.6]
    
    B,Q=trial((257,261),U,wp)
    
    wp2=[128,186]+[i for i in range(299)if A[i,2]>.25]
    D,pp=trial((262,280),U,wp2)
    print('D',sorted(D))
    print('time',process_time())
    classes=[(U,p),(B,Q),(D,pp)]
    result['packets']=[p for U,p in classes]
    Path(sname).write_text(json.dumps(result,separators=(',',':'))+'\n')
    import resource
    print('cpu',process_time(),'peak',resource.getrusage(0).ru_maxrss)

