"""Direct feasibility tests of the six cuts and the orthogonal obstruction, not complete packings."""
import math,numpy as np,sys,json,hashlib,time,csv
from pathlib import Path
from itertools import combinations
from scipy.optimize import linprog
from fractions import Fraction as F
BS=next(p for p in (Path('submission_13.csv'), Path('submissions/submission_13.csv')) if p.is_file())
SOURCE='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616'
assert hashlib.sha256(BS.read_bytes()).hexdigest()==SOURCE
raw=[]
for r in csv.DictReader(BS.open()):
    if r['n']=='327':
        assert int(r['square_id'])==len(raw)
        raw.append(tuple(r[k]for k in ('x','y','angle')))
    if len(raw)==327:break
L=18.583782190151947;W=L-.005
p=np.asarray(raw,float);t=(p[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
p[:,2]=t;p[:,:2]+=0
def ax(t):return np.array([np.cos(t),np.sin(t)])
def V(x):return np.array([-x[1],x[0]])
def spread(t):return .5*(abs(np.cos(t))+abs(np.sin(t)))
def sat(x,y):
    i,j=x[2],y[2]
    A=np.array([ax(i),V(ax(i)),ax(j),V(ax(j))])
    dis=A@(y[:2]-x[:2])
    d=abs(dis)-(.5+spread(i-j))
    k=np.argmax(d)
    return d[k],A[k]*np.sign(dis[k]),k,d

groups=[[302,301,303,299,294],[321,320,318,316,317],[106,83,67,54,43],[113,91,73,59,46],[118,93,76,61,48],[126,100,82,65,49]]

from scipy.sparse import coo_matrix
I0,J0=np.triu_indices(327,k=1)
small=np.max(abs(p[I0,:2]-p[J0,:2]),axis=1)<2.
I,J=I0[small],J0[small]
d=p[J,:2]-p[I,:2]
K=np.array([sat(p[i],p[j])[2]for i,j in zip(I,J)])
direct=np.sign((d*np.stack([np.cos(t[np.where(K<2,I,J)]+np.pi/2*(K%2)),np.sin(t[np.where(K<2,I,J)]+np.pi/2*(K%2))],axis=1)).sum(axis=1))
A=np.where(abs(t)<.1)[0].tolist()
Xh=np.where(abs(t)>.1)[0].tolist()
TT=[i for G in groups for i in G[1:4]]
def pack(rm=(),down=(),ang=38.5,tol=2e-7,pr=False,quiet=False):
 U=t.copy()
 U[list(down)]=-np.radians(ang)
 sel=np.array([i for i in range(len(p))if i not in rm])
 H=spread(U) +tol
 rad=np.where(abs(t)<.1,.19,.063)
 bds=list(zip(np.maximum(p[:,:2]-rad[:,None],H[:,None]).ravel(),np.minimum(p[:,:2]+rad[:,None],W-H[:,None]).ravel()))
 a=U[np.where(K<2,I,J)]+np.pi/2*(K%2)
 B=np.stack([np.cos(a),np.sin(a)],axis=1)*direct[:,None]
 sep=.5+spread(U[I]-U[J])+tol
 n=len(t)
 X=np.array([k for k,(i,j) in enumerate(zip(I,J))if i not in rm and j not in rm])
 m=len(X)
 M=coo_matrix((np.c_[B[X],-B[X],-np.ones(m)].ravel(),(np.repeat(np.arange(m),5),np.c_[2*I[X],2*I[X]+1,2*J[X],2*J[X]+1,np.full(m,2*n)].ravel())),shape=(m,2*n+1)).tocsr()
 Y=-sep[X]
 T=linprog(np.r_[np.zeros(2*n),1],A_ub=M,b_ub=Y,bounds=bds+[(None,None)],method='highs',options={'threads':1,'presolve':False,'primal_feasibility_tolerance':1e-10,'dual_feasibility_tolerance':1e-10})
 assert T.success
 aa=X[np.flatnonzero(T.ineqlin.marginals<-1e-9)]
 if pr:print([(int(i),int(j))for i,j in zip(I[aa],J[aa])if i in Xh or j in Xh])
 if not quiet:print('drop',rm,'down',len(down),'min slack',-T.fun)
 return -T.fun,np.c_[T.x[:-1].reshape(-1,2),U][sel,:],sel

from autoresearch.temp8.dotty_1.n115_material_transport.transport import exact
seam=[77,89,64,71,62,68,66,69]
detached=set(Xh)-set(TT)
arms=[('held',detached|{83,76,73,82,320,301},[]),('turned',detached,TT)]
arms += [('omit'+str(i),detached-set(seam)|{i},TT) for i in seam]
def replay(q,sel):
    n=len(q);i,j=np.triu_indices(n,1);u=q[:,2]
    h=spread(u)
    box=float(np.minimum(q[:,:2]-h[:,None],W-h[:,None]-q[:,:2]).min())
    delta=q[j,:2]-q[i,:2];angles=np.c_[u[i],u[i]+np.pi/2,u[j],u[j]+np.pi/2]
    depth=abs(delta[:,0,None]*np.cos(angles)+delta[:,1,None]*np.sin(angles)).max(axis=1)-.5-spread(u[i]-u[j])
    m=float(depth.min());assert m>1.e-7 and box>1.e-7
    a=np.isin(sel,A);dd=q[:,:2]-p[sel,:2]
    rx=float(abs(dd[a]).max());rt=float(np.linalg.norm(dd[~a],axis=1).max())
    assert rx<.2 and rt<.09
    assert sum(a)==274 and len(set(sel))==n
    return dict(pairs=len(depth),min_sat=m,min_wall=box,max_axis_displacement=rx,max_tilt_distance=rt)
def create(out):
    out.mkdir(exist_ok=True,parents=True);data={}
    for id,drop,down in arms:
        val,q,sel=pack(sorted(drop),down=down,quiet=True);assert val>0
        z=exact(q,W,out,id);assert z['side']<W and z['center_expansion']==0
        z.update(replay(q,sel),labels=list(map(int,sel)))
        data[id]=z;print(id,z['n'],z['side'])
    (out/'receipt.json').write_text(json.dumps(data,indent=2)+'\n')
def check(out):
    file=out/'receipt.json'
    data=json.loads(file.read_text());a=json.loads((out/'four_route_audit.json').read_text())
    assert hashlib.sha256(file.read_bytes()).hexdigest()==a['receipt_sha256']
    for id,drop,down in arms:
        z=data[id];s=a['csv'][z['csv']];src=out/z['csv']
        assert hashlib.sha256(src.read_bytes()).hexdigest()==z['sha256']==s['sha256']
        assert len(s['verdict'])==4 and all(float(t['side'])<W for t in s['verdict'].values())
        sel=np.array(sorted(set(range(327))-drop))
        assert list(sel)==z['labels'] and len(sel)==s['n']
        q=np.array([[float(r[k])for k in ('x','y','angle')] for r in csv.DictReader(src.open())])
        q[:,:2]+=W/2
        rep=replay(q,sel)
        u=t.copy();u[down]=-np.radians(38.5)
        assert np.max(abs(q[:,2]-u[sel]))<1.e-13
    print(len(arms),'witnesses passed; min sat',min(z['min_sat']for z in data.values()),'worst side',max(z['side']for z in data.values()))
if __name__=='__main__':(check if '--verify'in sys.argv else create)(Path(sys.argv[1]))

