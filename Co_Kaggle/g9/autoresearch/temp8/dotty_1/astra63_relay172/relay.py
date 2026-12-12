"""Signed-row handoff, two shelf resets, continuous common-bearing chart."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
import warnings
warnings.filterwarnings('ignore',message='Unrecognized options detected')
import numpy as np,json,hashlib,math,sys,csv
from pathlib import Path
from ..ultra_318.strike import verts,intra,joins,sat_pairs,V20
from ..ultra_58_phasehub.core import audit_control
src=Path(__file__).resolve().parent.parent/'astra63_sector172'/'trial'
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
baseline=next(p for p in (Path('submission_13.csv'), Path('submissions/submission_13.csv')) if p.is_file())
pins={baseline:'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',
      str(src/'receipt.json'):'cc948618dca63d757d301b83ec76118945820bd13ecb43957c134c982c88805a',
      str(src/'changed_171.csv'):'6bfe4e6278734dc22cdaa0369194d9355a2dd0406bc9f43f5d76c6f64e6a1a4c',
      'autoresearch/common/official_v20.ipynb':V20}
assert all(sha(path)==digest for path,digest in pins.items())
rec=json.loads((src/'receipt.json').read_text())
asrc=rec['arms'][1]
W=13.609688853283598
L=13.614689853283598
def align(q,W):
    h=.5*(abs(np.cos(q[:,2]))+abs(np.sin(q[:,2])))
    q[:,:2]+=.5*(W-(q[:,:2]+h[:,None]).max(0)-(q[:,:2]-h[:,None]).min(0))
    return q
T=align(np.loadtxt(src/'changed_171.csv',delimiter=',',skiprows=1,usecols=(3,4,5)),W)
q=np.zeros((172,3));q[asrc['labels']]=T
q[108]=[*asrc['subunit_gauge']['center'],asrc['subunit_gauge']['angle']]
ids=np.arange(172);G=ids[abs(q[:,2])>.01];AX=ids[abs(q[:,2])<=.01]
g=rec['profile']['carrier']
p=np.array([[float(r[k]) for k in ('x','y','angle')] for r in csv.DictReader(baseline.open()) if r['n']=='172'])
p[:,2]=(p[:,2]+np.pi/4)%(np.pi/2)-np.pi/4;align(p,L)
np.set_printoptions(precision=7,suppress=True,linewidth=150)

from scipy.optimize import linprog
from scipy.sparse import csr_matrix
from time import process_time
tick=process_time()

OPTS={'threads':1,'presolve':False,'primal_feasibility_tolerance':1e-10,'dual_feasibility_tolerance':1e-10}
def problem(R,W,sub,rad=.15,what=108):
 u=np.array(sub)
 idx=np.full(len(R),-1);idx[u]=np.arange(len(u))
 i,j=np.triu_indices(172,1)
 i,j=(lambda b:(i[b],j[b]))(((idx[i]>=0)|(idx[j]>=0))&(np.linalg.norm(R[j,:2]-R[i,:2],axis=1)<1.9))
 d=R[j,:2]-R[i,:2];f=R[i,2];g=R[j,2]
 n0=np.stack([f,f+np.pi/2,g,g+np.pi/2],axis=1)
 A=np.stack([np.cos(n0),np.sin(n0)],axis=-1)
 H=abs(np.cos(f-g))+abs(np.sin(f-g))
 z=(d[:,None,:]*A).sum(-1)
 m=abs(z).argmax(1);m2=np.arange(len(i))
 n=A[m2,m,:]*np.sign(z[m2,m,None])
 gap=abs(z[m2,m])-.5*(1+H)
 C=2*len(u);F=np.zeros((len(i),C+1))
 for id,sgn in ((i,-1),(j,1)):
    yes=idx[id]>=0;F[(m2[yes,None],idx[id[yes],None]*2+np.arange(2)[None,:])]=n[yes,:]*sgn
 F[:,-1]=.5*np.where(i==what,np.where(m<2,1.,H),np.where(j==what,np.where(m>=2,1.,H),0.))
 hh=.5*(np.abs(np.cos(R[u,2]))+np.abs(np.sin(R[u,2])))
 bounds=list(zip(np.maximum(hh[:,None]-R[u,:2],-rad).ravel(),np.minimum(W-hh[:,None]-R[u,:2],rad).ravel()))+[(0,.3)]
 ret=linprog(np.r_[np.zeros(C),1.],A_ub=-csr_matrix(F),b_ub=gap,bounds=bounds,method='highs',options=OPTS)
 if not ret.success:return None,None,None
 Z=R.copy();Z[u,:2]+=ret.x[:-1].reshape(-1,2)
 used=[(int(x),int(y),int(k),float(lam)) for x,y,k,lam in zip(i,j,m,-ret.ineqlin.marginals) if lam>1e-7]
 return 1-ret.fun,Z,used

def start(w,b,relay):
 R=q.copy()
 R[AX,:2]=p[AX,:2]-(np.abs(p[AX,:2]-np.floor(p[AX,:2])-.5)>.24)*(L-w)
 R[14]=q[14];R[14,0]=w-8.5-.000025
 for i in [18,77,104,126,125,134,139,165]:R[i,0]=w-.5-int(L-p[i,0])
 for i in [115,134,140,141,146,138]:R[i,1]=.5+int(p[i,1])
 R[150,1]=w-.5
 R[131,1]=w-3.5
 R[91,1]=5.5
 R[129,2]=np.deg2rad(b)
 R[g,2]=np.deg2rad(np.where(p[g,2]<0,-b,b))
 R[[66,67,93]]=[[.5,w-5.5,0],[1.5,w-5.5,0],[2.5,w-5.5,0]]
 if relay:R[[3,6,83,10,108],2]=-np.deg2rad(b)
 return R
mob=np.r_[G,14]
def beta(w):
 return np.rad2deg(np.arctan2(w-12,w-11)+np.arccos(3/np.hypot(w-11,w-12)))-.00002

def analytic(w,b):
 c=math.cos(math.radians(b));s=math.sin(math.radians(b))
 d=c*c-s*s;a=2*c*s;H=a+d;h=(c+s)/2
 r=(w-1.5)*c+(w-.5)*s-10-h-H*.5
 l=.5*s+1.5*c+4.5+h
 D=a*l+d*(2*c*(2+h)+2)-(1+d)*r
 return D,1-D/H

from fractions import Fraction as Fr
from math import comb
from numpy.polynomial import Polynomial as Poly
def proof(wt='13.614689854',upper='0.40624',gauge='0.99963'):
    # tan(b/2) in [0,upper]. Positive denominators of the four inequalities are omitted.
    W0=Fr(wt); lo=Fr(0); hi=Fr(upper)
    T=Poly([Fr(0),Fr(1)]); D=1+T*T
    c=1-T*T;s=2*T;h=(c+s)*Fr(1,2)
    a=2*c*s;d=c*c-s*s;H=a+d;K=(D*D+H)*Fr(1,2)
    r=((W0-Fr(3,2))*c+(W0-Fr(1,2))*s-10*D-h)*D-H*Fr(1,2)
    l=s*Fr(1,2)+c*Fr(3,2)+D*Fr(9,2)+h
    X=2*D+h
    v20=s*Fr(5,2)-(W0-Fr(11,2))*c+D*Fr(5,2)+h
    d1=a*l*D+d*(2*c*X+2*D*D)-(D*D+d)*r
    d2=l*D**3+K*D**2-a*(r+K)+d*v20*D
    alt83=a*(r+K)-d*(v20-2*D)*D-K*D**2
    d3=X*D**4-s*alt83-c*(2*c*X-r)*D**2
    d1-=(1-Fr(gauge))*H*(D**2)
    d2-=(1-Fr(gauge))*(D**4)
    transverse=3*D-(W0-11)*c-(W0-12)*s
    def certify(q):
        m=int(q.degree())
        assert all(isinstance(z,(int,Fr)) for z in q.coef)
        v=[sum(q.coef[i]*comb(i,j)*lo**(i-j)*(hi-lo)**j for i in range(j,m+1)) for j in range(m+1)]
        assert all(isinstance(z,(int,Fr)) for z in v)
        b=[sum(v[j]*Fr(comb(k,j),comb(m,j)) for j in range(k+1)) for k in range(m+1)]
        assert min(b)>0,min(b)
        return dict(degree=m,minimum=float(min(b)),exact=[str(n) for n in b])
    def at(P,x):return sum(u*x**i for i,u in enumerate(P.coef))
    assert at(transverse,hi)>0
    assert (2*hi)*(W0-11)>(1-hi*hi)*(W0-12)
    return dict(width=wt,gauge=gauge,half_angle=[str(lo),str(hi)],transverse_shortfall_at_high=str(at(transverse,hi)/(1+hi*hi)),
                main=certify(d1),other20=certify(d2),other83=certify(d1*c*D**2+d*d3))

def full(A,w,gon=1.):
    # Independently project all 4 polygon corners on the two pairs of face normals.
    lengths=np.ones(len(A))
    if len(A)==172:lengths[108]=gon
    c=np.cos(A[:,2]);s=np.sin(A[:,2])
    F=np.stack([np.c_[c,s],np.c_[-s,c]],axis=1)
    T=A[:,None,:2]+lengths[:,None,None]*(np.array([[-.5,-.5],[-.5,.5],[.5,.5],[.5,-.5]])@F)
    i,j=np.triu_indices(len(A),1)
    N=np.concatenate((F[i],F[j]),axis=1).transpose(0,2,1)
    a=T[i]@N;b=T[j]@N
    g=np.maximum(a.min(1)-b.max(1),b.min(1)-a.max(1)).max(1)
    return dict(pairs=len(g),wall=min(T.min(),w-T.max()),minimum=g.min(),
                conflicts=[(int(i[k]),int(j[k]),float(g[k])) for k in np.flatnonzero(g<0)],
                nearest=[(int(i[k]),int(j[k]),float(g[k])) for k in np.where((i==108)|(j==108))[0][np.argsort(g[(i==108)|(j==108)])[:7]]] if len(A)==172 else [])
def supports(A,w,b,m):
    c=math.cos(math.radians(b));s=math.sin(math.radians(b));h=(c+s)*.5
    u=np.array([s,c]);v=np.array([c,-s]);U=np.array([c,s]);V=np.array([s,-c])
    cases=[(u,[45,1,5,9,15,108]),(v,[83,10,108]),
           (U,[108,20,23,24,30,33,36,38,39,41,42,158]),
           (U,[83,13,16,21,26,33,36,38,39,41,42,158]),
           (V,[93,13,17,20]),(v,[60,7,11,15,111]),(np.array([1.,0.]),[70,83])]
    out=[]
    for n,chain in cases:
        row=[]
        for i,j in zip(chain,chain[1:]):
            def radius(k):
                return (.5*m if k==108 else .5)*(abs(n@np.array([np.cos(A[k,2]),np.sin(A[k,2])]))+abs(n@np.array([-np.sin(A[k,2]),np.cos(A[k,2])])))
            gap=n@(A[j,:2]-A[i,:2])-radius(i)-radius(j)
            assert gap>=-1e-9,(i,j,gap)
            row.append(float(gap))
        out.append(dict(path=chain,direction=n.tolist(),slacks=row))
    return out
def one(root,w,relay):
    b=beta(w)
    R=start(w,b,relay)
    m,Z,active=problem(R,w,mob,.15)
    assert m is not None
    pr=None
    if relay:
        D,limit=analytic(w,b)
        assert abs(limit-m)<3e-10
        pr=dict(deficit=D,limit=limit,supports=supports(Z,w,b,m))
    # Unit squares do not change size. Dot centers outward, then provide wall clearance.
    out=w+7e-7
    H=Z.copy();H[:,:2]=H[:,:2]*(1+3e-8)+1e-7
    all_units=full(H,out)
    pressure=full(H,out,m-1e-7)
    assert all_units['conflicts'] and all(108 in (i,j)for i,j,_ in all_units['conflicts'])
    assert pressure['minimum']>2e-8 and pressure['wall']>2e-8
    units=H[ids!=108]
    check=full(units,out)
    assert check['minimum']>2e-8 and check['wall']>2e-8
    exact=audit_control(root,units,out)
    assert exact['side']<(L if w>W else 13.60968985328)
    return dict(box=w,packed_box=out,angle_degrees=b,relay=relay,certificate=pr,
                hard_units=check,full_unit_try=all_units,gauge_only=dict(side=m-1e-7,pose=H[108].tolist(),test=pressure),
                selected_SAT_LP=m,physical=exact,saved_sha256=sha(root/exact['file']),
                anchors_and_seam={str(i):Z[i].tolist() for i in [3,6,7,10,11,14,15,17,20,23,45,70,83,93,108,119,129,138,150,158]})
def main():
    root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent
    result=dict(board='4f33726',pins=pins,labels_in_csv=ids[ids!=108].tolist(),
                scope='One common-bearing relay row. Control keeps the same shelf changes and leaves row 83/10/108 and posts 3/6 unchanged.',
                polynomials=[proof(),proof('13.609689854','0.39992','0.98240')],trials={},score_change=0)
    for label,w in [('gate',W),('near_source',L-2e-6)]:
        for relay in (False,True):
            arm=label+('_relay' if relay else '_held')
            t=one(root/arm,w,relay)
            print(arm,t['physical']['side'],t['gauge_only']['side'],t['full_unit_try']['minimum'],flush=True)
            result['trials'][arm]=t
    assert process_time()-tick<140
    (root/'receipt.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('process CPU seconds since setup:',process_time()-tick)
if __name__=='__main__':main()

