"""n=41: simultaneous crossed-load replacements, physical controls and analytic floor."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from time import process_time
tick=process_time()
import numpy as np,csv,json,sys,hashlib
from pathlib import Path
from ..ultra_318.strike import verts,sat_pairs,V20
from ..ultra_58_phasehub.core import audit_control
W=6.921693094468808
L=6.926693094468808
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
baseline=next(p for p in (Path('submission_13.csv'), Path('submissions/submission_13.csv')) if p.is_file())
pins={baseline:'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',
      'autoresearch/common/official_v20.ipynb':V20}
assert all(sha(k)==v for k,v in pins.items())
A=np.array([[float(r[k])for k in ('x','y','angle')] for r in csv.DictReader(baseline.open()) if r['n']=='41'])
A[:,:2]-=verts(A).min((0,1))
A[:,2]=(A[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
np.set_printoptions(precision=7,suppress=True,linewidth=150)


assert len(A)==41 and np.max(np.abs(A[:26,2]))<1e-10
assert np.ptp(A[26:36,2])<1e-10 and np.ptp(A[36:,2])<1e-10
assert abs(verts(A).max()-L)<1e-12
import warnings
warnings.filterwarnings('ignore',message='Unrecognized options detected')

from scipy.optimize import linprog,root
src=A.copy()
ii,jj=np.triu_indices(41,1)
def basis(g):
 c,s=np.cos(g),np.sin(g)
 return np.stack((np.stack((c,s),-1),np.stack((-s,c),-1)),axis=1)
d0=src[jj,:2]-src[ii,:2]
basis0=basis(src[:,2]);u0=np.concatenate((basis0[ii],basis0[jj]),axis=1)
scores=np.einsum('ijk,ik->ij',u0,d0);ix=np.argmax(abs(scores),1)
M=np.arange(len(ii))
def rank(i,j):return int(np.nonzero((ii==i)&(jj==j))[0][0])
r1,r2=rank(29,31),rank(27,30)
def fit(ga,gb,mode=3,force=.001,pad=1e-7):
 G=np.zeros(41);G[26:36]=ga;G[36:]=gb
 U=basis(G);R=(abs(np.cos(G))+abs(np.sin(G)))*.5
 idx=ix.copy()
 if mode&1:idx[r1]=1
 if mode&2:idx[r2]=1
 u=np.concatenate((U[ii],U[jj]),axis=1)[M,idx]*np.sign(scores[M,idx])[:,None]
 delta=G[ii]-G[jj]
 b=.5+.5*(abs(np.cos(delta))+abs(np.sin(delta)))
 mask=(abs(scores[M,idx])<2.1)
 I,J=ii[mask],jj[mask];z=np.arange(len(I))[:,None];pq=np.arange(2)
 C=np.zeros((len(I),83)); C[z,2*I[:,None]+pq]=u[mask];C[z,2*J[:,None]+pq]=-u[mask]
 rhs=-b[mask]-pad
 B=np.zeros((82,83));B[:,:82]=np.eye(82);B[:,-1]=-1
 C=np.vstack((C,B));rhs=np.r_[rhs,-np.repeat(R+pad,2)]
 for bit,r in enumerate((r1,r2)):
    i,j=ii[r],jj[r];k=(0 if mode&(1<<bit) else 1);bp=U[i,k]*np.sign(scores[r,k])
    row=np.zeros(83);row[i*2:i*2+2]=-bp;row[j*2:j*2+2]=bp
    C=np.vstack((C,row));rhs=np.r_[rhs,1-force]
 opt={'threads':1,'presolve':False,'dual_feasibility_tolerance':1e-10,'primal_feasibility_tolerance':1e-10}
 bounds=[(x+pad,None) for x in np.repeat(R,2)]+[(0,None)]
 result=linprog(np.r_[np.zeros(82),1],A_ub=C,b_ub=rhs,bounds=bounds,method='highs',options=opt)
 if not result.success:raise RuntimeError(result.message)
 x=np.c_[result.x[:-1].reshape(-1,2),G]
 return result.fun,x
def res(w,a,d):
 c,s=np.cos(a),np.sin(a);k,r=np.cos(d),np.sin(d)
 X=(w-2)*(c+s)-5;Y=(w-4)*s-2
 D=(2*(s-c)+2*s*c-s*s*(w-5))/c
 b=a-d;cb,sb=np.cos(b),np.sin(b)
 return np.array([k*X+r*Y-2,D,(cb+sb)*(w-4)-3-cb*sb-sb])

from fractions import Fraction as F
from ..astra63_cycle41.cycle import to_bern, halves
def certify(wstr='6.95131024807'):
 import sympy as sp
 w=sp.Rational(wstr)
 t,u=sp.symbols('t u')
 C,S,P=1-t*t,2*t,1+t*t
 D,E,Q=1-u*u,2*u,1+u*u
 K,R=C*D+S*E,S*D-C*E
 X=(w-2)*(C+S)-5*P; Y=(w-4)*S-2*P
 G=K*X+R*Y-2*P**2*Q
 D0=2*(S-C)*P+2*S*C-S**2*(w-5)
 Z=2*S-(w-5)*C+P
 polynomials=[G,C*G-K*D0,(D+E)*(w-4)*Q-3*Q**2-D*E-E*Q,K*X+R*Z-2*P**2*Q]
 polys=[sp.Poly(p,t,u).clear_denoms(convert=True)[1] for p in polynomials]
 grids=[to_bern(z,F(1)) for z in polys]
 leaves=[]
 def visit(T,d=0,i=0,j=0):
    assert d<127 and len(leaves)<10000,(d,i,j,len(leaves))
    # If t≥u require 0,1 and 2. If t≤u require 3 and 2.
    if all(max(row)<0 for row in T[2]):
        leaves.append([d,i,j,2,2]);return
    fwd=None if d%2 or j<=i else 4
    rev=None if d%2 or i<=j else 4
    if fwd is None:
        for idx in (0,1):
            if all(max(row)<0 for row in T[idx]):
                fwd=idx;break
    if rev is None and all(max(row)<0 for row in T[3]): rev=3
    if fwd is not None and rev is not None:
        leaves.append([d,i,j,fwd,rev]);return
    for bit,A0 in enumerate(zip(*(halves(v) for v in T))):
        if d%2: visit(A0,d+1,2*i+bit,j)
        else: visit(A0,d+1,i,2*j+bit)
 visit(grids)
 return dict(width=wstr,degrees=[list(map(int,p.degree_list())) for p in polys],
            maxdepth=max(row[0]for row in leaves),leaf_count=len(leaves),leaves=leaves)

# Face requirements for the floor; every link is checked against the actual dual pose.
def check(Q):
    U=basis(Q[:,2]);n,v=U[26];x,y=U[36];ex,ey=U[0]
    guards={}
    length=0.
    for u,chain in [(ey,[0,1,2,40]), (ey,[5,31]), (n,[2,35,34]),
         (v,[8,26,27,30,32,34]), (v,[31,32]), (n,[31,30,22]),
         (ey,[22,21,20,19]), (ex,[22,18,13]), (ey,[9,24,23]),
         (ex,[9,21,17,12]), (ex,[24,20,16,11]),
         (x,[40,39,38,24]),(y,[34,38,36,7]),(n,[34,9])]:
        for i,j in zip(chain,chain[1:]):
            p=Q[j,:2]-Q[i,:2];h=.5*(abs(U[i]@u).sum()+abs(U[j]@u).sum())
            guards[str(i)+'-'+str(j)]=float(u@p-h)
            length=max(length,float(np.linalg.norm(p)))
    assert min(guards.values())>9e-8,guards
    return dict(links=guards,max_length=length)

def main():
    directory=Path(sys.argv[1])if len(sys.argv)>1 else Path(__file__).parent
    z=root(lambda x:res(*x),[6.951,.758,.017])
    assert z.success and np.max(np.abs(z.fun))<1e-9
    wa,ga,delta=z.x;gb=ga-delta
    print('dual bound intersection',repr(wa),np.degrees([ga,gb,delta]))
    certificate=certify()
    assert F(str(L))/F('0.9967')<F(certificate['width'])
    result=dict(board='e6b961a',pins=pins,source_n41=L,threshold=W,score_change=0,
        alpha=ga,beta=gb,nominal_floor_intersection=wa,proof=certificate,arms={})
    for k,name in enumerate(['held','cut29','cut30','dual']):
        width,Q=fit(ga,gb,k)
        dirs=basis(Q[:,2])
        faces=[]
        for bit,r in enumerate([r1,r2]):
            gap=dirs[ii[r]]@(Q[jj[r],:2]-Q[ii[r],:2])*np.sign(scores[r,:2])-1.
            switched=(k>>bit)&1
            assert gap[switched]>9e-8 and gap[1-switched]<-.0009999
            faces.append(gap.tolist())
        gaps=sat_pairs(Q,Q,ii,jj)
        wall=min(verts(Q).min(),width-verts(Q).max())
        assert len(gaps)==820 and min(wall,gaps.min())>9e-8
        debt=(Q[27,:2]-Q[31,:2])@dirs[27,0]-2
        if k==3:
            assert debt<-.27 and width<float(certificate['width'])+.0000008
            result['registered']=check(Q)
        else: assert debt>=0
        data=audit_control(directory/name,Q,width)
        assert data['n']==41 and len(data['routes'])==4 and data['side']>L
        data['sha256']=sha(directory/name/data['file'])
        result['arms'][name]=dict(v20=data,gaps_N_V=faces,B_minus_two=debt,
            max_center_motion=float(np.linalg.norm(Q[:,:2]-A[:,:2],axis=1).max()),
            pairs=len(gaps),minimum_gap=gaps.min(),minimum_wall=wall)
        print(name,width,data['side'],debt,faces)
    (directory/'receipt.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('cpu',process_time()-tick)
    assert process_time()-tick<100
if __name__=='__main__':main()

