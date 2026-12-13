"""Two-facing mixed shell transfer; no coordinate search and no score proposal."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from time import process_time
tick=process_time()
import numpy as np,csv,json,sys,hashlib
from pathlib import Path
from ..ultra_318.strike import verts,sat_pairs,V20
from ..ultra_58_phasehub.core import audit_control
W=15.7731745930520376
L=15.7781745930520376
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
pins={'submission_13.csv':'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',
      'autoresearch/common/official_v20.ipynb':V20}
source_csv=next(p for p in (Path("submission_13.csv"),Path("submissions/submission_13.csv")) if p.is_file())
assert all(sha(source_csv if k=="submission_13.csv" else k)==v for k,v in pins.items())
def donor(n):
    assert n in (233,)
    q=np.array([[float(r[k])for k in('x','y','angle')] for r in csv.DictReader(open(source_csv)) if r['n']==str(n)])
    q[:,:2]-=verts(q).min((0,1))
    q[:,2]=(q[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
    return q
np.set_printoptions(precision=6,suppress=True,linewidth=150)
q=donor(233)
a=q[:,:2]-L/2
D=np.sqrt(.5)
R=D*np.array([[1.,-1.],[1.,1.]])
uv=a@R
core=abs(q[:,2])>.01

# Confirm that the owned source has exactly this canonical register.
assert np.ptp(verts(q).reshape(-1,2),axis=0).max()<=L+1e-10
assert core.sum()==121 and len(q)==233
assert np.max(abs(uv[core]-np.round(uv[core])))<1e-10
assert set(map(tuple,np.rint(uv[core]).astype(int)))=={(i,j)for i in range(-5,6)for j in range(-5,6)}
assert np.allclose(abs(q[core,2]),np.pi/4,atol=1e-10)
assert np.allclose(abs(q[~core,2]),0,atol=1e-10)
axial=np.rint((np.minimum(q[~core,:2],L-q[~core,:2])-.5)).astype(int)
assert sorted(map(tuple,axial))==sorted([(i,j)for i in range(7)for j in range(7-i)]*4)
assert np.max(abs(np.minimum(q[~core,:2],L-q[~core,:2])-.5-axial))<1e-10
C=15.773168; s=.004
M=C*D
A=(C-6)*D
def base():
    grain=np.array([[i+s,j+s,0.]for i in range(-5,5)for j in range(-5,5)]+[[5+s,5+s,0.]])
    bank=np.array([[t,z*(C-n)*D,np.pi/4]for z in (-1,1)for n in range(1,7+int(z<0))
            for t in (np.arange(n)*2+1-n)*D])
    return np.vstack((grain,bank,bank[:,[1,0,2]]))
H=base()
def world(Y):
    return np.c_[Y[:,:2]@R.T+C/2,(Y[:,2]+np.pi/2)%(np.pi/2)-np.pi/4]
def arm(aa,bb,dx=None):
    a,b=np.arctan(aa),np.arctan(bb)
    up=np.c_[np.arange(-3,4)*2*D,A-np.cos(b),b]
    low=np.c_[[s-5,*((np.arange(-3,3)*2+1)*D)],4.5+s+.5*(np.cos(a)+abs(np.sin(a))),a]
    if dx is not None: low[:,0]+=dx
    Q=np.r_[up,low]
    return np.r_[H,Q,Q[:,[1,0,2]]*np.array([1.,1.,-1.])]
def backed(U,L,direction):
    # Return signed offset from upper U needed to separate lower L
    # by the first of four SAT projection axes with nonnegative t component.
    du=U[2]-L[2]
    reach=.5*(1+abs(np.sin(du))+abs(np.cos(du)))
    v=L[1]-U[1]
    result=[]
    for a in (L[2],U[2]):
        for phi in (a,a+np.pi/2):
            c,b=np.cos(phi),np.sin(phi)
            if abs(c)<1e-10:continue
            k=direction*np.sign(c)
            result.append((reach-k*b*v)/abs(c))
    return U[0]+direction*min(result)
def build(mixed=True):
    aa,bb=([0,.25,-.25,.5,-.5,.75,-.75],[1,.75,1,1,1,.75,1])if mixed else([0]*7,[1]*7)
    Y=arm(aa,bb)
    top=Y[199:206];lo=Y[206:213]
    if mixed:
        dx=np.zeros(7)
        for k in range(1,7):
            a=backed(top[k-1],lo[k],1);b=backed(top[k],lo[k],-1)
            assert a<b
            dx[k]=max(a,backed(lo[k-1],lo[k],1)+dx[k-1])-lo[k,0]
            assert lo[k,0]+dx[k]<=b
        Y=arm(aa,bb,dx)
    return Y
def pads(X):return np.c_[X[:,:2]*(1+2.5e-7)+1.e-6,X[:,2]]
def chart(Y):
    # Test the explicit register chart in rank.py on the actual padded poses.
    X=pads(world(Y));UV=(X[:,:2]-W/2)@R
    assert np.max(abs(UV[100]-np.array([5+s,5+s])))<2e-6
    slacks=[]
    for i,swapped in [(199,False),(213,True)]:
        Q=UV[[100,*range(i,i+14)]]
        th=abs(Y[[100,*range(i,i+14)],2])
        t,v=Q.T[::-1]if swapped else Q.T
        k=np.rint(t/(2*D)).astype(int)
        d=abs(t-k*2*D)
        low=v<5.69
        assert low.sum()==8 and low[0] and set(k[~low])==set(range(-3,4))
        slacks.extend([min(5.3-abs(t)),min(v[low]-4.503-.5*(np.cos(th[low])+np.sin(th[low]))),
              min(.34-d[~low]),min(6.9145-v[~low]-np.cos(th[~low])-d[~low])])
    assert min(slacks)>1e-6
    return min(slacks)
def inspect(out,Y):
    Z=world(Y);X=pads(Z)
    i,j=np.triu_indices(len(Z),1)
    raw=sat_pairs(Z,Z,i,j);rwall=verts(Z)
    assert raw.min()>-1e-10 and rwall.min()>-1e-10 and rwall.max()<C+1e-10
    gaps=sat_pairs(X,X,i,j);corners=verts(X)
    assert gaps.min()>2e-7 and corners.min()>2e-7 and corners.max()<W-2e-7
    z=audit_control(out,X,W)
    assert z['n']==227 and len(z['routes'])==4 and z['side']<W
    hit=np.flatnonzero((raw<1e-8)&(j>=199)&(j<213)&(i>=199))
    return dict(register_slack=chart(Y),pairs=len(i),raw_min=raw.min(),min_clearance=gaps.min(),min_wall=min(corners.min(),W-corners.max()),
        n=len(X),tilted=int(np.sum(abs(X[:,2])>.01)),axis=int(np.sum(abs(X[:,2])<.01)),
        diagonal=int(np.sum(abs(abs(X[:,2])-np.pi/4)<.01)),fixed=len(H),north=Y[199:213].tolist(),
        unpadded_contact_pairs_first_sector=np.c_[i[hit],j[hit]].tolist(),v20=z,pose_sha256=sha(out/z['file']))
def main(out):
    out.mkdir(exist_ok=True,parents=True)
    data=dict(pins=pins,reference=L,material=W,nominal=C,dilation=1.00000025,
              shift=1e-6,diagonal_shift=s,anchor=(5+s,5+s),requested=233,remaining=34)
    held=build(False);mixed=build(True)
    assert np.array_equal(held[:199],mixed[:199])
    changes=np.linalg.norm(held-mixed,axis=1)>1.e-8
    for name,Y in [('phase',held),('coupled',mixed)]:
        data[name]=inspect(out/name,Y)
        print(name,data[name]['n'],data[name]['v20']['side'],data[name]['min_clearance'],
            data[name]['min_wall'],data[name]['unpadded_contact_pairs_first_sector'])
    data.update(changed=np.flatnonzero(changes).tolist(),moved=int(np.sum(changes)),
        max_tangential_change=np.max(abs(held[199:213,0]-mixed[199:213,0])))
    path=out/'receipt.json'
    path.write_text(json.dumps(data,sort_keys=True,indent=2)+'\n')
    print(sha(path),'CPU',process_time()-tick)
if __name__=='__main__':main(Path(sys.argv[1])if len(sys.argv)>1 else Path(__file__).parent)

