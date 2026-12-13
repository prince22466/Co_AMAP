import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from time import process_time
tick=process_time()
import numpy as np,csv,json,sys,hashlib
from pathlib import Path
from ..ultra_318.strike import verts,sat_pairs,V20,hv
from ..ultra_58_phasehub.core import audit_control
from scipy.spatial import cKDTree
W=8.822194655729746
L=8.827194655729746
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
pins={'submission_13.csv':'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',
      'autoresearch/common/official_v20.ipynb':V20}
source_csv=next(p for p in (Path("submission_13.csv"),Path("submissions/submission_13.csv")) if p.is_file())
assert all(sha(source_csv if k=="submission_13.csv" else k)==v for k,v in pins.items())

A=np.array([[float(r[k])for k in('x','y','angle')] for r in csv.DictReader(open(source_csv)) if r['n']=='86'])
assert len(A)==86
C=8.820535407497
A[:,:2]+=[5.840267703748375,3.6402677037483735]
V=verts(A);ids=np.flatnonzero((V.min((1,2))>=-1e-10)&(V[:,:,0].max(1)<=C-1+1e-10)&(V[:,:,1].max(1)<=C+1e-10))
assert len(ids)==60
tag=list(map(int,ids))+list(range(86,94))
H=np.vstack([A[ids],[[C-.5,t+.5,0]for t in range(8)]])
H[:,2]=(H[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
def guarded(P):return np.c_[P[:,:2]*(1+5e-7)+1.e-6,P[:,2]]
P=guarded(H)
np.set_printoptions(precision=6,suppress=True,linewidth=150)

def verify(path,X):
    u,v=np.triu_indices(68,1)
    g=sat_pairs(X,X,u,v);corners=verts(X)
    assert len(X)==68 and g.min()>1.5e-7 and corners.min()>1.5e-7 and corners.max()<W-1.5e-7
    r=audit_control(path,X,W)
    assert r['n']==68 and len(r['routes'])==4 and r['side']<W
    return dict(pairs=len(u),min_clearance=g.min(),min_wall=min(corners.min(),W-corners.max()),v20=r,pose_sha256=sha(path/r['file']))
def freeze(out):
    out.mkdir(exist_ok=True,parents=True)
    fixed=verify(out/'held',P)
    i,j=np.triu_indices(68,1)
    report=dict(pins=pins,translation=[5.840267703748375,3.6402677037483735],crop_width=C,
                retained=tag[:60],append=tag[60:],dilation=1.0000005,shift=1e-6,
                min_before=sat_pairs(H,H,i,j).min(),tilted=int((abs(H[:,2])>.01).sum()),held=fixed)
    assert report['tilted']==19
    path=out/'first.json'
    path.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    print(sha(path),fixed['v20']['side'],fixed['min_clearance'],fixed['min_wall'])
    return sha(path)
if __name__=='__main__':freeze(Path(sys.argv[1])if len(sys.argv)>1 else Path(__file__).parent)

