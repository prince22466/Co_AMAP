import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from time import process_time
tick=process_time()
import numpy as np,csv,json,sys,hashlib
from pathlib import Path
from ..ultra_318.strike import verts,sat_pairs,V20,hv
from ..ultra_58_phasehub.core import audit_control
from collections import Counter
W=8.822194655729746
L=8.827194655729746
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
pins={'submission_13.csv':'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',
      'autoresearch/common/official_v20.ipynb':V20}
source_csv=next(p for p in (Path("submission_13.csv"),Path("submissions/submission_13.csv")) if p.is_file())
assert all(sha(source_csv if k=="submission_13.csv" else k)==v for k,v in pins.items())

import subprocess,tempfile
base=Path(__file__).parent
def replay(out):
    out.mkdir(exist_ok=True,parents=True)
    master={'PREREGISTER.md':'dcda91c5c9be43c41746f8a4ec412e96dc479600011d4cc21dbe386fed33f879',
            'beam.cpp':'1f8de202cb066e3ba20765e31e807a35c45b5296d9608e65c680225b565b0931'}
    assert all(sha(base/f)==v for f,v in master.items())
    with tempfile.TemporaryDirectory(dir=out)as tmp:
        binary=Path(tmp)/'beam'
        subprocess.run(['g++','-std=c++17','-O3','-ffp-contract=off',str(base/'beam.cpp'),'-o',str(binary)],check=True)
        for i,k in enumerate(['straight','stagger']):
            with open(out/(k+'.log'),'wb')as f:
                subprocess.run([str(binary),str(i)],stdout=f,check=True)
def arm(out,name,rows):
    log=out/(name+'.log')
    lines=log.read_text().splitlines()
    assert 'timeout'not in lines
    R=np.array([[float(v)for v in s.split()[1:]]for s in lines if s.startswith('seat ')])
    stages=[[int(v)for v in s.split()[1:]]for s in lines if s.startswith('step ')]
    assert len(R)==44+len(stages) and np.all(abs(R[44:,2])>.4)
    h=8.822188
    bank=[]
    for j,c in enumerate(rows):
        for i in range(c):bank.extend([(i+.5,h-.5-j,0.),(h-.5-i,j+.5,0.)])
    bank.extend([(.5,.5,0.),(h-.5,h-.5,0.)])
    assert len(bank)==44 and np.max(abs(np.asarray(bank)-R[:44]))<1e-12
    assert min(np.diff(R[44:,:2].sum(1)))>-2e-9
    P=R.copy();P[:,:2]=P[:,:2]*(1+3e-7)+1.e-6
    i,j=np.triu_indices(len(P),1)
    g=sat_pairs(P,P,i,j);V=verts(P)
    assert g.min()>2.e-7 and V.min()>5e-7 and V.max()<W-5e-7
    path=out/name
    v=audit_control(path,P,W)
    assert len(v['routes'])==4 and v['n']==len(P)and v['side']<W
    labels=R[44:,:2].sum(1)/(2*h)
    bins=np.histogram(labels,bins=[0.,1/3,2/3,1.])[0].tolist()
    angles=dict(Counter(f"{a:.5f}"for a in np.rad2deg(P[44:,2])))
    print(name,len(P),v['side'],bins,len(i),g.min(),angles)
    return dict(v20=v,tilted=len(P)-44,axis=44,counts_by_diagonal_third=bins,
                bearings=angles,pairs=len(i),gap=g.min(),wall=min(V.min(),W-V.max()),
                seats_generated=sum(k[1] for k in stages),frontier_records=stages,
                seat_file=sha(path/v['file']),raw_sha=sha(log))
def main(out):
    if out.resolve()!=base.resolve():replay(out)
    result=dict(pins=pins,protocol=sha(base/'PREREGISTER.md'),generator=sha(base/'beam.cpp'),
                owned_reference=L,material=W,straight=arm(out,'straight',[6,5,4,3,2,1]),
                stagger=arm(out,'stagger',[7,6,5,2,1,0]))
    dest=out/'receipt.json'
    dest.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
    print(sha(dest),'Python CPU',process_time()-tick)
if __name__=='__main__':main(Path(sys.argv[1])if len(sys.argv)>1 else base)

