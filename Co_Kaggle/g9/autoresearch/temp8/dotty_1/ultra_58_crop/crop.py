"""Owned-rigid crop; exact translation depth and bounded continuous-angle branch."""
import argparse,collections,hashlib,itertools,json,math,subprocess
from pathlib import Path
import numpy as np
from autoresearch.common.geometry import groups
from ..ultra_318.strike import V20,verts,hv,intra,validate

BASE='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616'
PAD=8e-7
LO=56

def rotate(P,t):
    Q=P.copy();c=np.cos(t);s=np.sin(t)
    Q[:,:2]=P[:,:2]@np.array([[c,s],[-s,c]]);Q[:,2]+=t
    return Q

def control():
    u=np.sqrt(.5);L=7+u
    left=[(.5+i,L-.5-j,0.) for j in range(6) for i in range(6-j)]
    right=[(L-.5-j,.5+i,0.) for j in range(6) for i in range(6-j)]
    corn=[(.5,.5,0.),(L-.5,L-.5,0.)]
    x=3.5+u*np.arange(-3,5)
    P=np.array(left+right+corn+[(a,a,np.pi/4) for a in x])
    P[:,:2]-=P[:,:2].mean(axis=0)
    return rotate(P,np.deg2rad(17.37))

def reconstruct(P,C,L):
    _,n,_,zero,num,x,y,t,*_ = C
    Q=rotate(P,t)
    h=hv(Q)
    q=Q[(x+PAD-1e-10<=Q[:,0]-h)&(x+L-PAD+1e-10>=Q[:,0]+h)&
        (y+PAD-1e-10<=Q[:,1]-h)&(y+L-PAD+1e-10>=Q[:,1]+h)]
    assert len(q)==num,(len(q),num,n,C)
    v=verts(q).reshape(-1,2)
    q[:,:2]-=.5*(v.max(axis=0)+v.min(axis=0))
    q[:,:2]*=1+1.25e-7
    v=verts(q).reshape(-1,2)
    q[:,:2]+=L/2
    assert min(verts(q).ravel())>=0 and max(verts(q).ravel())<=L
    return q

def prep(out,stop):
    file=Path('submissions/submission_13.csv') if Path('submissions/submission_13.csv').exists() else Path('submission_13.csv')
    assert hashlib.sha256(file.read_bytes()).hexdigest()==BASE
    assert hashlib.sha256(Path('autoresearch/common/official_v20.ipynb').read_bytes()).hexdigest()==V20
    D={n:np.asarray(p,float) for n,p in groups(file) if LO<=n<=stop}
    for P in D.values():P[:,:2]-=P[:,:2].mean(axis=0)
    D[-52]=control()
    return D

def run(out):
    S=Path(__file__).with_name('scan.cpp');O=out/'scan'
    D=prep(out,1000);src=out/'poses.dat';dst=out/'depth.dat'
    with src.open('w') as f:
        print(len(D),file=f)
        for k,Q in D.items():
            print(k,len(Q),file=f)
            np.savetxt(f,Q,fmt='%.17g')
    subprocess.run(['g++','-O3','-std=c++17',str(S),'-o',str(O)],check=True)
    with dst.open('w') as f:subprocess.run([str(O),str(src)],stdout=f,check=True)
    R=[]
    for line in dst.read_text().splitlines():
        p=line.split();R.append([int(p[0]),int(p[1]),float(p[2]),int(p[3]),int(p[4])]+
                                 [float(q) for q in p[5:8]]+[int(q) for q in p[8:]])
    output=dict(baseline=BASE,v20=V20,angles_per_donor=90,threshold=LO,records=[])
    for L in (7.99995,7.98):
        rows=[r for r in R if r[2]==L];co=[r for r in rows if r[0]<0][0]
        assert co[4]==52 and co[3]<52
        P=reconstruct(D[-52],co,L)
        w=validate(out,P,len(P),L)
        F=[r for r in rows if r[0]>=56]
        F.sort(key=lambda r:(-r[4],r[0]))
        best=[];vector=[]
        for r in F[:10]:
            Q=reconstruct(D[r[0]],r,L)
            assert intra(Q)>2e-8
            bbox=np.ptp(verts(Q).reshape(-1,2),axis=0)
            vector.append((max(bbox),r,Q))
        max_n=F[0][4]
        avail=[v for v in vector if v[1][4]==max_n]
        _,z,P=min(avail,key=lambda t:t[0])
        ww=validate(out,P,len(P),L)
        output['records'].append(dict(width=L,donors=len(F),n_best=max_n,donor=z[0],
              max_zero=max(r[3] for r in F),angle=float(np.rad2deg(z[7])),
              control_zero=co[3],control=W_format(w),best=W_format(ww),ranked=F[:25],
              closed=sum(r[-2]==0 and r[4]<LO for r in F),
              branches=sum(r[-3] for r in F),tested_fixed=sum(r[-4]+1 for r in F),
              unresolved=sum(r[-2] for r in F),donors_unresolved=[r for r in F if r[-2]],
              improved=sum(r[4]>r[3] for r in F),
              histogram=dict(sorted(collections.Counter(r[4] for r in F).items()))))
    (out/'report.json').write_text(json.dumps(output,indent=2)+'\n')
    print([(w['width'],w['n_best'],w['donor'],w['closed'],w['unresolved']) for w in output['records']],flush=True)

def W_format(a):return a

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('out',type=Path);args=a.parse_args();out=args.out
    out.mkdir(exist_ok=True,parents=True);run(out)

if __name__=='__main__':main()
