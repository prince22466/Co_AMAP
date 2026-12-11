"""Conservative dense angle coverage for right-angled envelopes of rigid S13 modules.

A rational inset corner is certified against interval sin/cos. For t in [0,1],
u(t)=((1-t²)/(1+t²),2t/(1+t²)) parameterizes 0..90 degrees; all other
envelope angle classes are covered by swapping axes. The orientation
angle is monotone. Use each endpoint's maximizing vector as a witness
through the whole cell. Its 1D projection between two rays is at least
the lesser endpoint projection if both are positive (cosine concavity).
Take the best of these two conservative bounds on each span in each cell.
Spin angles and unsigned bounding boxes use only integer arithmetic. The hull routine
only selects points from the bank: omissions can weaken, never invalidate,
the lower spans. Borrow the rectangular-chain area upper bound.
"""
from argparse import ArgumentParser
import csv
from decimal import Decimal
import hashlib,json
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from autoresearch.common.geometry import groups
from autoresearch.common import metric_v20 as v20
from .projection import PIN as BASELINE_PIN
from .opaque_modules import PIN
from .opaque_rectangles import solve

P=10**8
S=(100,1000)

def inset_points(rows):
    I=v20.mpmath.iv
    with v20.working_dps(55):
        half=I.mpf('0.49999996')
        out=[]
        for x,y,a in rows:
            x,y,a=map(I.mpf,(x,y,a))
            c=I.cos(a)*half;s=I.sin(a)*half
            for z1,z2 in ((c-s,s+c),(-c-s,c-s),(-c+s,-s-c),(c+s,s-c)):
                k=[]
                for pt in (x+z1,y+z2):
                    q=P*pt
                    a0,b0=q._mpi_
                    left=v20.mpmath.libmp.to_int(a0,'f')
                    right=v20.mpmath.libmp.to_int(b0,'f')
                    assert right-left<=1
                    # Floor the interval lower endpoint: distance < 2/P in
                    # each coordinate, Euclidean < 3/P, below the inset 4/P.
                    k.append(left)
                out.append(k)
    a=np.asarray(out,dtype=np.int64)
    a-=np.min(a,axis=0)
    return a[ConvexHull(a.astype(float)).vertices]

def angular_rects(q,den):
    X,Y=q.T
    k=np.arange(den+1,dtype=np.int64)
    u=den**2-k*k;v=2*den*k;d=den**2+k*k
    assert int(np.max(q))*4*den**2*max(S)<2**63
    def cell_floor(A,B,s):
        pr=A[:,None]*u+B[:,None]*v
        imax=pr.argmax(axis=0);imin=pr.argmin(axis=0)
        Ax=A[imax]-A[imin];Bx=B[imax]-B[imin]
        real=(Ax*u+Bx*v)*s//(P*d)
        left_at_right=(Ax[:-1]*u[1:]+Bx[:-1]*v[1:])*s//(P*d[1:])
        right_at_left=(Ax[1:]*u[:-1]+Bx[1:]*v[:-1])*s//(P*d[:-1])
        out=np.maximum(np.minimum(real[:-1],left_at_right),np.minimum(real[1:],right_at_left))
        assert np.min(out)>0
        return out
    return {s:np.unique(np.c_[cell_floor(X,Y,s),cell_floor(Y,-X,s)],axis=0).tolist() for s in S}

def main():
    a=ArgumentParser(description=__doc__);a.add_argument('coordinates',type=Path);a.add_argument('lengths',type=Path)
    a.add_argument('--den',type=int,default=768)
    z=a.parse_args()
    assert hashlib.sha256(z.coordinates.read_bytes()).hexdigest()==BASELINE_PIN
    assert hashlib.sha256(z.lengths.read_bytes()).hexdigest()==PIN
    out={s:[] for s in S}
    with z.lengths.open() as f:
        accepted={int(r['n']) for r in csv.DictReader(f) if Decimal(r['L'])>0}
    for n,rows in groups(z.coordinates):
        if n>323:break
        if n not in accepted:continue
        for s,dims in angular_rects(inset_points(rows),z.den).items():
            out[s].extend((n,x,y) for x,y in dims)
    print(json.dumps(dict(baseline_sha256=BASELINE_PIN,sides_sha256=PIN,angular_den=z.den,results=[
        solve(out[s],w,s,strict) for w,strict in ((Decimal(18),True),(Decimal('17.9844'),False)) for s in S]),indent=2))
if __name__=='__main__':main()
