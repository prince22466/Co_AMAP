"""Bounded edge-shift and quarter-turn transfer of the exact two-piece tessellation."""
import argparse,itertools,json,math
from pathlib import Path
import numpy as np
from .cspace import Continuous,couple,one,axis_frame,motif,EPS
from ..ultra_slip.islands import safety,rot
from autoresearch.common.geometry import bounds,side,groups,grid_side
S=Path(__file__).parent
def balanced(L,rows):
    z=[]
    for sx,sy,W in zip((-1,-1,1,1),(-1,1,1,-1),rows):
        p=np.array([(i+.5,j+.5,0.) for j,w in enumerate(W) for i in range(w)])
        if sx>0:p[:,0]=L-p[:,0]
        if sy>0:p[:,1]=L-p[:,1]
        z.extend(p)
    return np.array(z)
def forty(O,d):
    # Analytic diamond cut into unequal 4- and 12-tile shoulders.
    A=np.array([(0.,j,0.) for j in range(4)],float)
    B=np.array([(i,j,0.) for i in range(1,4) for j in range(4)],float)
    A[:,:2]=(A[:,:2]-A[:,:2].mean(axis=0))@rot(np.pi/4-.002)
    B[:,:2]=(B[:,:2]-B[:,:2].mean(axis=0))@rot(np.pi/4+.002)
    A[:,2]=np.pi/4-.002;B[:,2]=np.pi/4+.002
    # Analytic construction seeds only shapes and orientations. All absolute
    # translations must be found by the same joint free-domain solver.
    for L in (6.861,6.900,6.965,7.020):
        F=balanced(L,[[3,2,1]]*4)
        P=O.free_domain(F,A,L,-EPS);Q=O.free_domain(F,B,L,-EPS)
        pair,ct=couple(O,A,B,P,Q,-EPS)
        if pair is not None:
            v=safety(np.r_[F,pair['poses']],d/'control40.csv',L)
            return dict(triangles=[len(P),len(Q)],tested_cells=ct,search=L,verification=v)
    raise RuntimeError('40 two-bearing control failed')
def peg_slide(L,w1,w2,extra,xy):
    p=axis_frame(L,w1,w2,extra)
    a=np.flatnonzero((abs(p[:,0]-.5)<1e-10)&(abs(p[:,1]-L+.5)<1e-10))
    b=np.flatnonzero((abs(p[:,1]-.5)<1e-10)&(abs(p[:,0]-L+.5)<1e-10))
    p[a,0]+=xy[0];p[b,1]+=xy[1]
    return p
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--out',required=True)
    a.add_argument('--baseline',type=Path,default=Path('submissions/submission_13.csv'))
    arg=a.parse_args()
    o=Path(arg.out);o.mkdir(parents=True,exist_ok=True)
    base={n:grid_side(n) for n in range(1,1001)}
    for n,r in groups(arg.baseline):
        base[n]=min(base[n],side(bounds([tuple(map(float,x)) for x in r])))
    O=Continuous()
    try:
        out=dict(positive=forty(O,o),cases=[],offers=[])
        print('40 control',out['positive'],flush=True)
        for n,L,r,kind in (
              (42,6.9997,([4,2,1],[5,4,3,3,1],1,(.11,.16)),'slide'),
              (42,6.9997,([5,2,1],[5,4,3,3,1],0,(.22,.04)),'slide'),
              (42,6.9997,([[3,2,1],[3,2,2],[3,2,1],[3,3]],),'spread'),
              (41,6.9266,([[3,2,1],[3,2,2],[3,2,1],[3,3]],),'spread'),
              (41,6.9997,([4,2,1],[5,4,3,3,1],1,(.11,.16)),'slide')):
            F=peg_slide(L,*r) if kind=='slide' else balanced(L,*r)
            i0,j0=np.triu_indices(len(F),1)
            assert np.min(np.max(abs(F[i0,:2]-F[j0,:2]),axis=1))>=1-1e-10
            rec=one(O,n,L,r,frame_override=F,modes=(0,1))
            R=[]
            for j,(A,B,t,P) in enumerate(rec['witnesses']):
                v=safety(P,o/f'transfer_{n}_{len(out["cases"])}_{j}.csv',L)
                R.append(dict(A=A,B=B,positions=t,verify=v))
                if v['side']<base[n]-1e-8:out['offers'].append(dict(n=n,verified=v,old=base[n]))
            rec['witnesses']=R
            rec['kind']=kind
            out['cases'].append(rec)
            print(n,L,kind,rec['motif_pairs'],rec['relaxed_survivors'],[x['verify']['side'] for x in R],flush=True)
            (o/'receipt.json').write_text(json.dumps(out,indent=2,default=lambda u:u.item()))
    finally:
        O.close()
if __name__=='__main__':main()
