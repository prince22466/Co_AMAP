"""Guarded axis-capacity upper around independently mobile multiple-island arrangements."""
import argparse, json, math,itertools
from pathlib import Path
import numpy as np
from .islands import BL,PAD,proposal,island,obstacles,refill,safety
S=Path(__file__).parent
GUARD=3e-8
LOCAL_MAX=(1+math.sqrt(2))/2
def cell_center_possible(M,L,P,F,H):
    lo=np.maximum(M-.5,-L/2+.5)-GUARD
    hi=np.minimum(M+.5,L/2-.5)+GUARD
    # A polygon whose entire original AABB is disjoint from this cell also
    # remains disjoint after erosion. Keep an outward comparison guard.
    d=np.maximum(np.maximum(lo[None,:]-P,P-hi[None,:]),0.)
    nei=np.max(d,axis=1)<LOCAL_MAX+3*GUARD
    if not np.any(nei):return True
    F=F[nei];H=H[nei]
    pos=np.maximum(F,0.);neg=np.minimum(F,0.)
    lower=np.einsum('nki,i->nk',pos,lo)+np.einsum('nki,i->nk',neg,hi)
    upper=np.einsum('nki,i->nk',pos,hi)+np.einsum('nki,i->nk',neg,lo)
    if np.any(np.all(upper<H-2*GUARD,axis=1)):return False
    # Discard obstacles with constant nonconflict in at least one direction.
    can=np.all(lower<H-2*GUARD,axis=1)
    if not np.any(can):return True
    F=F[can];H=H[can];lower=lower[can];upper=upper[can]
    test=np.r_[np.array(list(itertools.product(*zip(lo,hi)))), ((lo+hi)/2)[None,:]]
    if np.any(np.all(np.max(np.einsum('nki,mi->nmk',F,test)-H[:,None,:],axis=2)>=-2*GUARD,axis=0)):return True
    hit=(lower<=H+2*GUARD)&(upper>=H-2*GUARD)
    A=np.r_[BL,F[hit]]
    B=np.r_[hi[0],-lo[0],hi[1],-lo[1],H[hit]]
    i,j=np.triu_indices(len(A),1)
    d=A[i,0]*A[j,1]-A[i,1]*A[j,0]
    good=abs(d)>1e-10
    i,j,d=i[good],j[good],d[good]
    pts=np.c_[(B[i]*A[j,1]-A[i,1]*B[j])/d,(A[i,0]*B[j]-B[i]*A[j,0])/d]
    m=np.all((pts>=lo-2*GUARD)&(pts<=hi+2*GUARD),axis=1)
    pts=pts[m]
    return bool(np.any(np.all(np.max(np.einsum('nki,mi->nmk',F,pts)-H[:,None,:],axis=2)>=-2*GUARD,axis=0)))
def cap(p,L,delta,phase):
    k=math.floor(L);a=np.arange(k)-(k-1)/2.
    M=np.array(list(itertools.product(a,a)))+phase
    F,H=obstacles(p)
    # Erode the true convex configuration obstacle, not the tile count.
    H=H-PAD-delta-4*GUARD
    avail=sum(cell_center_possible(m,L,p[:,:2],F,H) for m in M)
    return int(len(p)+avail),int(avail)
def control(out):
    L=2+1/math.sqrt(2)+2e-6
    p=np.asarray([[0.,0.,np.pi/4]])
    A,B=cap(p,L,0.,(0.,0.))
    assert A==5 and B==4
    a=np.asarray([[0.,0.,0.]])
    F,H=obstacles(a)
    for d in (0.,.20,.40):
        assert not cell_center_possible(np.zeros(2),L,a[:,:2],F,H-PAD-d)
    assert cell_center_possible(np.zeros(2),L,a[:,:2],F,H-PAD-.56)
    axis=refill(p,L,None,0)
    return dict(control5=safety(np.r_[p,axis],out/'upper_control5.csv'),closed_center_cell_test=True)
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--out',required=True)
    a.add_argument('--constructive-receipt',type=Path,default=S/'final'/'compact.json')
    arg=a.parse_args()
    o=Path(arg.out);o.mkdir(parents=True,exist_ok=True)
    L=18.985;k=math.floor(L)
    phase=.43*(1-(L-k))
    R=dict(n=355,L=L,controls=control(o),records=[])
    rr=sorted(json.loads(arg.constructive_receipt.read_text())['records'],key=lambda x:-x['total'])
    top={x['scheme']:0 for x in rr}
    for rec in rr:
        i=rec['trial'];name=rec['scheme']
        D,a,ph,ins=proposal(L,i)
        p=np.vstack([island(d,theta,phase0,.48 if name=='slip' else 0.)[0] for d,theta,phase0 in zip(D,a,ph)])
        assert len(p)==rec['core']
        row=dict(trial=i,scheme=name,core=len(p),track=[])
        for dz in (0.,.06,.12,.19):
            phases=[(0.,0.)]
            if top[name]<3:phases+=[(phase,phase),(-phase,-phase),(phase,-phase),(-phase,phase)]
            out=[cap(p,L,dz,delta) for delta in phases]
            row['track'].append(dict(erosion=dz,upper=min(x[0] for x in out),axis_upper_by_phase=[x[1] for x in out]))
        top[name]+=1
        print(i,name,[r['upper'] for r in row['track']],flush=True)
        R['records'].append(row)
        (o/'receipt.json').write_text(json.dumps(R,indent=2))
if __name__=='__main__':main()
