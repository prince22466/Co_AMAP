"""Generate periodic four-pose square motifs; certify neighbors and crop exactly."""
import argparse
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np
from .vacancy_relax import check

PAD = 3e-7
SHIFTS = np.array(list(product(range(-3,4),repeat=2)))
II, JJ, KK = np.indices((4,4,len(SHIFTS))).reshape(3,-1)
MASK = (II != JJ) | np.any(SHIFTS[KK] != 0,axis=1)
II, JJ, KK = II[MASK], JJ[MASK], KK[MASK]
SAT = np.sqrt(2.)

def rot(a):
    c,s = np.cos(a),np.sin(a)
    return np.array([[c,s],[-s,c]])

def phase(arm, trial):
    rng = np.random.default_rng(433012+trial)
    sites = np.array([[0,0],[1,0],[0,1],[1,1.]])
    if trial == 0:
        return sites, 2*np.eye(2), np.zeros(4)
    if trial == 1:
        return sites, 2*np.eye(2), np.full(4,np.pi/6)
    # A full periodic tile basis, not an independently sliding or clipped row.
    overall = rng.beta(.7,1.3)*np.pi/4
    r = rot(overall)
    level = (.02,.08,.19,.32)[trial%4]
    period = (2*np.eye(2) + rng.uniform(-level,level,(2,2)))@r
    if arm == "checkerboard":
        delta = rng.uniform(-.75,.75)*level
        a = np.array([1,-1,-1,1])*delta+overall
        offset = np.array([1,-1,-1,1])[:,None]*rng.uniform(-1,1,2)*level/2
    elif arm == "twisted":
        a = rng.uniform(-1,1,4)*level+overall
        offset = rng.uniform(-1,1,(4,2))*level
    elif arm == "uniform":
        a = np.full(4,overall+rng.uniform(-level,level))
        offset = np.zeros((4,2))
    else:
        raise ValueError(arm)
    return sites@period/2+offset@r,period,a

def inflate(q, A, a):
    """Expand the lattice and internal coordinates until each SAT gap is safe."""
    lower = np.linalg.svd(A,compute_uv=False)[-1]
    diameter = np.linalg.norm(q[:,None]-q[None,:],axis=-1).max()
    # Any omitted shift has Euclidean norm >= 4, so the pair distance
    # already exceeds sqrt(2), and uniform enlargement only increases it.
    if 4*lower-diameter <= SAT+PAD:
        raise ValueError("outside complete neighbor domain")
    d = q[JJ] - q[II] + SHIFTS[KK]@A
    u = np.column_stack((np.cos(a),np.sin(a)))
    v = np.column_stack((-u[:,1],u[:,0]))
    axes = np.stack((u[II], v[II], u[JJ], v[JJ]), axis=1)
    sep = np.max(abs(np.einsum("nk,nak->na",d,axes)),axis=1)
    delta = a[JJ]-a[II]
    support = (1+abs(np.cos(delta))+abs(np.sin(delta)))/2
    scale = max(1.,np.max((support+PAD)/sep))
    return q*scale,A*scale,a,scale

def crop(q,A,a,L):
    """A crop translated into a period cell maximizes depth of rectangles.

    Each square permits closed intervals for lower left box x and y. For
    any x, the best y is the maximum interval depth. Both can be tested
    exactly over events including starts and the domain's left endpoints.
    """
    corners=np.array([[0.,0.], A[0],A[1],A[0]+A[1]])
    bl=corners.min(axis=0)
    tr=corners.max(axis=0)
    # Every window translation modulo the lattice belongs to its period
    # cell; using the containing rectangle may repeat translations, safely.
    lo,hi=bl,tr+L
    window=np.array([[lo[0],lo[1]],[lo[0],hi[1]],[hi[0],lo[1]],[hi[0],hi[1]]])
    ij=(window[:,None,:]-q[None,:,:])@np.linalg.inv(A)
    imin=np.floor(ij.min(axis=(0,1))).astype(int)
    imax=np.ceil(ij.max(axis=(0,1))).astype(int)
    blocks=np.array(list(product(*(range(l,h+1) for l,h in zip(imin,imax)))))@A
    centers=(blocks[:,None,:]+q[None,:,:]).reshape(-1,2)
    angle=np.tile(a,len(blocks))
    half=.5*(abs(np.cos(angle))+abs(np.sin(angle)))
    start=np.maximum(centers+(half+PAD-L)[:,None],bl)
    end=np.minimum(centers-(half+PAD)[:,None],tr)
    valid=np.all(start<=end,axis=1)
    start,end,centers,angle=(z[valid] for z in (start,end,centers,angle))
    best=0
    chosen=np.empty((0,3))
    for x in np.unique(start[:,0]):
        inside=(start[:,0]<=x)&(x<=end[:,0])
        begins=start[inside,1]
        ends=end[inside,1]
        if len(begins)<=best:
            continue
        begins=begins.copy()
        begins.sort()
        depth=np.arange(1,len(begins)+1)-np.searchsorted(np.sort(ends),begins,side="left")
        j=np.argmax(depth)
        if depth[j]>best:
            best=int(depth[j])
            y=begins[j]
            mask=inside&(start[:,1]<=y)&(y<=end[:,1])
            chosen=np.column_stack((centers[mask]-[x,y],angle[mask]))
            assert len(chosen)==best
    return chosen

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline",type=Path)
    p.add_argument("receipt",type=Path)
    p.add_argument("--trials",type=int,default=801)
    args=p.parse_args()
    control={}
    for trial,L,m in ((0,9.00001,81),(1,4.0981,9)):
        q,A,a,_=inflate(*phase("uniform",trial))
        poses=crop(q,A,a,L)
        assert len(poses)==m,(trial,L,len(poses))
        _,side=check(poses)
        assert side is not None and side<L
        control[str(trial)]={"count":m,"verified_side":side,"box":L}
    result={"baseline_sha256":hashlib.sha256(args.baseline.read_bytes()).hexdigest(),"controls":control,"arms":{}}
    for arm in ("uniform","checkerboard","twisted"):
        stats={str(n):{"hist":{},"best_count":0} for n in (58,75,94)}
        for trial in range(1,args.trials+1):
            q,A,a,scale=inflate(*phase(arm,trial))
            for n,L in ((58,7.98),(75,8.962),(94,9.98)):
                poses=crop(q,A,a,L)
                m=len(poses)
                row=stats[str(n)]
                row["hist"][str(m)]=row["hist"].get(str(m),0)+1
                if m<=row["best_count"]:
                    continue
                _,side=check(poses)
                assert side is not None and side<L,(arm,trial,n,m,side)
                row.update(best_count=m,trial=trial,clearance_scale=scale,verified_side=side,box=L)
                if m>=n:
                    row["candidate"]=poses[:n].tolist()
        result["arms"][arm]=stats
        print(arm,[(n,r["best_count"],r.get("trial")) for n,r in stats.items()],flush=True)
    args.receipt.write_text(json.dumps(result,indent=2)+"\n")

if __name__=="__main__":
    main()
