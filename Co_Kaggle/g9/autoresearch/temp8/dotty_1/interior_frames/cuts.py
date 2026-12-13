"""Insert grid-width strips inside a verified small motif, not only outside."""
import argparse,hashlib,itertools,json,math
from pathlib import Path
import numpy as np
from autoresearch.common.geometry import groups,bounds
from ..ultra_slip.islands import refill
from ..contact_branches.branches import serialization
from ..ultra_benchmark.ribbon_growth import center

def overlap(p):
    # Independent separating-axis test with a 3e-9 numerical tolerance.
    xy,theta=p[:,:2],p[:,2]
    u=np.stack((np.cos(theta),np.sin(theta)),axis=-1)
    v=u[:,::-1]*[-1,1]
    d=xy[None]-xy[:,None]
    proj=np.maximum.reduce([abs(np.einsum(spec,d,a)) for spec,a in [('ijk,ik->ij',u),('ijk,ik->ij',v),('ijk,jk->ij',u),('ijk,jk->ij',v)]])
    delta=theta[:,None]-theta[None,:]
    return proj<(1+abs(np.sin(delta))+abs(np.cos(delta)))/2-3e-9
def standard_frame(p,L0,t):
    q=p.copy();q[:,:2]+=L0/2
    dr=2e-8
    out=[[L0+dr+.5+(1+dr)*i,.5+(1+dr)*j,0.]for i in range(t)for j in range(math.floor(L0)+t)]
    out.extend([.5+(1+dr)*j,L0+dr+.5+(1+dr)*i,0.]for i in range(t)for j in range(math.floor(L0)))
    return np.r_[q,np.array(out)]
def candidates(seed,L,dx,dy):
    partitions=list(itertools.product(*[range(len(seed)+1)]*2))
    seq=np.argsort(seed[:,:2],axis=0,kind='stable')
    for ix,iy in partitions:
        p=seed.copy()
        p[:,:2]-=[dx/2,dy/2]
        p[seq[ix:,0],0]+=dx
        p[seq[iy:,1],1]+=dy
        e=(abs(np.cos(p[:,2]))+abs(np.sin(p[:,2])))/2
        if np.max(abs(p[:,:2])+e[:,None])>L/2-5e-9:continue
        if np.triu(overlap(p),1).any():continue
        yield ix,iy,p
def search(seed,L,dx,dy):
    result=[]
    best=(-1,None)
    for i,j,p in candidates(seed,L,dx,dy):
        counts=[]
        for axis in (0,1):
            # Two independent separated-column refills as well as an unconstrained
            # whole-width row bank; original occupancy stays exact geometric.
            k=i if axis==0 else j
            az=np.sort(seed[:,axis])
            dynamic=(az[k-1]+az[k])*.5 if 0<k<len(seed) else 0.
            for split in (None,0.,dynamic):
                q=refill(p,L,split,axis)
                num=len(q)+len(p)
                counts.append(num)
                if num>best[0]:best=(num,(i,j,axis,split,np.r_[p,q]))
        result.append((i,j,counts))
    return result,best

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('seed',type=Path);a.add_argument('out',type=Path);z=a.parse_args()
    o=z.out;o.mkdir(exist_ok=True,parents=True)
    ct,best=search(np.array([[0.,0.,np.pi/4]]),2+math.sqrt(.5)+2e-6,0,0)
    assert best[0]==5
    control=serialization(o/'control.csv',best[1][-1])
    assert all(control.values())
    n,rows=list(groups(z.seed))[0];assert n==18
    seed,L0=center(np.array(rows,float))
    # Keep either all 18 poses or just genuinely tilted poses. S13 poses
    # are not used; the donor comes from a sealed n18 recovery.
    ang=np.abs((seed[:,2]+np.pi/4)%(np.pi/2)-np.pi/4)
    cfg=dict(seed_sha=hashlib.sha256(z.seed.read_bytes()).hexdigest(),target_count=53,working_side=7.840588089976999,control=control,results={})
    framed=standard_frame(seed,L0,3)
    assert len(framed)==51
    cfg['standard_frame']={'count':len(framed),'routes':serialization(o/'standard_51.csv',framed)}
    assert all(cfg['standard_frame']['routes'].values())
    for subset,p in [('all',seed),('tilted',seed[ang>np.pi/180])]:
        for dx,dy in [(3.,3.)]:
            target=cfg['working_side']
            result,best=search(p,target,dx,dy)
            count,b=best
            assert b is not None
            checks=serialization(o/f'{subset}_best.csv',b[-1])
            assert all(v is not None and float(v)<=target+1e-7 for v in checks.values()),checks
            oreg=[x for x in result if x[0] in (0,len(p)) and x[1] in (0,len(p))]
            print(subset,len(result),count,b[:-1],max(max(x[2])for x in oreg),checks,flush=True)
            cfg['results'][subset]=dict(preserved=len(p),rejected=(len(p)+1)**2-len(result),count=count,champion=list(b[:-1]),routes=checks,
                exterior_only=max(max(x[2])for x in oreg),trials=result)
    (o/'receipt.json').write_text(json.dumps(cfg,separators=(',',':'))+'\n')
if __name__=='__main__':main()
