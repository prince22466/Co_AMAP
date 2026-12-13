"""One-angle triplet rows with independent longitudinal phase in every band."""
import argparse
import json
from itertools import product
from pathlib import Path
import numpy as np
from paired_rows import spans, PITCH
from refit import checks

def triplets(L,t,a,b,phases,emit=False):
    """Outer rows may share a slot; middle may use only an otherwise empty slot."""
    assert max(a,b)<1. and a+b>=PITCH
    cs,sn=np.cos(t),np.sin(t)
    period=a+b+PITCH
    reach=int(np.ceil(L/(np.sqrt(2)*period)))+2
    v=period*(np.arange(-reach,reach+1)[None,:]+np.asarray(phases)[:,None])
    v=v[:,:,None]+[0.,a,a+b]
    lo,hi=spans(L,t,v)
    valid=np.isfinite(lo)&np.isfinite(hi)&(lo<=hi)
    clean_lo=np.where(valid,lo,0.)
    clean_hi=np.where(valid,hi,0.)
    events=np.concatenate([np.zeros((*lo.shape[:2],1)),clean_lo%PITCH,clean_hi%PITCH],axis=-1)
    p=events[:,:,:,None]
    low=np.ceil((clean_lo[:,:,None,:]-p)/PITCH-1e-12)
    high=np.floor((clean_hi[:,:,None,:]-p)/PITCH+1e-12)
    high=np.where(valid[:,:,None,:],high,-1.)
    low=np.where(valid[:,:,None,:],low,0.)
    counts=np.maximum(0.,high-low+1.)
    def intersect(cols):
        return np.maximum(0.,high[...,cols].min(axis=-1)-low[...,cols].max(axis=-1)+1.)
    # Include end slots twice when both outer rows are allowed. The middle
    # row can only use its interval minus its intersection with either end.
    score=counts.sum(axis=-1)-intersect([0,1])-intersect([1,2])+intersect([0,1,2])
    if not emit:
        return score.max(axis=-1).sum(axis=-1).astype(int)
    assert len(phases)==1
    best=score[0].argmax(axis=-1)
    poses=[]
    for j,k in enumerate(best):
        for slot in range(int(low[0,j,k].min()),1+int(high[0,j,k].max())):
            allowed=(low[0,j,k]<=slot)&(slot<=high[0,j,k])
            if allowed[0] or allowed[2]:
                allowed[1]=False
            for y in v[0,j][allowed]:
                x=events[0,j,k]+slot*PITCH
                poses.append([L/2+x*cs-y*sn,L/2+x*sn+y*cs,t])
    return np.array(poses).reshape(-1,3)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--focus-318',action='store_true')
    args=parser.parse_args()
    p=args.out
    # At theta=0 and L=2.2, with a centered triplet, the outer rows can
    # each hold two squares and the middle cannot claim their slots again.
    a,b=.53,.56
    phase=-a/(a+b+PITCH)
    q=triplets(2.2,0.,a,b,[phase],True)
    assert len(q)==triplets(2.2,0.,a,b,[phase])[0]==4
    control=checks(q)
    assert all(t['reason']=='ok' for t in control.values())
    offsets=np.linspace(.52,.92,9)
    gaps=[*product(offsets,offsets),(.31,.77),(.77,.31),(.49,.53),(.53,.49)]
    angles=np.linspace(0,np.pi/4,145)
    phases=np.linspace(0,1,48,endpoint=False)
    result=[]
    targets=((17.9844,302),) if args.focus_318 else ((15.96288,236),(15.9828358,236),(17.9844,302))
    if args.focus_318:
        angles=np.deg2rad(np.linspace(2.368,7.129,157))
        phases=np.linspace(0,1,80,endpoint=False)
    for L,ref in targets:
        best=(-1,None)
        for t in angles:
            for a,b in gaps:
                counts=triplets(L,t,a,b,phases)
                i=int(np.argmax(counts))
                if counts[i]>best[0]:
                    best=int(counts[i]),tuple(float(z) for z in (t,a,b,phases[i]))
        (count,(t,a,b,f))=best
        q=triplets(L,t,a,b,[f],True)
        v=checks(q)
        assert len(q)==count and all(x['side'] is not None and float(x['side'])<=L for x in v.values())
        result.append(dict(L=L,interlaced=count,straight_bound=ref,
                           angle=t,gaps=[a,b],transverse_phase=f,v20=v))
    p.write_text(json.dumps(dict(control=control,angle_interval_deg=np.rad2deg(angles[[0,-1]]).tolist(),trials_per_side=len(phases)*len(angles)*len(gaps),
                                result=result),indent=2)+'\n')

if __name__=='__main__':
    main()
