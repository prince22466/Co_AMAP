"""Generate pairs of closer-than-unit rows with exact longitudinal exclusion."""
import argparse
import json
from pathlib import Path
import numpy as np
from refit import checks
from sliding import PITCH, sliding_lattice

GUARD=3e-8

def spans(L,angle,v):
    c,s=np.cos(angle),np.sin(angle)
    b=(L-c-s)/2-GUARD
    lo=(-b+s*v)/c
    hi=(b+s*v)/c
    if s>1e-14:
        lo=np.maximum(lo,(-b-c*v)/s)
        hi=np.minimum(hi,(b-c*v)/s)
    else:
        hi=np.where(np.abs(v)>b,-np.inf,hi)
    return lo,hi

def count_and_positions(lo,hi,next_start):
    start=np.maximum(lo,next_start)
    ok=start<=hi
    counts=np.zeros(start.shape,dtype=int)
    counts[ok]=1+np.floor((hi[ok]-start[ok])/PITCH).astype(int)
    return start,counts

def paired(L,angle,d,phases,emit=False):
    """Two rows per period; at least one unit between successive pairs."""
    c,s=np.cos(angle),np.sin(angle)
    period=d+PITCH
    lim=int(np.ceil(L/(np.sqrt(2)*period)))+2
    v=(np.arange(-lim,lim+1)[None,:]+np.asarray(phases)[:,None])*period
    w=v+d
    l,h=spans(L,angle,v)
    u,k=spans(L,angle,w)
    # Order the two wall windows by left endpoint. Empty ones are harmless.
    swap=l>u
    lo,hi,row=np.where(swap,u,l),np.where(swap,k,h),np.where(swap,w,v)
    lo2,hi2,row2=np.where(swap,l,u),np.where(swap,h,k),np.where(swap,v,w)
    a,na=count_and_positions(lo,hi,-np.inf)
    b,nb=count_and_positions(lo2,hi2,np.where(na>0,a+PITCH*na,-np.inf))
    if not emit:
        return (na+nb).sum(axis=1)
    assert len(phases)==1
    tiles=[]
    for xx,vv,nn in ((a,row,na),(b,row2,nb)):
        for x,y,n in zip(xx[0],vv[0],nn[0]):
            along=x+PITCH*np.arange(n)
            tiles.extend(zip(L/2+along*c-y*s,L/2+along*s+y*c,np.full(n,angle)))
    return np.array(tiles).reshape(-1,3)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    p=parser.parse_args().out
    # In a 2.25 box, two staggered rows must share the same two legal x slots.
    q=paired(2.25,0.,.55,[0.],True)
    assert len(q)==2 and len(sliding_lattice(2.25,0.,.5))==4
    v=checks(q)
    assert all(t['reason']=='ok' for t in v.values())
    assert paired(3.1,0.,.7,[.33])[0]==len(paired(3.1,0.,.7,[.33],True))
    phases=np.linspace(0,1,128,endpoint=False)
    angles=np.linspace(0,np.pi/4,361)
    offsets=np.linspace(.05,.95,37)
    result=[]
    for L,ref in ((15.96288,236),(15.9828358,236),(17.9844,302)):
        best=(-1,None)
        for t in angles:
            for d in offsets:
                counts=paired(L,t,d,phases)
                i=int(np.argmax(counts))
                if counts[i]>best[0]:
                    best=int(counts[i]),(float(t),float(d),float(phases[i]))
        t,d,phase=best[1]
        q=paired(L,t,d,[phase],True)
        v=checks(q)
        assert len(q)==best[0] and all(x['side'] is not None and float(x['side'])<=L for x in v.values())
        result.append(dict(L=L,interlaced=best[0],straight_bound=ref,
                           angle=t,gap=d,phase=phase,v20=v))
    p.write_text(json.dumps(dict(trials_per_side=len(phases)*len(angles)*len(offsets),result=result),indent=2)+'\n')

if __name__=='__main__':
    main()
