"""Recompute refill min-cut terms with interval projections on the archived cuts."""
from argparse import ArgumentParser
import itertools,json
from pathlib import Path
import numpy as np
from autoresearch.common.geometry import groups,bounds
from autoresearch.common.score_official import file_hash
from autoresearch.common import metric_v20 as v20
from ..n318_campaign.projection import PIN

def audit(groups_,entry,upper=None):
    X,Y=entry['best']['strikes']
    z=entry['best']; R=np.asarray(z['mask_left'],bool); C=np.asarray(z['mask_right'],bool)
    I=v20.mpmath.iv; zero=I.mpf(0); L=I.mpf(str(entry['L'])); half=I.mpf(repr(entry['side']))*.5
    with v20.working_dps(45):
        own=groups_[entry['donor']].copy()
        own[:,:2]+=entry['L']/2
        tiles=[(I.mpf(repr(float(x))),I.mpf(repr(float(y))),I.cos(I.mpf(repr(float(t)))),I.sin(I.mpf(repr(float(t))))) for x,y,t in own]
        assert len(tiles)==entry['retained']
        A,B=([I.mpf(repr(float(x))) for x in q] for q in (X,Y))
        assert all((y-x).b<I.mpf(1) and (y-x).a>zero for q in (A,B) for x,y in zip([zero,*q],[*q,L]))
        def mass(D,axis):
            acc=zero
            for x,y,s,t in tiles:
                v=((s,-t),(t,s)) if axis==0 else ((t,s),(s,-t))
                u=D-(x,y)[axis]
                low=[];high=[]
                for dc,dv in v:
                    p=(-half-dc*u)/dv;q=(half-dc*u)/dv
                    low.append(min(p.b,q.b));high.append(max(p.a,q.a))
                acc+=max(zero,(min(high)-max(low)).a)
            return acc.a
        # The continuous completion was relaxed to at most one label per
        # unoccupied intersection, and separate integer capacities along
        # each line. Evaluate one archived dual cut (no matching solver).
        cap=0
        for axis,ll,mask in ((0,A,~R),(1,B,C)):
            for t,keep in zip(ll,mask):
                if not keep:continue
                q=((L if upper is None else I.mpf(repr(upper)))-mass(t,axis)).b._mpi_[1]
                cap+=v20.mpmath.libmp.to_int(q,'f')
        for q,p in itertools.product(itertools.compress(A,R),itertools.compress(B,~C)):
            for x,y,s,t in tiles:
                dx,dy=q-x,p-y
                if max(abs(dx*s+dy*t).b,abs(-dx*t+dy*s).b)<half.a:
                    break
            else:cap+=1
    assert cap<=z['cap']
    return dict(donor=entry['donor'],L=entry['L'],centre_each=entry['centre_each'],
                interval_cap=entry['retained']+cap,archived_cap=entry['count_upper'])
def main():
    a=ArgumentParser(description=__doc__);a.add_argument("baseline",type=Path);a.add_argument("receipt",type=Path)
    z=a.parse_args(); r=json.loads(z.receipt.read_text())
    assert file_hash(z.baseline)==PIN==r['baseline_sha256']
    D={}
    for n,p in groups(z.baseline):
        if n>183:break
        if n not in (176,180,181,182,183):continue
        P=np.array(p,float);x,y,X,Y=bounds(P);P[:,:2]-=[(x+X)/2,(y+Y)/2]
        t=np.abs((P[:,2]+np.pi/4)%(np.pi/2)-np.pi/4)
        D[n]=P[t>np.deg2rad(.1)]
    out=[audit(D,e,r.get('cap_chord_at')) for e in r['results']]
    print(json.dumps(dict(receipt_sha256=file_hash(z.receipt),audited=out),indent=2))
if __name__=="__main__":main()
