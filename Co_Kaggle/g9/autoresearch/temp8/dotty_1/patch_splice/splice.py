"""Finite splice: insert a certified small historical packing, removing only host squares it intersects."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from autoresearch.common.geometry import groups, grid_side, save_candidates
from autoresearch.common.score_official import verify

GUARD=2e-8

def box(p):
    h=(abs(np.cos(p[:,2]))+abs(np.sin(p[:,2])))/2
    return p[:,:2]-h[:,None],p[:,:2]+h[:,None]

def normalize(p):
    lo,hi=box(p)
    q=p.copy()
    q[:,:2]-=lo.min(0)
    return q,hi.max(0)-lo.min(0)

def vectors(a):
    return np.stack((np.cos(a),np.sin(a)),axis=-1)

def hits(a,b):
    # The four signed separation axes are the normals of the two squares.
    d=b[None,:,:2]-a[:,None,:2]
    na=vectors(a[:,2])[:,None,:]
    nb=vectors(b[:,2])[None,:,:]
    dot=(na*nb).sum(-1)
    cross=na[:,:,0]*nb[:,:,1]-na[:,:,1]*nb[:,:,0]
    h=(1+abs(dot)+abs(cross))/2+GUARD
    ma=np.maximum(abs((d*na).sum(-1)),abs(d[:,:,0]*na[:,:,1]-d[:,:,1]*na[:,:,0]))
    mb=np.maximum(abs((d*nb).sum(-1)),abs(d[:,:,0]*nb[:,:,1]-d[:,:,1]*nb[:,:,0]))
    return np.maximum(ma,mb)<h

def proposals(host,patch,wh,lim):
    if (wh>lim).any(): return None
    h0,h1=box(host)
    steps=[np.unique(np.r_[0,np.arange(0,L,.47),L]) for L in lim-wh]
    shifts=np.stack(np.meshgrid(*steps),axis=-1).reshape(-1,2)
    ranking=np.empty(len(shifts),int)
    for i in range(0,len(shifts),128):
        q=shifts[i:i+128,None,:]
        x=(h1[None,:,0]>=q[:,:,0]-GUARD)&(h0[None,:,0]<=q[:,:,0]+wh[0]+GUARD)
        y=(h1[None,:,1]>=q[:,:,1]-GUARD)&(h0[None,:,1]<=q[:,:,1]+wh[1]+GUARD)
        ranking[i:i+128]=(x&y).sum(axis=-1)
    # Restrict work to the least occupied box footprints. Contacts within the
    # footprint are decided by SAT rather than discarding every footprint hit.
    keep=np.argsort(ranking,kind='stable')[:6]
    shifts=shifts[keep]
    shifts=np.unique(np.clip(np.concatenate([shifts+[i,j] for i,j in [(0,0),(.13,0),(0,.13),(-.13,-.13),(.13,.13)]]),0,lim-wh),axis=0)
    best=None
    for s in shifts:
        local=np.all((h1>=s-GUARD)&(h0<=s+wh+GUARD),axis=-1)
        # Exact footprint blocker count can be smaller than the best so far.
        p=patch.copy();p[:,:2]+=s
        gone=np.flatnonzero(local)[hits(host[local],p).any(1)]
        if best is None or len(gone)<best[0]:
            best=(len(gone),s,gone)
    return (best,len(shifts)) if best else None

def serialize(p):
    p=p.copy()
    p[:,:2]*=1+2e-10
    return [[format(x,'.17g') for x in r] for r in p]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    cfg=parser.parse_args()
    source=cfg.source
    out=cfg.output
    out.mkdir(parents=True,exist_ok=True)
    allp=dict(groups(source))
    p={n:normalize(np.array(rows,float)) for n,rows in allp.items()}
    templates={}
    for n in range(5,38):
        if n in p: templates[n]=p[n]
    # Planted regression: removing cells from a 5x5 leaves a corner hole.
    # An offset pair deliberately grazes a square; bounding-box and SAT
    # filtering agree for axis-aligned near-contact, unlike diagonals.
    control=np.array([(i+.5,j+.5,0) for i in range(5) for j in range(5)
                      if not (i<3 and j<3)]+[(.52,2.48,0), (1.57,2.48,0), (2.4,.5,0)],float)
    assert hits(np.array([[.5,.5,0]]),np.array([[1.5001,.5,0]])).item() is False
    assert hits(np.array([[.5,.5,0]]),np.array([[1.4999,.5,0]])).item() is True
    assert not hits(control[:16],control[16:]).any()
    small,wh=templates[5]
    rng=np.random.default_rng(4137)
    a=np.c_[rng.uniform(-1,1,(25,2)),rng.uniform(-np.pi,np.pi,25)]
    b=np.c_[rng.uniform(-1,1,(17,2)),rng.uniform(-np.pi,np.pi,17)]
    cc=np.array([[-.5,-.5],[-.5,.5],[.5,.5],[.5,-.5]])
    def expanded(t):
        c,s=np.cos(t[2]),np.sin(t[2])
        return cc@np.array([[c,s],[-s,c]])+t[:2]
    def overlap(u,v):
        pu,pv=expanded(u),expanded(v)
        ang=np.r_[u[2],u[2]+np.pi/2,v[2],v[2]+np.pi/2]
        eu,ev=pu@vectors(ang).T,pv@vectors(ang).T
        return bool((np.minimum(eu.max(0)-ev.min(0),ev.max(0)-eu.min(0))>-GUARD).all())
    assert np.array_equal(hits(a,b),[[overlap(u,v) for v in b] for u in a])
    best,_=proposals(control,small,wh,np.array([5.0,5.0]))
    assert best[0]<5,best
    control_rows=serialize(np.concatenate((np.delete(control,best[2],axis=0),small+np.r_[best[1],0])))
    cn=len(control_rows)
    control_file=out/'control.csv'
    save_candidates(control_file,{cn:control_rows})
    def route(path):
        replays={"direct":[list(v) for _,v in groups(path)][0]}
        for name,precision in [('default',None),('round_trip','round_trip')]:
            df=pd.read_csv(path,float_precision=precision)
            replays[name]=[[repr(v) for v in r] for r in df[['x','y','angle']].itertuples(index=False,name=None)]
        result={key:verify((len(rows),rows)) for key,rows in replays.items()}
        assert all(v[2] is not None for v in result.values()),result
        return result
    guard=route(control_file)
    assert cn>len(control)
    oriented=[]
    for n,(p0,_) in templates.items():
        for flip in [-1,1]:
            for turn in [0,1,2,3]:
                q=p0.copy()
                q[:,0]*=flip
                q[:,2]*=flip
                for _ in range(turn):
                    q[:,:2]=q[:,[1,0]]
                    q[:,0]*=-1
                q[:,2]+=turn*np.pi/2
                oriented.append((n,normalize(q)))
    ntries=0
    evidence=[]
    offers={}
    for n in sorted(p):
        if n<39 or n>370 or n%3==0: continue
        host,hw=p[n]
        limit=max(hw)+1e-8
        if limit+1e-7>=grid_side(n+1): continue
        best_gain=-100
        for k,(patch,wh) in oriented:
            r=proposals(host,patch,wh,np.array([limit,limit]))
            if r is None: continue
            (gone,s,ix),tries=r;ntries+=tries
            m=n+k-gone
            best_gain=max(best_gain,k-gone)
            if m<=n:continue
            for j in range(n+1,m+1):
                old=min(grid_side(j),max(p[j][1]) if j in p else float('inf'))
                if limit>=old-1e-7 or (j in offers and limit>=offers[j][0]):continue
                q=patch.copy();q[:,:2]+=s
                combined=np.r_[np.delete(host,ix,axis=0),q][:j]
                candidate=serialize(combined);cert=verify((j,candidate))
                if cert[2] is not None and float(cert[2])<old-1e-7:
                    offers[j]=(float(cert[2]),candidate,n,k,gone)
        evidence.append((n,best_gain))
    for n,o in list(offers.items()):
        final=out/f'offer_{n}.csv'
        save_candidates(final,{n:o[1]})
        o[1][:]=[route(final)]
    result=dict(baseline=hashlib.sha256(source.read_bytes()).hexdigest(),control=guard,
                shifts=ntries, template_counts=sorted(templates), symmetry_versions=len(oriented), polygon_pair_crosschecks=425, donor_best_changes=evidence,
                offers={n:[o[0],*o[1:]] for n,o in offers.items()})
    (out/'receipt.json').write_text(json.dumps(result,indent=2)+'\n')
    print(len(evidence),ntries,result['offers'],max(s for _,s in evidence),flush=True)

if __name__=='__main__':main()
