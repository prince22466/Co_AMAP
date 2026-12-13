"""Numerical joint-phase necessary screen; never certifies a feasible packing.

From g9: python -m autoresearch.temp8.dotty_1.phase_gate submissions/submission_13.csv phase_receipt.json
For each axis and spacing h, exactly k lines hit the container for shift
L-k*h < phi < h (or 0 < phi < h if L=k*h); otherwise skip.
Section length of a tile at offset d from its center is a trapezoid:
min(1/c, max(0, ((c+s)/2-|d|)/(c*s))). For s=0 it is a
boxcar. Sum the actual phases for all tiles and compare to k*L.
On each interval between corner events the sum is linear. Evaluate the
events and nearby one-sided values numerically, not by interval arithmetic.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from autoresearch.common.geometry import bounds, groups
from autoresearch.common.score_official import verify_groups
from .bearing_budget import CORNERS, polygon_length

def profile(x, center, c, s, h):
    d = (x[:, None] - center[None, :] + h / 2) % h - h / 2
    a = (c + s) / 2
    ans = np.zeros_like(d)
    denom = np.maximum(c*s, 1e-30)
    for i in (-1, 0, 1):
        dist = abs(d + i*h)
        ans += np.where(s < 1e-12, dist < .5,
                        np.clip((a-dist)/denom, 0, 1/c))
    return ans

def check(p,L,h):
    k = int(np.floor((L+1e-12)/h))
    low = max(0.,L-k*h)
    if h < .51 or h-low < 1e-9 or k<1:
        return None
    t = abs((p[:,2] + np.pi/4) % (np.pi/2)-np.pi/4)
    c,s = np.cos(t),np.sin(t)
    offsets = np.array([-.5*(c+s),-.5*(c-s),.5*(c-s),.5*(c+s)])
    # Individual minima over all phases give a clean marginal comparison.
    f = np.concatenate((offsets, offsets-2e-10, offsets+2e-10))
    # Vectorized, matching each tile only to its own events.
    d = (f+h/2)%h-h/2
    a=(c+s)/2
    lens=sum(np.where(s<1e-12, abs(d+j*h)<.5,
                np.clip((a-abs(d+j*h))/np.maximum(c*s,1e-30),0,1/c))
              for j in (-1,0,1))
    # Axis-aligned ties are handled analytically (min=floor(1/h)).
    individual=np.where(s<1e-12,np.floor(1/h+1e-12),np.min(lens,axis=0)).sum()
    mx=[]
    for xy in (0,1):
        fxy=(offsets + p[:,xy])%h
        ev=np.r_[fxy.ravel(),(fxy-2e-10).ravel(),(fxy+2e-10).ravel(),
                 low+2e-10,h-2e-10]
        # Avoid ambiguous values exactly at an axis-aligned endpoint.
        if (s<1e-12).any():
            ev=np.r_[(fxy-2e-10).ravel(),(fxy+2e-10).ravel(),low+2e-10,h-2e-10]
        ev=np.unique(ev[(low<ev)&(ev<h)])
        mx.append(max(profile(x,p[:,xy],c,s,h).sum(axis=1).max() for x in np.array_split(ev,1+len(ev)//192)))
    return float(individual-k*L),float(max(mx)-k*L)

def sweep(p,L):
    k=int(L+1e-10)
    r=[check(p,L,h) for h in (1.,L/(k+1)+1e-5) if h>=.51]
    r=[x for x in r if x is not None]
    return np.max(r,axis=0) if r else np.array([-np.inf,-np.inf])

def reference_error():
    rng=np.random.default_rng(814730)
    err=0.
    for _ in range(500):
        t=rng.uniform(.001,np.pi/4)
        c,s=np.cos(t),np.sin(t)
        x,h=rng.uniform(-.5,.5),rng.uniform(.52,1.08)
        poly=CORNERS@np.array([[c,s],[-s,c]])
        polygon=sum(polygon_length(poly,x+j*h) for j in range(-3,4))
        formula=profile(np.array([x]),np.array([0.]),np.array([c]),np.array([s]),h)[0,0]
        err=max(err,abs(polygon-formula))
    assert err<1e-10,err
    return err

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("baseline",type=Path); a.add_argument("receipt",type=Path)
    p=a.parse_args()
    shifts=(0.,.0001,.001,.005)
    stats={str(q):{"marginal_flags":0,"joint_flags":0,"joint_only_flags":0,"max_joint":0.,"joint_only_examples":[]} for q in shifts}
    grid=np.array([[x,y,0.] for x in (.5,1.5) for y in (.5,1.5)])
    assert sweep(grid,2.)[1] < 2e-6
    # Positive rejection control: move the left column on top of the right.
    # Marginal angle-only bound is unchanged; too many coincident sections are
    # now forced on one admissible phase when h is near 2/3.
    witness=np.array([[.5,.5,0.],[.5,1.5,0.],[1.5,.5,0.],[1.5,1.5,0.]])
    witness[:,0]=.5
    assert check(witness,2.,.65)[1] > .1
    count=0
    mutated=[]
    for n,r in groups(p.baseline):
        # Stratified subset to keep the numerical experiment bounded.
        if n>100 and n%11: continue
        pose=np.array(r,float)
        x0,y0,x1,y1=bounds(pose)
        L=max(x1-x0,y1-y0)
        if L<2: continue
        pose[:,:2]-=[x0,y0]
        count+=1
        for frac in shifts:
            q=pose.copy()
            fac=1-frac
            q[:,:2]*=fac
            half=(abs(np.cos(q[:,2]))+abs(np.sin(q[:,2])))/2
            q[:,:2]=np.clip(q[:,:2],half[:,None],L*fac-half[:,None])
            m,j=sweep(q,L*fac)
            if frac==.0001:
                mutated.append((n,[[format(x,'.17g') for x in row] for row in q]))
            d=stats[str(frac)]
            d["max_joint"]=max(d["max_joint"],j)
            d["marginal_flags"]+=int(m>2e-6)
            d["joint_flags"]+=int(j>2e-6)
            d["joint_only_flags"]+=int(j>2e-6 and m<=2e-6)
            if j>2e-6 and m<=2e-6 and len(d["joint_only_examples"])<5:
                d["joint_only_examples"].append([n,float(m),float(j)])
    assert stats['0.0']['joint_flags']==0, stats['0.0']
    exact=verify_groups(mutated,4)
    d={"polygon_oracle_max_error_at_500_seeded_profiles":reference_error(),
       "v20_rejections_at_0.0001_shrink":sum(v[2] is None for v in exact),
       "baseline_sha256":hashlib.sha256(p.baseline.read_bytes()).hexdigest(),
       "cases":count,"test":"center contraction with wall clipping; no solve; numerical screen", "shrink_fraction":stats}
    p.receipt.write_text(json.dumps(d,indent=2)+"\n")
    print(json.dumps(d,indent=2))
if __name__=="__main__":
    main()
