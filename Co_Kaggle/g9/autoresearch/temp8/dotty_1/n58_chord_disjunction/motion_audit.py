"""Variable-bearing central chord obstruction for the exact owned n56 starts."""
import argparse, csv, hashlib, json, math
from pathlib import Path
import numpy as np
from autoresearch.temp8.dotty_1.n58_chord_disjunction.cuts import SEEDS,inp,raw_cuts,angle_pivot
from autoresearch.temp8.dotty_1.n115_material_transport.transport import wrap
DELTAS=(0.,.01,.025,.05,.10,.176,.25,.35)
OUTWARD_GUARD=5e-10
C=np.array([[-.5,-.5],[.5,-.5],[.5,.5],[-.5,.5]])
def clipped_chord(x,a,t):
    c,s=math.cos(x[2]),math.sin(x[2])
    P=x[:2]+C@[[c,s],[-s,c]]
    cuts=[]
    for j in range(4):
        u,v=P[j],P[(j+1)%4]
        if (u[a]<=t<v[a])or(v[a]<=t<u[a]):
            cuts.append(float(u[1-a]+(t-u[a])/(v[a]-u[a])*(v[1-a]-u[1-a])))
    assert len(cuts)==2,(x,t,a,cuts)
    return abs(cuts[1]-cuts[0])
def one(P,idx):
    cells=[(axis,S)for axis in (0,1)for S in raw_cuts(P,axis)]
    theta=abs(wrap(P[:,2]))
    rng=np.random.default_rng(433108+idx)
    result=[]
    for e in DELTAS:
        th=np.minimum(np.pi/4,theta+e+1e-14)
        h=.5*(np.cos(th)-np.sin(th))-OUTWARD_GUARD
        hit=None
        for a,S in cells:
            K=np.array(S)
            low=max(P[K,a]-h[K]);high=min(P[K,a]+h[K])
            rho=.5*float(high-low)
            if hit is None or rho>hit[0]:hit=(rho,a,S,float(low),float(high))
        rho,a,S,low,high=hit
        rng_r=.9*max(0.,rho)
        x=.5*(low+high)
        look=None
        if rho>0.:
            v=[]
            for j in range(48):
                Q=P[np.array(S)].copy()
                Q[:,:2]+=rng.uniform(-rng_r,rng_r,Q[:,:2].shape)
                Q[:,2]+=rng.uniform(-e,e,len(Q))
                chord=[clipped_chord(t,a,x)for t in Q]
                v.append(sum(chord))
                assert min(chord)>1.-1e-9 and sum(chord)>8.-1e-9
            look=min(v)
        result.append(dict(bearing_radius=e,center_component_radius_strict=max(0.,rho),axis=a,tile_ids=S,
                           inner_intersection=[low,high],explicit_polygon_control_least_sum=look))
    return dict(original_core_sets=len(cells),motion_bounds=result)
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('seed_root',type=Path);a.add_argument('out',type=Path);z=a.parse_args();D=z.out
    D.mkdir(parents=True,exist_ok=True)
    records=[];parts=[]
    for i,k in enumerate(SEEDS):
        raw,p,diag=inp(z.seed_root/k);parts.append(p)
        d=one(p,i);d.update(path=k,source_sha256=hashlib.sha256((z.seed_root/k).read_bytes()).hexdigest(),routes=diag)
        records.append(d)
    d=one(angle_pivot(parts[0]),2)
    d.update(path='deterministic_synthetic_angle_pivot_of_first_source',source_exact=False)
    records.append(d)
    (D/'receipt.json').write_text(json.dumps(dict(method='independent guaranteed common central chord; strictly positive remains for r < reported radius. Width <8 impossible there, regardless of other coordinates.',
                  records=records),indent=2)+'\n')
if __name__=='__main__':main()
