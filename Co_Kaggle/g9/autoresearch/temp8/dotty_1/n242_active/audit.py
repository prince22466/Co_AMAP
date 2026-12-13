"""Archived n242 physical projection and robust sixteen-core audit."""
import argparse, csv, hashlib, json
from pathlib import Path
import numpy as np
from autoresearch.common.geometry import groups
from autoresearch.temp8.dotty_1.n115_material_transport.transport import routes,wrap
from autoresearch.temp8.dotty_1.n92_lobes.topology_audit import peak
PICKS=(('run','inlet2_active_242.csv'),('run','inlet2_control_242.csv'),
       ('run','inlet0_active_242.csv'),('ladder_run','cycle0_control_width_242.csv'))
def cores(P,a):
    th=abs(wrap(P[:,2]));h=.5*(np.cos(th)-np.sin(th));x=P[:,a]
    T=np.r_[x-h,x+h]
    G=(x-h<=T[:,None]+2e-10)&(x+h>=T[:,None]-2e-10)
    Z=G.sum(1)
    K={tuple(map(int,np.flatnonzero(v)))for v in G[Z>=16]}
    radii=[]
    for d in (0.,.05,.10,.176,.25):
        a0=np.minimum(np.pi/4,th+d+1e-14)
        L=.5*(np.cos(a0)-np.sin(a0))-5e-10
        choices=[]
        for s in K:
            if len(s)!=16:continue
            u=list(s);low=max(x[u]-L[u]);hi=min(x[u]+L[u])
            if hi>low:choices.append((float((hi-low)/2),s,float((hi+low)/2)))
        if choices:
            w,s,m=max(choices)
            radii.append(dict(bearing_radius=d,center_component_radius_strict=w,labels=s,witness_ordinate=m))
    return dict(max_flat_depth=int(Z.max()),detected_16_core_sets=len(K),conditional_motion=radii)
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('archive',type=Path);a.add_argument('out',type=Path);z=a.parse_args();D=z.out
    D.mkdir(parents=True,exist_ok=True)
    records=[]
    for b,f in PICKS:
        p=z.archive/b/f;[(n,r)]=list(groups(p))
        assert n==242
        q=np.array(r,float)
        R=routes(n,r);assert all(x['side']for x in R.values())
        records.append(dict(path=f'{b}/{f}',sha256=hashlib.sha256(p.read_bytes()).hexdigest(),routes=R,side=max(float(v['side'])for v in R.values()),
            explicit_polygon_peaks=[peak(q,a)for a in (0,1)],core_obstructions=[cores(q,a)for a in (0,1)]))
    (D/'receipt.json').write_text(json.dumps(dict(records=records),indent=2)+'\n')
    print([(a['path'],a['side'],[t['explicit_polygon_load']for t in a['explicit_polygon_peaks']],[(t['max_flat_depth'],t['detected_16_core_sets'])for t in a['core_obstructions']])for a in records])
if __name__=='__main__':main()
