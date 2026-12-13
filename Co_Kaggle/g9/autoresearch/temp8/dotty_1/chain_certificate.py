"""Conservative SAT lower bounds for local neighborhoods of near-grid basins."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from .chevron_seed import start, PATH, TARGET
from .vacancy_relax import check,optimize

def edge_span(dx,dy,alpha,r):
    """Minimum longitudinal separation in a local uncertainty box.

    dx is oriented along the chain. For either near-transverse axis the
    projection is at most (dx+2r)*sin(alpha) + |dy|+2r. If below 1 it
    cannot be a separation axis since the summed supports are at least 1.
    Then any separating face along the chain implies
        dx_new >= (1 - d_transverse*sin(theta)) / cos(theta).
    Its minimum occurs at asin(d_transverse) or an interval endpoint.
    """
    D=abs(dy)+2*r
    if dx<=2*r or not (0<=alpha<math.pi/4) or (dx+2*r)*math.sin(alpha)+D>=1.-1e-10:
        return None
    t=min(alpha,math.asin(D))
    return (1-D*math.sin(t))/math.cos(t)-2e-10

def chains(p,k,L):
    pitch=(L-1)/(k-1)
    sites=np.array([(i,j) for j in range(k) for i in range(k)],dtype=float)
    points=.5+pitch*sites
    euclidean=np.sum((p[:,None,:2]-points[None,:,:])**2,axis=-1)
    i,j=linear_sum_assignment(euclidean)
    tags=np.full(k*k,-1,dtype=int)
    tags[j]=i
    field=tags.reshape(k,k)
    return [(line,a) for a,arr in ((0,field),(1,field.T))
            for line in arr if np.all(line>=0)]

def diagnostic(p,k,L,tau,rho):
    bounds=[]
    a=np.abs((p[:,2]+math.pi/4)%(math.pi/2)-math.pi/4)
    for ids,axis in chains(p,k,L):
        z=p[ids]
        d=np.diff(z[:,:2],axis=0)
        strict=[]
        for j,(dx,dy) in enumerate(d[:,[axis,1-axis]]):
            alpha=max(a[ids[j]],a[ids[j+1]])+tau
            strict.append(edge_span(dx,dy,alpha,rho))
        if all(x is not None for x in strict):
            lower=1.+math.fsum(strict)-1e-9
            bounds.append((lower,axis))
    return max(bounds,default=(None,None))

def control():
    q=np.array([(i,j,0.) for j in range(3) for i in range(3)],dtype=float)
    q[:,:2]=q[:,:2]*1.000001 + .5
    _,verified=check(q)
    b,d=diagnostic(q,3,3.00001,0.,0.)
    assert 2.9999999<b<3.0000001 and verified is not None and b<=verified+1e-10
    # Deliberately skew a chain enough that the axis restriction must bail.
    assert edge_span(1,1.3,.01,.001) is None
    # Exhaustive sample is only a numerical control of the scalar min.
    w=.12;alpha=.27
    theta=np.linspace(0,alpha,10001)
    b=edge_span(1,w,alpha,0.)
    g=(1-w*np.sin(theta))/np.cos(theta)
    assert b<=g.min() and g.min()-b<1e-8
    return dict(valid_grid_side=verified,grid_chain_lower=diagnostic(q,3,3.00001,0.,0.)[0],
                scalar_grid_difference=float(g.min()-b),skew_rejected=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--trials",type=int,default=10)
    args=parser.parse_args()
    ctl=control()
    rows=[]
    for t in range(args.trials):
        p,_=start(t)
        for j,L in enumerate(PATH):
            if j:
                p[:,:2]-=(PATH[j-1]-L)/2
            p,nit,(loss,peak)=optimize(p,L,700)
        selected=chains(p,12,TARGET)
        row=dict(trial=t,loss=loss,peak=peak,full_chains=len(selected),local_bounds=[])
        for r,tau in ((0.,0.),(.01,.01),(.03,.02),(.05,.035),(.08,.06)):
            b,axis=diagnostic(p,12,TARGET,tau,r)
            row["local_bounds"].append(dict(center_radius=r,angle_radius=tau,
                      side_lower=b,axis=axis,excluded=bool(b is not None and b>TARGET+1e-7)))
        rows.append(row)
        print(t,len(selected),[(r["side_lower"],r["excluded"]) for r in row["local_bounds"]],flush=True)
    data=dict(input_sha256=hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
              target=TARGET,control=ctl,records=rows)
    args.out.write_text(json.dumps(data,indent=2)+"\n")

if __name__=="__main__":
    main()
