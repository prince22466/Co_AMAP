"""A short independent pitch/rank invariant, no geometry optimizer or data inputs.

Intervals and projections use integer arithmetic throughout. See README for the
explicit support chart; this is not a necessary restriction on a general packing.
"""
import json,sys,hashlib,time
from pathlib import Path
J=10**8
K=10**6
def arc(a,b):
    # t = tan(phi/2); 0 <= t <= sqrt(2)-1. Increase the upper endpoint.
    lo=(K*K-b*b)*J//(K*K+b*b)
    hi=((K*K-a*a)*J+(K*K+a*a)-1)//(K*K+a*a)
    l=2*K*a*J//(K*K+a*a)
    h=(2*K*b*J+(K*K+b*b)-1)//(K*K+b*b)
    return lo,hi,l,h

def signed_pair():
    # Cover all independent unsigned bearing pairs; use min. required
    # separation from |alpha-beta|. For opposite signs, folding about pi/4
    # cannot give a smaller difference than ||alpha|-|beta||.
    T=414214
    assert (K+T)**2>2*K*K
    stack=[(0,T,0,T,0)]
    accepted=depth=0
    worst=10*J*J
    while stack:
        a,b,c,d,dep=stack.pop()
        C,A,S,B=arc(a,b)
        G,U,H,V=arc(c,d)
        # 2*sep = 1 + cos(alpha-beta)+abs(sin(alpha-beta)).
        lower=J*J+C*G+S*H+max(0,S*G-A*V,C*H-B*U)
        # 2*dy <= 2*2.4115 - 2*cos(beta) - cos(alpha) - sin(alpha)
        v=4823*J//1000-2*G-C-S
        upper=max(v*A+72*J//100*B,v*U+72*J//100*V)
        if lower>upper:
            accepted+=1
            worst=min(worst,lower-upper)
            depth=max(depth,dep)
        else:
            assert min(b-a,d-c)>0 and dep<34
            if b-a>=d-c:
                e=(a+b)//2
                stack.extend([(a,e,c,d,dep+1),(e,b,c,d,dep+1)])
            else:
                e=(c+d)//2
                stack.extend([(a,b,c,e,dep+1),(a,b,e,d,dep+1)])
    return dict(angle_cover_leaves=accepted,max_depth=depth,min_scaled_bound=worst,
                units_per_projection=2*J*J)
def count():
    # Units of 1/100000; sqrt(2) lies strictly between r and R below.
    r=141421; R=141422
    assert r*r<2*10**10<R*R
    assert 69000**2+72000**2<10**10
    assert 68000**2+51900**2<10**10
    assert 2*70000**2<10**10
    # Reach of teeth at index j=0..6. Leave open any subset of the seven.
    bins=[0]*8
    for mask in range(128):
        m=[j-3 for j in range(7) if mask>>j&1]
        lower=[min(k*r,k*R)for k in m]
        upper=[max(k*r,k*R)for k in m]
        left=[-530000]+[x+36000 for x in lower]
        right=[x-36000 for x in upper]+[530000]
        total=len(m)+sum(max(0,(b-a)//72000+1)for a,b in zip(left,right))
        bins[len(m)]=max(bins[len(m)],total)
    assert max(bins)==15
    return dict(by_number_high=bins,max_per_sector=max(bins),sectors=2,
                unconstrained_tip=198+2*max(bins),shared_tip=198+2*max(bins)-1)
def main(out):
    start=time.process_time()
    z={**signed_pair(),**count()}
    p=out/'rank.json';p.write_text(json.dumps(z,sort_keys=True,indent=2)+'\n')
    print(z,hashlib.sha256(p.read_bytes()).hexdigest(),'CPU',time.process_time()-start)
if __name__=='__main__':main(Path(sys.argv[1])if len(sys.argv)>1 else Path(__file__).parent)

