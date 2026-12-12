"""Enumerate skew Bravais bases and optimize translations by crop events."""
import argparse
from itertools import product
import json
from pathlib import Path
import numpy as np
from pilot import half
from refit import checks

PITCH=1.+1e-8
G=3e-8

def basis(a,b,t):
    c,s=np.cos(t),np.sin(t)
    return PITCH*np.array([[1.,-a],[b,1.]])@np.array([[c,s],[-s,c]])

def phase_max(L,a,b,t,emit=False):
    B=basis(a,b,t)
    w=L-2*half(t)-2*G
    r=np.abs(B).sum(axis=0)/2 + 1e-10
    # Every translation has a representative in the fundamental
    # parallelogram, which is covered by this origin bounding rectangle.
    lo,hi=-w/2-r,-w/2+r
    bound=np.linalg.norm(np.linalg.inv(B),ord=1)*(w/2+r.max())
    m=np.arange(-int(np.ceil(bound))-1,int(np.ceil(bound))+2)
    I,J=np.meshgrid(m,m)
    p=np.c_[I.ravel(),J.ravel()]@B
    p=p[((p>=lo)&(p<=hi+w)).all(axis=1)]
    x,y=p.T
    xv=np.unique(np.r_[x[(x>=lo[0])&(x<=hi[0])],hi[0]])
    yv=np.unique(np.r_[y[(y>=lo[1])&(y<=hi[1])],hi[1]])
    xok=(x>=xv[:,None])&(x<=xv[:,None]+w)
    yok=(y>=yv[:,None])&(y<=yv[:,None]+w)
    M=xok.astype(np.int16)@yok.T
    i,j=np.unravel_index(np.argmax(M),M.shape)
    count=int(M[i,j])
    if not emit:
        return count
    xy=p[xok[i]&yok[j]]-[xv[i],yv[j]]+half(t)+G
    return np.c_[xy,np.full(count,t)]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    p=parser.parse_args().out
    # Positive proof also exercises the event logic with a real skew basis.
    controls=[]
    for L,a,b,t in ((3.00001,0.,0.,0.),(3.2,.09,.07,.03)):
        q=phase_max(L,a,b,t,True)
        v=checks(q)
        assert len(q)==9 and all(z['side'] and float(z['side'])<=L for z in v.values())
        controls.append(v)
    sides=(13.9920,14.990,17.9844)
    angles=np.linspace(0,np.pi/4,145)
    shears=np.linspace(0,.32,17)
    cases=[]
    for L in sides:
        maximum=dict(skew=(-1,None),one_axis=(-1,None),orthogonal=(-1,None))
        for t,a,b in product(angles,shears,shears):
            if a*b>.045:
                continue
            n=phase_max(L,a,b,t)
            k='skew' if a and b else ('one_axis' if a or b else 'orthogonal')
            if n>maximum[k][0]:
                maximum[k]=(n,(float(a),float(b),float(t)))
        rec=dict(L=L,counts={})
        for label,(n,(a,b,t)) in maximum.items():
            q=phase_max(L,a,b,t,True)
            v=checks(q)
            assert len(q)==n and all(z['side'] and float(z['side'])<=L for z in v.values())
            rec['counts'][label]=dict(n=n,a=a,b=b,t=t,v20=v)
        cases.append(rec)
    p.write_text(json.dumps(dict(controls=controls,bases_per_side=
                                 int(len(angles)*sum(a*b<=.045 for a,b in product(shears,shears))),
                                 cases=cases),indent=2)+'\n')

if __name__=='__main__':
    main()
