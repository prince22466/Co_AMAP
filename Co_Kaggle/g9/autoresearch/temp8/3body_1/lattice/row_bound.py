"""Upper-bound same-angle straight-row packings over continuous bearing and phase."""
import argparse
import heapq
import json
from pathlib import Path
import numpy as np
from refit import checks
from sliding import sliding_lattice


def count_event(L,theta,pitch=1.):
    c,s=np.cos(theta),np.sin(theta)
    b=(L-c-s)/2
    if b<0:
        return 0,0.
    k=np.arange(1+int(np.floor(2*b/(max(c,s)*pitch)+2e-12)))
    r=(b*(c+s)-k*c*s*pitch)/pitch
    r=r[r>=-1e-12]
    if not len(r):
        return 0,0.
    # Row counts are sums of interval indicators, one for each possible
    # square along the row. At each phase event include both closed ends.
    phases=np.r_[0.,r%1,(-r)%1]
    hi=np.floor(r[None,:]-phases[:,None]+2e-12)
    lo=np.ceil(-r[None,:]-phases[:,None]-2e-12)
    val=np.maximum(hi-lo+1,0).sum(axis=1)
    i=int(np.argmax(val))
    return int(val[i]),float(phases[i])


def best_witness(L,theta):
    # Match the constructors' 3e-8 wall guard and 1e-8 row pitch.
    k,phase=count_event(L-6.1e-8,theta,1.+1e-8)
    q=sliding_lattice(L,theta,phase)
    assert len(q)>=k
    return len(q),phase


def continuous(L,budget=18000):
    queue=[]
    best=(0,0.,0.)
    visited=0
    def add(a,d):
        nonlocal best,visited
        expand=L*(np.cos(d)+np.sin(d))+1e-10
        bound,_=count_event(expand,a)
        visited+=1
        if bound>best[0]:
            count,phase=best_witness(L,a)
            if count>best[0]:
                best=(count,a,phase)
            if bound>best[0]:
                heapq.heappush(queue,(-bound,-d,a))
    for a in (0.,np.pi/4):
        count,phase=best_witness(L,a)
        if count>best[0]:
            best=(count,a,phase)
    d=np.pi/256
    for i in range(32):
        add((2*i+1)*d,d)
    while queue and -queue[0][0]>best[0] and visited<budget and -queue[0][1]>1e-10:
        _,d,a=heapq.heappop(queue)
        d=-d/2
        add(a-d,d)
        add(a+d,d)
    upper=max(best[0],-queue[0][0] if queue else 0)
    count,a,phase=best
    v=checks(sliding_lattice(L,a,phase))
    assert all(t['side'] is not None and float(t['side'])<=L for t in v.values())
    return dict(side=L,upper=upper,witness_count=count,angle=a,phase=phase,intervals=visited,v20=v)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    p=parser.parse_args().out
    a=continuous(3.00001)
    assert a['upper']==a['witness_count']==9
    b=continuous(2.999)
    assert b['upper']==b['witness_count'] and b['upper']<9
    rows=[continuous(L) for L in (15.96288,15.9828358,17.9844)]
    p.write_text(json.dumps(dict(controls=[a,b],bound=rows),indent=2)+'\n')

if __name__=='__main__':
    main()
