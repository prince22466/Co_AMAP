"""Exhaust all nonoverlap and wall transition phases at each sampled bearing; compare to the validated analytic control."""
import ctypes as C,json,math,sys
from pathlib import Path
import numpy as np
from .core_transfer import S,native,expand
from .transfer import gate
from ..vacancy_relax import repair_uniform,check
exact=C.CDLL(str(S.resolve()/'core.so')).exhaustive_phase
exact.argtypes=[C.c_double,C.c_double,C.POINTER(C.c_double),C.POINTER(C.c_int)];exact.restype=C.c_int
def sweep(n,L,angles):
    b=(-1,None);pts=0
    for theta in angles:
        t=C.c_double();ct=C.c_int()
        cap=exact(L,theta,C.byref(t),C.byref(ct));pts+=ct.value
        if cap>b[0]:b=(cap,(L,theta,t.value))
    cap,z=b
    buf=np.empty(256,np.int32);m=native(*z,buf.ctypes.data_as(C.POINTER(C.c_int)));h=buf[:m//4].tolist()
    q,ps=repair_uniform(expand(z,h));rows,side=check(q)
    assert rows and cap==len(rows)
    out=dict(target=n,L=L,angles=len(angles),phase_events_and_midpoints=pts,best=cap,params=z,verified_side=side,three_route=gate(cap,rows,'phase_'+str(n)+'.csv'))
    print(json.dumps({k:v for k,v in out.items() if k!='three_route'}),flush=True)
    return out
if __name__=='__main__':
    data=[]
    for n,L in ((28,5.824843),(56,7.99),(72,8.99),(92,9.99),(112,10.99),(136,11.99)):
        # Include the independently recovered bearing in addition to generic angular grid.
        angles=np.r_[np.linspace(0,np.pi/2,91),1.0421115]
        data.append(sweep(n,L,angles));(S/'phase_receipt.json').write_text(json.dumps(data,indent=2))
