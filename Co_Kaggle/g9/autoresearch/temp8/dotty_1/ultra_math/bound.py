"""All-bearing interval relaxation for the fourfold two-phase family only. Geometry inequalities checked with floating point safety slack -- not a formal interval arithmetic proof."""
import ctypes as C,time,json,math,sys
from pathlib import Path
S=Path(__file__).parent
lib=C.CDLL(str(S.resolve()/'relaxed.so'))
cap=lib.exhaustive_phase;cap.argtypes=[C.c_double,C.c_double,C.POINTER(C.c_double),C.POINTER(C.c_int)];cap.restype=C.c_int
setslack=lib.set_slack;setslack.argtypes=[C.c_double]
def search(n,L):
    active=[(0.,math.pi/2,0)]; cutoff=13;m=0;cells=0;phases=0;fails=[];closed={};big=-1;T=time.time()
    while active:
        l,r,d=active.pop();theta=(l+r)/2
        # Any vertex of either real enclosed tile has norm <=L/sqrt(2).
        # In world coordinates a B-vertex moves by at most R delta; in the B frame,
        # an A-vertex moves by at most that same quantity. Both SAT-axis choices covered.
        allowance=L/math.sqrt(2)*(r-l)/2+1e-9
        setslack(allowance)
        t=C.c_double();ct=C.c_int()
        upper=cap(L,theta,C.byref(t),C.byref(ct));cells+=1;phases+=ct.value;m=max(m,d)
        if upper<n:
            closed[d]=closed.get(d,0)+1;big=max(big,upper);continue
        if d>=cutoff:
            fails.append([l,r,upper]);continue
        active.extend([(l,theta,d+1),(theta,r,d+1)])
    ans=dict(n=n,L=L,partition_nodes=cells,phase_tests=phases,deepest_cut=m,angles_closed=sum(closed.values()),closed_maximum_upper=big,closed_by_depth=closed,unresolved_intervals=fails,seconds=time.time()-T)
    print(json.dumps({k:v if k!='unresolved_intervals' else len(v) for k,v in ans.items()}),flush=True)
    return ans
if __name__=='__main__':
    data=[]
    for n,L in [(56,7.99),(72,8.99),(92,9.99),(112,10.99),(136,11.99)]:
        data.append(search(n,L));(S/'all_bearings.json').write_text(json.dumps(data,indent=2))
