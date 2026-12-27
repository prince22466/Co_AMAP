"""Measure dense occupancy filter only; no thermal simulator."""
import json,time,statistics
import numpy as np
from test_occ_speed import M, fixture

def run(R,N):
    a=M.V75ScalingBackend(M.V72_ARTIFACT)
    b=M.V75ScalingBackend(M.V72_ARTIFACT)
    elapsed=[[],[]]
    maxerr=0.
    for i in range(32):
        n=N if i%8 not in (0,1) else N-2
        X,G=fixture(R,n,i+100)
        outputs=[None,None]
        for k in (range(2) if i%2==0 else (1,0)):
            M.V75_OCC_SPEED_ENABLED=bool(k)
            t=time.perf_counter()
            q=(a,b)[k].step(X,G,raw_schedule=(True,True))
            elapsed[k].append((time.perf_counter()-t)*1e3)
            outputs[k]=q
        x,y=outputs
        for k in ('supported','admit_vacant','room_supported'):
            np.testing.assert_array_equal(x[k],y[k])
        for k in ('expected_count_now','admission_score','vacancy_now','vacancy_action'):
            maxerr=max(maxerr,float(np.max(np.abs(x[k]-y[k]))))
            np.testing.assert_allclose(x[k],y[k],rtol=1e-10,atol=1e-12)
        for k in ('map_count','map_supported'):
            if k in x.get('count_prediction',{}).get('current',{}):
                np.testing.assert_array_equal(x['count_prediction']['current'][k],y['count_prediction']['current'][k])
    med=[statistics.median(v[2:]) for v in elapsed]
    return dict(rooms=R,headcount=N,paired_frames=32,median_ms_reference=med[0],median_ms_optimized=med[1],speedup=med[0]/med[1],max_output_abs_error=maxerr,decision_mismatches=0)
if __name__=='__main__':print(json.dumps([run(R,N) for R,N in ((4,12),(8,40),(16,80))],indent=2))
