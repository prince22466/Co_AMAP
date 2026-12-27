"""Reproduce the short diagnostic-only backend microbenchmark (no simulator)."""
from test_scaling import M, fixture
import numpy as np
from time import perf_counter

if __name__ == '__main__':
    M.V75_STREAM_ENABLED=True
    M.V75_STREAM_DIAGNOSTIC_ENABLED=True
    m=M.V75ScalingBackend(M.V72_ARTIFACT)
    times=[]
    for i, N in enumerate([101,102,100,103,103,101,101,101,101,104,104,101]):
        X,G=fixture(16,N,i)
        t=perf_counter()
        out=m.step(X,G,raw_schedule=(True,True))
        elapsed=perf_counter()-t
        times.append(elapsed)
        diag=out.get('v75_scaled_prediction',{})
        rd=diag.get('resource_diagnostic',{})
        print(i,N,round(elapsed*1000,3),out['supported'],diag.get('supported'),
              rd.get('estimated_peak_working_bytes'),rd.get('estimated_signed_conditioning_work'))
    print('mean_ms',1000*np.mean(times),'later_nine_mean_ms',1000*np.mean(times[3:]),'max_ms',1000*np.max(times))
