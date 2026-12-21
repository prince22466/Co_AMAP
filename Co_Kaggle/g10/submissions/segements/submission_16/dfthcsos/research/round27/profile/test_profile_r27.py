import numpy as np
from quantized_pursuit import PairBasis
from joint_quantized import forward
from profile_r27 import innovation
n=5
edges=np.array([[0,1],[0,2],[1,3],[2,4]])
angles=np.random.default_rng(42).normal(size=(4,len(edges)))
p=PairBasis(n)
u,t=forward(angles,edges,n)
seen,full=innovation(u,t,p,edges)
fr=p.feature(u)
V=np.linalg.svd(fr,full_matrices=False)[2]
for row in range(len(u)):
    for k in range(len(edges)):
        dh=np.zeros_like(angles);dh[row,k]=1.e-6
        df=(p.feature(forward(angles+dh,edges,n)[0])[row]
           -p.feature(forward(angles-dh,edges,n)[0])[row])/(2.e-6)
        np.testing.assert_allclose(full[row,k],df@df,rtol=0.,atol=5.e-9)
        projected=df-(df@V.T)@V
        np.testing.assert_allclose(seen[row,k],projected@projected,rtol=0.,atol=5.e-9)
print("PASS: direct centered differences match every projected packed orbital derivative.")
from profile_neighbors import profiled_block, neighbors
from profiled_angles import profile
rng=np.random.default_rng(128)
m=n*(n+1)//2
rt=rng.normal(size=(m,m));rt=(rt+rt.T)*.5
words=np.rint(angles*128/(2*np.pi)).astype(np.int64)%128
h=2*np.pi/128.
uu,_=forward(words*h,edges,n)
ff=p.feature(uu)
base=profile(words*h,rt,p,edges,3,0.,None,h,True)[0]
np.testing.assert_allclose(profiled_block(ff@ff.T,ff@rt@ff.T,3),base,rtol=0.,atol=2.e-10)
v,wr,_,_,_,hist=neighbors(words,rt,p,edges,h,3,"exact")
np.testing.assert_allclose(v,profile(wr*h,rt,p,edges,3,0.,None,h,True)[0],rtol=0.,atol=2.e-10)
assert v<=base and hist["accepted"]>0
print("PASS: Cholesky-compressed candidate ranking matches independent SVD profiling and respects monotone chemistry.")
