"""Small deterministic oracle for sparse b6 geometry and pivoting."""
import numpy as np
from quantized_pursuit import PairBasis, quantize
from sparse_palette import palette,leverage,choose
pair=PairBasis(6)
edges=np.array([[0,1],[0,2],[1,3],[2,4],[2,5]])
rng=np.random.default_rng(815)
vec=rng.standard_normal((len(pair.i),8))
vals=np.arange(1,9,dtype=float)
for name in ("plus","signed","asymmetric"):
    u,meta=palette(pair,name)
    f=pair.feature(u)
    words,rec=quantize(u,edges,6)
    np.testing.assert_allclose(rec,u,rtol=0.,atol=5e-14)
    np.testing.assert_allclose(f@f.T,np.square(u@u.T),rtol=0.,atol=5e-14)
    y=leverage(vec,vals,meta)
    np.testing.assert_allclose(y,(f@vec)*np.sqrt(vals),rtol=0.,atol=5e-14)
    for objective in ("trace","frobenius"):
        idx=choose(y,u,meta,8,.005,objective)
        assert np.linalg.matrix_rank(f[idx])==8
        for h in range(8):
            if h:
                q=np.linalg.qr(f[idx[:h]].T,mode='reduced')[0]
                fq=f-(f@q)@q.T
                # Recover the *same* directions via the Gram–Schmidt order.
                # The correction is basis-invariant for either QR variant.
                z=(q.T@vec)*np.sqrt(vals)
            else:
                fq=f
                z=np.empty((0,len(vals)))
            norm=np.square(fq).sum(axis=1)
            ys=(fq@vec)*np.sqrt(vals)
            brute=np.square(ys).sum(axis=1)/np.maximum(norm,1e-10)
            if objective=="frobenius":
                brute=np.square(brute)+2*np.square(ys@z.T).sum(axis=1)/np.maximum(norm,1e-10)
            brute[norm<=.005]=-np.inf
            np.testing.assert_allclose(brute[idx[h]],brute.max(),rtol=1e-12)
print("PASS: sparse exact chart, physical Gram, trace and Frobenius pivot oracles")
