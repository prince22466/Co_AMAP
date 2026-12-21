"""Necessary new pair directions for the fixed FeMoCo b5 word-row span."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigvalsh, norm, svd
from quantized_pursuit import read_target
from residual_append import SHA, sha

def tail(value):
    """Tail squared sum after retaining the first m of an ordered spectrum."""
    xx=np.cumsum(np.square(value[::-1]))[::-1]
    return np.r_[xx,0.]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('s14',type=Path);p.add_argument('seed',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--gate',type=float,default=.020)
    p.add_argument('--full-qr',action='store_true',help='Use all 620 QR columns as a relaxed seed span, including numerical extras.')
    a=p.parse_args()
    assert sha(a.seed)==SHA
    t,pair,_=read_target(a.s14)
    d=dict(np.load(a.seed,allow_pickle=False))
    F=pair.feature(d['u']).reshape(-1,len(t))
    _,sigma,vh=svd(F, full_matrices=False,check_finite=False)
    tol=2.e-10*sigma[0]
    rank=int(np.count_nonzero(sigma>tol))
    if a.full_qr:
        Q=np.linalg.qr(F.T,mode='reduced')[0].T
    else:
        Q=vh[:rank]
    containment=float(norm(F-(F@Q.T)@Q))
    assert containment<2.e-9
    # NxN compressed PSD block on S⊥, with zeros on S. E1 is irrelevant here.
    TQ=t@Q.T
    Q_T_Q=Q@TQ
    cross=TQ-Q.T@Q_T_Q
    one=t-Q.T@TQ.T
    B=one-cross@Q
    np.testing.assert_allclose(B,B.T,atol=2.e-13,rtol=0.)
    assert norm(Q@B)<2.e-10
    vals=eigvalsh((B+B.T)*.5,check_finite=False)
    pos=np.maximum(vals,0.)[::-1]
    neg_sq=float(np.square(np.minimum(vals,0.)).sum())
    proj_tail=tail(pos)+neg_sq
    numerics=float(np.sqrt(neg_sq))
    cross_sv=svd(cross,compute_uv=False,check_finite=False)
    cross_t=np.pad(tail(cross_sv),(0,len(vals)-len(cross_sv)))
    lower=np.sqrt(proj_tail+2.*cross_t)
    # P⊥ T is the transpose of [B ~ C] in full coordinates. Its squared singular
    # values are eigenvalues of B² + cross*crossᵀ, avoiding an extra large SVD.
    H=one@one.T
    ee=eigvalsh((H+H.T)*.5,check_finite=False)
    onebound=np.sqrt(tail(np.sqrt(np.maximum(ee,0.)[::-1])))
    best=np.maximum(lower,onebound)
    m0_from_projection=float(np.sqrt(max(0.,norm(t)**2 - norm(Q_T_Q)**2)))
    np.testing.assert_allclose(lower[0],m0_from_projection,rtol=0.,atol=2.e-10)
    step=np.flatnonzero(best<=a.gate)
    grid=sorted(set((0,5,15,16,21,28,30,31,32,62,93,124,155,186,217,248,279,310,
         int(step[0])-1,int(step[0])))) if len(step) else (0,5,15,31,62,93,124,155,186,248,310)
    stats=[dict(new_pair_directions=m, outside_psd_Ha=float(np.sqrt(proj_tail[m])),
                cross_only_Ha=float(np.sqrt(2.*cross_t[m])), split_lower_bound_Ha=float(lower[m]),
                one_sided_lower_bound_Ha=float(onebound[m]), lower_bound_Ha=float(best[m])) for m in grid if 0<=m<len(best)]
    res=dict(seed_sha256=SHA,s14_sha256=sha(a.s14),scope=__doc__,gate_Ha=a.gate,original_pair_row_span_rank=len(Q),
             pair_dimension=len(t),pair_row_span_tol=float(tol),effective_rank=rank,
             basis='full QR (conservative superset)' if a.full_qr else 'SVD with rank cutoff',
             original_pair_span_columns=len(F), retained_basis_columns=len(Q),
             omitted_singular_value=float(sigma[rank]) if rank<len(sigma) else None,
             smallest_retained_singular_value=float(sigma[rank-1]),
             seed_span_containment_residual=containment,
             m0_manual_projection_floor_Ha=m0_from_projection, negative_outside_spectrum_norm_Ha=numerics,
             min_new_directions_necessary=None if not len(step) else int(step[0]),
             assumption='Original rank-one word span is retained; new physical rows add at most m orthogonal directions. This is a lower bound, not sufficiency and not a universal bound on other geometries.',
             rows=stats)
    a.out.write_text(json.dumps(res,indent=2)+'\n')
    print(json.dumps({k:res[k] for k in ('original_pair_row_span_rank','min_new_directions_necessary','rows')}),flush=True)

if __name__=='__main__':main()
