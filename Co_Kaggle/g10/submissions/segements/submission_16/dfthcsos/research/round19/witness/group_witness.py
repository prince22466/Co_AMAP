"""Group-aware screening of fixed FeMoCo packed pair geometries.

The signed projection is only a way to propose a witness. The rejection
bound uses measured PSD leakage, not the optimization residual as a bound.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigvalsh, norm, qr


def sym(x):
    return (x+x.T)*.5


def inner(x,y):
    return float(np.vdot(x,y))


def witness(t, group_rows, sweeps=12, gate=.02):
    n=len(t)
    # Keep all columns of the thin QR, including near-null directions. The
    # local/projected models are enlarged, never shrunk by a rank cutoff.
    q=[qr(np.asarray(f).T,mode='economic',check_finite=False)[0] for f in group_rows]
    q_all=np.column_stack(q)
    u=qr(q_all,mode='economic',check_finite=False)[0]
    v=[u.T@p for p in q]
    union_orth=float(np.max(np.abs(u.T@u-np.eye(u.shape[1]))))
    local_orth=max(float(np.max(np.abs(z.T@z-np.eye(z.shape[1])))) for z in v)
    basis_miss=max(norm(f.T-p@(p.T@f.T))/max(norm(f),1.e-300)
                   for f,p in zip(group_rows,q))
    compression_miss=max(norm(p-u@z) for p,z in zip(q,v))
    assert max(union_orth,local_orth,basis_miss,compression_miss) < 1.e-10
    h=sym(u.T@t@u)
    keys=[sym(z.T@h@z) for z in v]
    gram=[[z.T@w for w in v] for z in v]
    a=[np.zeros_like(k) for k in keys]
    diagonal=inner(t,t)
    tr_t=float(np.trace(t))
    tr_h=float(np.trace(h))
    outside_sq=max(0.,diagonal-inner(h,h))
    trace=[]
    for sweep in range(sweeps+1):
        m=np.zeros_like(h)
        for z,b in zip(v,a):
            m+=(z@b)@z.T
        res=sym(h-m)
        leakage=[sym(z.T@res@z) for z in v]
        eig=[eigvalsh(b,check_finite=False) for b in leakage]
        eig_hi=max(p[-1] for p in eig)
        op=max(float(np.max(np.abs(p))) for p in eig)
        trace_w=tr_t-float(np.trace(m))
        dot_w=diagonal-inner(m,h)
        norm_w_sq=outside_sq+inner(res,res)
        norm_w=np.sqrt(norm_w_sq)
        # Numerical slack is deliberately substantial for these well separated
        # physical cases; this is a float64 screen, not an interval certificate.
        slack=1.e-9*max(1.,np.sqrt(diagonal),norm(m),float(norm_w))
        eps=float(max(0.,eig_hi)+slack)
        eps_abs=float(op+slack)
        # Subtract eps*I to get a cone-polar witness. Explicit norm formula
        # is normally tighter than bounding with the triangle inequality.
        dot_corr=dot_w-eps*tr_t-slack
        norm_corr=np.sqrt(max(0.,norm_w_sq-2*eps*trace_w+n*eps**2))+slack
        # Shift only on span(U), which suffices for all group blocks and
        # leaves the orthogonal complement unchanged. Compare both options.
        dot_union=dot_w-eps*tr_h-slack
        norm_union=np.sqrt(max(0.,norm_w_sq-2*eps*np.trace(res)+u.shape[1]*eps**2))+slack
        floor_id=max(0.,dot_corr/norm_corr)
        floor_span=max(0.,dot_union/norm_union)
        floor=max(floor_id,floor_span)
        trace.append(dict(sweep=sweep,signed_residual_Ha=float(norm_w),
            maximum_block_eigenvalue_Ha=float(eig_hi),maximum_block_operator_norm_Ha=op,
            psd_leakage_shift_Ha=float(eps),floating_slack_Ha=float(slack),
            pre_shift_target_inner_product_Ha2=dot_w,pre_shift_witness_trace_Ha=trace_w,
            adjusted_target_inner_product_Ha2=dot_corr,adjusted_witness_norm_Ha=float(norm_corr),
            identity_shift_floor_Ha=float(floor_id), global_span_shift_floor_Ha=float(floor_span),
            span_shift_target_inner_product_Ha2=float(dot_union), span_shift_witness_norm_Ha=float(norm_union),
            triangle_floor_Ha=float(max(0.,dot_corr/(norm_w+eps*np.sqrt(n)+slack))),
            trace_leakage_floor_Ha=float(max(0.,(dot_w-eps_abs*tr_t-slack)/(norm_w+eps_abs*np.sqrt(n)+slack))),
            psd_floor_Ha=float(floor)))
        if sweep==sweeps:
            break
        for g in (range(len(v)) if sweep%2==0 else reversed(range(len(v)))):
            delta=sym(leakage[g])
            a[g]+=delta
            for j in range(len(v)):
                cross=gram[j][g]
                leakage[j]-=(cross@delta)@cross.T
    best=max(trace,key=lambda row:row['psd_floor_Ha'])
    return dict(packed_dimension=n,group_sizes=[p.shape[1] for p in q],
        maximum_group_basis_relative_residual=float(basis_miss),
        maximum_compression_residual=float(compression_miss),
        same_geometry_group_blind_floor_Ha=float(np.sqrt(outside_sq)),
        local_basis_max_orthogonality_error=local_orth,
        union_basis_max_orthogonality_error=union_orth,
        target_trace_Ha=tr_t,global_span_target_trace_Ha=tr_h,gate_Ha=gate,
        combined_floor_Ha=max(float(np.sqrt(outside_sq)),best['psd_floor_Ha']),
        reject=bool(max(float(np.sqrt(outside_sq)),best['psd_floor_Ha'])>gate),
        best=best,trace=trace)


def main():
    from quantized_pursuit import read_target
    from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('archive',type=Path)
    p.add_argument('output',type=Path);p.add_argument('--sweeps',type=int,default=12)
    a=p.parse_args()
    t,pair,edges=read_target(a.source)
    with np.load(a.archive,allow_pickle=False) as d:
        r,b,c=d['w'].shape
        u=reconstruct_u_vectors(d['actual'][pair.n:]/(1<<(int(d['bits'])-1)),edges)
        w=d['w']
        np.testing.assert_allclose(u.reshape(r,b,-1),d['u'],rtol=0.,atol=5.e-14)
    rows=pair.feature(u).reshape(r,b,-1)
    result=witness(t,rows,a.sweeps)
    x=(w.transpose(0,2,1)@rows).reshape(r*c,-1)
    current=float(norm(t-x.T@x))
    assert result['best']['psd_floor_Ha'] <= current + 1.e-8
    sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    result.update(source_sha256=sha(a.source),archive_sha256=sha(a.archive),
        shape=[r,b,c],fitted_E2_Ha=current,scope='fixed decoded group geometry only; no official score')
    steps={0,1,2,4,8,12,16,24,32,40,48,a.sweeps,result['best']['sweep']}
    result['trace']=[row for row in result['trace'] if row['sweep'] in steps]
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k != 'trace'}),flush=True)


if __name__=='__main__':
    main()
