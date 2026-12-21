"""Measure one-body representability on fixed R24 FeMoCo b7 geometry.

The native H2_I offsets may change; the fixed organizer shift, chemistry
reference, and two-body W, Givens chart and two-body word table do not.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, norm
from scipy.optimize import minimize, linear_sum_assignment
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from dfthcsos.verify import load_inputs, evaluate_words, heuristic_costs
from quantized_pursuit import PairBasis, quantize

BASELINE=3355599588.3155375
CAP=BASELINE/(1.851791184745198+3.)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--steps",type=int,default=10)
    p.add_argument("--smooth",action="store_true")
    p.add_argument("--T-pass",type=int,required=True)
    p.add_argument("--fixed-T",type=int,required=True)
    p.add_argument("--scored-Q",type=int,required=True)
    a=p.parse_args()
    d=dict(np.load(a.archive,allow_pickle=False))
    bits=int(d["bits"]); tab=d["actual"]; edges=d["tree_edges"]; w=d["w"]
    r,b,c=w.shape; n=tab.shape[1]+1; F=PairBasis(n)
    u=reconstruct_u_vectors(tab[n:]/(1<<(bits-1)),edges).reshape(r,b,n)
    np.testing.assert_allclose(u,d["u"],rtol=0.,atol=5.e-13)
    params=dict(U=u,W=w,H2_I=w.sum(axis=1),H1_I=np.array(0.),
                Hsym_lower=np.zeros(n*(n+1)//2))
    inp=load_inputs(params); ref=inp.ref
    base=ref["oei"]-0.5*np.einsum("prrq->pq",ref["tei"])-.5*ref["electrons"]*inp.S+inp.beta_1*np.eye(n)
    x=(w.transpose(0,2,1)@F.feature(u)).reshape(r*c,-1)
    pack=lambda m:m[...,F.i,F.j]*F.d
    hh=pack(base)
    constE=inp.energy_upper-ref["ecore"]+ref["electrons"]*inp.beta_1
    sumw=w.sum(axis=1).ravel()
    absw=np.abs(w).sum(axis=1).ravel()
    assert a.fixed_T == heuristic_costs(n,r,b,c,bits)["toffoli"]
    factor=(a.fixed_T+2*a.T_pass)*a.scored_Q
    lambda_cap=CAP/factor

    def metrics(v):
        prime=hh-v@x
        vals,vec=eigh(F.unpack(prime),check_finite=False)
        ow,ov=quantize(vec.T,edges,bits)
        oq=F.feature(ov)
        # Match exactly as verifier, rather than assuming annotation order.
        rows,cols=linear_sum_assignment(-np.abs(ov@vec))
        mvals=np.empty(n);mvals[rows]=vals[cols]
        reconstruction=mvals@oq
        loss=norm(prime-reconstruction)
        gap=constE+np.sum(np.abs(vals)-vals)+.5*(v@v)
        raw=np.sum(np.abs(vals))+.25*np.square(absw+np.abs(v+sumw)).sum()
        eff=np.sqrt(gap*(2*raw-gap)) if 0.<gap<2.*raw else float("inf")
        return dict(E1_Ha=loss,raw_lambda=float(raw),gap_Ha=float(gap),
            lambda_eff=float(eff),conditional_cost=float(factor*eff)),ow,prime,reconstruction,oq

    def objective(v):
        vals,vec=eigh(F.unpack(hh-v@x),check_finite=False)
        z=vec[:,vals<0.]
        neg=z@z.T
        return float(constE+np.sum(np.abs(vals)-vals)+.5*(v@v)), v+2*x@pack(neg)

    zero=np.zeros(r*c)
    sol=minimize(objective,zero,method="L-BFGS-B",jac=True,
                 options=dict(maxiter=120,gtol=1.e-9,ftol=1.e-12))
    current=sol.x.copy()
    p_smooth=None
    if a.smooth:
        for tau in (.012,.003,.00075,.0002):
            def smooth(v):
                vals,vec=eigh(F.unpack(hh-v@x),check_finite=False)
                rad=np.hypot(vals,tau)
                weights=.5*(1.-vals/rad)
                P=(vec*weights)@vec.T
                return float(constE+np.sum(rad-vals)+.5*(v@v)), v+2*x@pack(P)
            result=minimize(smooth,current,method="L-BFGS-B",jac=True,
                    options=dict(maxiter=120,gtol=1.e-9,ftol=1.e-13))
            current=result.x.copy()
            vals,vec=eigh(F.unpack(hh-current@x),check_finite=False)
            wt=.5*(1.-vals/np.hypot(vals,tau))
            p_smooth=(vec*wt)@vec.T
            print("smoothed tau",tau,"smooth fun",result.fun,"gradient",norm(result.jac),flush=True)
        gap_point=current.copy()
    else:
        gap_point=sol.x.copy()
    # Gap G is the supremum of convex quadratics over 0 <= P <= I.
    # This feasible projector proves an all-offset lower bound; optimization
    # only proposes the projector and is not assumed to be exact.
    vals,vec=eigh(F.unpack(hh-current@x),check_finite=False)
    negative=vec[:,vals<0.]
    pmat=negative@negative.T
    pv=pack(pmat); contraction=x@pv
    gap_dual=constE-2*float(pv@hh)-2*float(contraction@contraction)
    value,grad=objective(current)
    gap_sc= value-.5*float(grad@grad)
    assert abs(gap_dual-gap_sc)<1.e-7 and gap_dual<=value+1.e-9
    slack=1.e-7
    if p_smooth is not None:
        z=pack(p_smooth); term=x@z
        smooth_dual=constE-2*float(z@hh)-2*float(term@term)
        gap_dual=max(gap_dual,smooth_dual)
        assert gap_dual<=value+1.e-8
    gap_floor=max(0.,gap_dual-slack)
    offset_invariant_other=-constE-slack
    other_floor=offset_invariant_other+.5*np.sum(absw**2-sumw**2)
    assert other_floor>=offset_invariant_other-1.e-10>0
    bound=dict(gap_dual_before_slack_Ha=gap_dual,gap_gradient_norm=norm(grad),
       gap_floor_Ha=gap_floor,optimal_gap_seen_Ha=value,
       second_radical_factor_floor_Ha=float(other_floor),
       second_factor_floor_invariant_to_channel_rotations_Ha=offset_invariant_other,
       lambda_floor=float(np.sqrt(gap_floor*other_floor)),
       lambda_floor_invariant_to_channel_rotations=float(np.sqrt(gap_floor*offset_invariant_other)),
       conditional_cost_floor=float(factor*np.sqrt(gap_floor*other_floor)),
       conditional_cost_floor_invariant_to_channel_rotations=float(
           factor*np.sqrt(gap_floor*offset_invariant_other)),
       required_gap_ceiling_Ha=lambda_cap**2/float(other_floor),
       min_increase_in_projector_Gram_contraction_Ha=max(0.,
           .5*(gap_floor-lambda_cap**2/offset_invariant_other)),
       float64_slack_Ha=slack,negative_rank=negative.shape[1])
    print("All-offset certificate",bound,flush=True)
    trace=[]
    control_z=metrics(zero)[0]
    control_g=metrics(current)[0]
    print("zero vs gap fit",control_z,control_g,"lambda cap",lambda_cap,flush=True)
    best=control_g["E1_Ha"]
    g=x@x.T
    for step in range(1 if bound["lambda_floor"]>lambda_cap else a.steps+1):
        m,ow,prime,recon,oq=metrics(current)
        trace.append(dict(step=step,**m))
        print("step",trace[-1],flush=True)
        if step==a.steps or bound["lambda_floor"]>lambda_cap:
            break
        # Treat quantized one-body frame as fixed, and project away components
        # that could be absorbed by eigenvalues. The official replay, not this
        # continuous linearized solve, determines whether to accept a move.
        v=np.linalg.qr(oq.T,mode="reduced")[0]
        u=x@v; rhs=x@(prime-recon)-u@(v.T@(prime-recon))
        gperp=g-u@u.T
        changes=[]
        for rho in (.01,.1,1.,10.):
            direction=np.linalg.solve(gperp+rho*np.eye(len(gperp)),rhs)
            for damp in (1.,.5,.25,.125):
                provisional=current+damp*direction
                report=metrics(provisional)[0]
                if (report["E1_Ha"]<best-1.e-10 and report["raw_lambda"]>49
                    and report["gap_Ha"]>3.914898 and report["lambda_eff"]<=lambda_cap):
                    changes.append((report["E1_Ha"],provisional))
        if not changes:
            break
        best,current=min(changes,key=lambda pair:pair[0])
    def replay(v):
        m,ow,*_=metrics(v)
        official=evaluate_words(load_inputs(params|dict(H2_I=(v+sumw).reshape(r,c))),
                                np.concatenate((ow,tab[n:])),edges,bits)
        for k,k2 in (("E1_Ha","error_1"),("lambda_eff","lambda_eff"),("gap_Ha","E_gap")):
            assert abs(m[k]-official[k2])<2.e-8,(m,official)
        return official
    result=dict(scope=__doc__,hash=hashlib.sha256(a.archive.read_bytes()).hexdigest(),
        shape=[r,b,c],bits=bits,lambda_cap=lambda_cap,
        fixed_T=a.fixed_T,T_pass=a.T_pass,scored_Q=a.scored_Q,
        resource_prices_held_as_scenario=True,all_offset_certificate=bound,zero_offset_full_word_metrics=replay(zero),
        gap_fit_full_word_metrics=replay(gap_point),trained_offset_full_word_metrics=replay(current),
        minimization_success=bool(sol.success),trajectory=trace)
    print("verified word metrics",result["trained_offset_full_word_metrics"],flush=True)
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    np.savez_compressed(a.out.with_suffix(".npz"),effective_offset=current,one_body_words=metrics(current)[1])

if __name__=="__main__":
    main()
