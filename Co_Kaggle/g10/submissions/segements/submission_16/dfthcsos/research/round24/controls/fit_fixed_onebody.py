"""Refit native FeMoCo offsets against the exact, fixed one-body word grid.

The two-body Gram and all submitted words are frozen. Minimize exact E1
within the round resource cap, verified after optimization.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize, linear_sum_assignment
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from dfthcsos.verify import load_inputs, evaluate_words
from quantized_pursuit import PairBasis

CAP = 3355599588.3155375/(1.851791184745198+3.)
STRENGTH=(1.e-5,1.e-3,1.e-1)


def model(base, x, f, u1, pair, const, absw, sumw, a):
    h = base - a@x
    ev,evec=eigh(pair.unpack(h),check_finite=False)
    rr,cc=linear_sum_assignment(-np.abs(u1@evec))
    reconstructed=ev[cc]@f[rr]
    residual=h-reconstructed
    exact=pair.feature(evec.T)
    local= residual-(f[rr]@residual)@exact[cc]
    e2=float(residual@residual)
    egrad=-2*x@local
    gap=const+np.sum(np.abs(ev)-ev)+.5*a@a
    ll=np.abs(ev).sum()+.25*np.sum((absw+np.abs(a+sumw))**2)
    if not 0<gap<2*ll:
        # Restrict to the physical connected region of this molecular fit.
        return e2,egrad,1.e6,np.zeros_like(egrad),gap
    eff=np.sqrt(gap*(2*ll-gap))
    gg=a+2*x@exact[ev<0].sum(axis=0)
    lg=-x@(np.sign(ev)@exact)+.5*(absw+np.abs(a+sumw))*np.sign(a+sumw)
    eg=((ll-gap)*gg+gap*lg)/eff
    return e2,egrad,eff,eg,gap


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--total-T",type=int,required=True);p.add_argument("--total-Q",type=int,required=True)
    opt=p.parse_args()
    d=dict(np.load(opt.archive,allow_pickle=False)); ip=load_inputs(opt.archive); ref=ip.ref
    ww=ip.w; n=ip.num_orbitals; pair=PairBasis(n)
    bits=int(d["bits"]); words=d["angle_words"]; edges=d["tree_edges"]
    z=reconstruct_u_vectors(words/(1<<(bits-1)),edges)
    z/=np.linalg.norm(z,axis=1)[:,None]
    u1=z[:n]; f=pair.feature(u1)
    x=(ww.transpose(0,2,1)@pair.feature(z[n:].reshape(*ww.shape[:2],n))).reshape(-1,len(pair.i))
    M=ref["oei"]-0.5*np.einsum("prrq->pq",ref["tei"])-.5*ref["electrons"]*ip.S+ip.beta_1*np.eye(n)
    base=M[pair.i,pair.j]*pair.d
    const=ip.energy_upper-ref["ecore"]+ref["electrons"]*ip.beta_1
    absw=np.abs(ww).sum(axis=1).ravel();sumw=ww.sum(axis=1).ravel()
    initial=ip.W.ravel()
    scale=opt.total_T*opt.total_Q
    lc=CAP/scale
    fn=lambda a:model(base,x,f,u1,pair,const,absw,sumw,a)
    def audit(a):
        e,_,l,_,g=fn(a)
        return dict(error_1_Ha=np.sqrt(e),lambda_eff=float(l),
                    gap_Ha=float(g),conditional_cost=float(l*scale))
    direct=lambda a:evaluate_words(load_inputs(d|dict(H2_I=(a+sumw).reshape(ip.W.shape))),words,edges,bits)
    start_measured=direct(initial); initial_audit=audit(initial)
    assert abs(initial_audit["error_1_Ha"]-start_measured["error_1"])<1.e-9
    assert abs(initial_audit["lambda_eff"]-start_measured["lambda_eff"])<1.e-9
    v=np.random.default_rng(42).standard_normal(len(initial));v/=np.linalg.norm(v)
    # Choose a small step below any expected eigenvalue crossing.
    eps=5.e-7
    test0=initial+np.random.default_rng(411).normal(scale=1.e-3,size=len(initial))
    e,ge,l,gl,g=fn(test0); a,b=fn(test0+eps*v),fn(test0-eps*v)
    np.testing.assert_allclose((a[0]-b[0])/(2*eps),ge@v,rtol=3.e-4,atol=2.e-8)
    np.testing.assert_allclose((a[2]-b[2])/(2*eps),gl@v,rtol=3.e-4,atol=2.e-8)
    print("start",initial_audit,"cap",lc,flush=True)
    trials=[]
    best=(initial_audit["error_1_Ha"],initial.copy())
    for weight in STRENGTH:
        def fun(a):
            e,eg,l,lg,g=fn(a)
            penalty=max(0.,l-(lc-.05)); d=a-initial
            return float(e+weight*penalty**2+1.e-5*(d@d)), eg+2*weight*penalty*lg+2.e-5*d
        result=minimize(fun,best[1],method="L-BFGS-B",jac=True,
                        options=dict(maxiter=70,ftol=1.e-12,gtol=1.e-9))
        # Control trace: keep only estimates with measured physical gap and
        # exact normalization inside budget; no promotion from optimizer loss.
        for alpha in (1.,.75,.5,.25):
            test=initial+alpha*(result.x-initial)
            m=audit(test)
            ok=m["lambda_eff"]<=lc and m["gap_Ha"]>3.914898
            trials.append(dict(weight=weight,interpolation=alpha,
                               steps=int(result.nit),admitted=bool(ok),**m))
            if ok and m["error_1_Ha"]<best[0]:
                best=(m["error_1_Ha"],test)
        print("weight",weight,"last",audit(result.x),"best",audit(best[1]),flush=True)
    valid=direct(best[1])
    assert abs(valid["error_1"]-best[0])<1.e-9 and abs(valid["error_2"]-start_measured["error_2"])<1.e-9
    out=dict(archive_sha256=hashlib.sha256(opt.archive.read_bytes()).hexdigest(),
             exact_word_table_unchanged=True,starting_word_metrics=start_measured,
             fitted_word_metrics=valid,lambda_eff_cap=lc,conditional_cost=valid["lambda_eff"]*scale,
             scoped_to_compiler_price_of_fixed_words=True,trials=trials)
    opt.out.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    np.savez_compressed(opt.out.with_suffix(".npz"),**(d|dict(H2_I=(best[1]+sumw).reshape(ip.W.shape))))
    print(valid,flush=True)
if __name__=="__main__":
    main()
