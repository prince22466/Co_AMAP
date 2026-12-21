"""Preserve an E1 numerical pass while recovering physical cost headroom."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from polish_e1 import Physical, hash_file, CAP


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path);p.add_argument("earlier",type=Path)
    p.add_argument("out",type=Path);p.add_argument("--target-E1",type=float,default=.0198)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    ph=Physical(a.archive)
    ex=Physical(a.earlier)
    np.testing.assert_array_equal(ph.p.w,ex.p.w)
    np.testing.assert_array_equal(ph.seed_words[ph.n:],ex.seed_words[ph.n:])
    np.testing.assert_array_equal(ph.edges,ex.edges)
    w=ph.seed_words;t=a.target_E1
    initial=ph.audit(ph.seed_a,w)
    assert initial["error_1"]<t<=.020
    traces=[]
    def admit(v):
        diag=ph.stats(v,w); near=diag["E1_Ha"]<=t
        return diag, near and diag["gap_Ha"]>3.914898 and diag["Lambda"]>49.
    best=ph.seed_a.copy(); current=admit(best)[0]
    for f in np.linspace(0,1,65):
        v=ph.seed_a+f*(ex.seed_a-ph.seed_a)
        diag,ok=admit(v)
        if ok and diag["lambda_eff"]<current["lambda_eff"]:
            best,current=v,diag
    anchor=current.copy()
    for penalty in (1.e4,1.e5,1.e6):
        def fn(v):
            e,eg,la,lg=ph.stats(v,w,True)
            err=np.sqrt(max(0.,e));h=max(0.,err-(t-.0001))
            reg=v-ph.seed_a
            return la+penalty*h*h+1.e-5*(reg@reg),lg+penalty*(h/max(1.e-16,err))*eg+2.e-5*reg
        r=minimize(fn,best,method="L-BFGS-B",jac=True,
                   options=dict(maxiter=92,gtol=1.e-9,ftol=1.e-13))
        ip,lp=best,current
        for f in (1.,.75,.5,.25,.125):
            v=ip+f*(r.x-ip)
            diag,ok=admit(v)
            if ok and diag["lambda_eff"]<lp["lambda_eff"]:
                best,current=v,diag
                break
        traces.append(dict(penalty=penalty, iterations=int(r.nit),
                            unprojected=ph.stats(r.x,w), accepted=current.copy()))
        print(traces[-1],flush=True)
    v=ph.audit(best,w)
    assert v["error_1"]<=t and v["error_2"]==initial["error_2"]
    assert abs(v["lambda_eff"]-current["lambda_eff"])<1.e-9
    dst=a.out/"margin.npz";np.savez_compressed(dst,**ph.word_shift(best,w))
    result=dict(seed_sha256=hash_file(a.archive),earlier_sha256=hash_file(a.earlier),
        candidate_sha256=hash_file(dst),maximum_E1_Ha=t,
        initial_metrics=initial,matched_interpolation=anchor,final_metrics=v,trace=traces,
        no_lookup_change=True,scope="One-body shift refinement; identical circuit/words to seed.")
    (a.out/"receipt.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(v,flush=True)

if __name__=="__main__":
    main()
