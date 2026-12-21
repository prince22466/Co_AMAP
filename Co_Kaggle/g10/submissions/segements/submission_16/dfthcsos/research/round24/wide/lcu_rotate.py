"""Lossless FeMoCo channel-coordinate rotations, optimizing molecular LCU norm."""
import argparse
import json
from pathlib import Path
import numpy as np
from dfthcsos.verify import load_inputs, evaluate_words
from dfthcsos.scoreinfra.dfthc_math import reconstruct_x, lambda_h2, build_h1_prime
from teacher_union import sha, costs


def objective2(a,b,t):
    c,s=np.cos(t),np.sin(t)
    return float(np.abs(c*a+s*b).sum()**2+np.abs(c*b-s*a).sum()**2)


def best_angle(a,b):
    # The objective is invariant under quarter turns (signed permutation).
    # All sign changes of both rotated vectors partition one exact period.
    bound=np.r_[0.,np.mod(np.arctan2(-a,b),np.pi/2),np.mod(np.arctan2(b,a),np.pi/2),np.pi/2]
    bound=np.sort(np.unique(bound))
    m=(bound[1:]+bound[:-1])/2
    cs=np.cos(m)[:,None];sn=np.sin(m)[:,None]
    s1=np.sign(a*cs+b*sn);s2=np.sign(b*cs-a*sn)
    aw,bw,cv,dv=s1@a,s1@b,s2@b,-s2@a
    val0=(aw*aw+bw*bw+cv*cv+dv*dv)/2
    co=(aw*aw-bw*bw+cv*cv-dv*dv)/2
    si=aw*bw+cv*dv
    slow=np.mod((np.arctan2(si,co)+np.pi)/2,np.pi)
    # Minimum is an enclosed stationary point or one of the endpoints.
    angles=np.concatenate((bound[:-1],bound[1:],slow))
    vals=np.concatenate([val0+co*np.cos(2*t)+si*np.sin(2*t) for t in (bound[:-1],bound[1:],slow)])
    vals[-len(slow):][(slow<bound[:-1])|(slow>bound[1:])]=np.inf
    return float(angles[np.argmin(vals)])


def rotate(w,offset,sweeps,seed):
    r,b,c=w.shape
    # Augment with native LCU identity coefficient b_W. Rotate it too.
    a=np.concatenate((w,(offset+w.sum(axis=1))[:,None,:]),axis=1)
    rng=np.random.default_rng(seed)
    xx,yy=np.tril_indices(c,-1)
    report=[]
    for step in range(sweeps):
        n=0
        for g in range(r):
            for ix in rng.permutation(len(xx)):
                i,j=int(xx[ix]),int(yy[ix])
                x,y=a[g,:,i].copy(),a[g,:,j].copy()
                if not x.any() or not y.any():
                    continue
                angle=best_angle(x,y)
                if objective2(x,y,angle)<objective2(x,y,0.)-1e-14:
                    s,cc=np.sin(angle),np.cos(angle)
                    a[g,:,i]=cc*x+s*y
                    a[g,:,j]=cc*y-s*x
                    n+=1
        report.append({"sweep":step+1,"accepted_pair_rotations":n,
                       "lambda_h2":float(np.square(np.abs(a).sum(axis=1)).sum()/4)})
    wn=a[:,:b].copy()
    on=a[:,b]-wn.sum(axis=1)
    return wn,on,report


def main():
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument("archive",type=Path);q.add_argument("shift",type=Path)
    q.add_argument("price",type=Path);q.add_argument("arm");q.add_argument("out",type=Path)
    q.add_argument("--sweeps",type=int,default=3);q.add_argument("--seed",type=int,default=7625)
    q.add_argument("--reprice",action="store_true")
    a=q.parse_args()
    d=np.load(a.archive,allow_pickle=False); s=np.load(a.shift,allow_pickle=False)
    r,b,c=d["w"].shape;n=d["u"].shape[-1]
    w,off=d["w"],s["effective_offset"].reshape(r,c)
    u,first,tree,bits=d["u"],s["one_body_words"],d["tree_edges"],int(d["bits"])
    w1,o1,report=rotate(w,off,a.sweeps,a.seed)
    words=np.concatenate((first,d["actual"][n:]))
    row=json.loads(a.price.read_text())["arms"][a.arm]
    assert sha(a.archive)==row["archive_sha256"]
    card=row["resources"][0]
    def check(w,o):
        raw=load_inputs(dict(U=u,W=w,H2_I=o+w.sum(axis=1),H1_I=np.array(0.),
                             Hsym_lower=np.zeros(n*(n+1)//2)))
        assert np.allclose(raw.W,o,atol=2e-14,rtol=0.)
        x=reconstruct_x(u,w)
        h=build_h1_prime(raw.ref["h1_thc"],raw.S,raw.beta_1,raw.ref["electrons"],o,x)
        m=evaluate_words(raw,words,tree,bits)
        m={k:(bool(x) if k=="gap_in_domain" else float(x)) for k,x in m.items()}
        return x,h,m
    x,h,old=check(w,off);y,z,new=check(w1,o1)
    gram=lambda t: t.reshape(r*c,-1).T@t.reshape(r*c,-1)
    drift=float(np.linalg.norm(gram(x)-gram(y)))
    h1_drift=float(np.linalg.norm(h-z))
    assert drift<1e-10 and h1_drift<1e-10
    for k in ("error_1","error_2","E_gap"):
        assert abs(old[k]-new[k])<1e-9,(k,old[k],new[k])
    factor=card["total_T"]*card["total_Q"]
    out=dict(archive_sha256=sha(a.archive),shift_sha256=sha(a.shift),price_archive_sha256=sha(a.price),
        unchanged_circuit_shape=[r,b,c],brots=bits,readout="Exact molecular word metrics, still failed chemistry.",
        reconstructed_Gram_drift_Ha=drift,h1_prime_drift_Ha=h1_drift,
        fixed_angle_T=card["angle_T_pass"],held_diagnostic_total_Q=card["total_Q"],
        held_diagnostic_total_T=card["total_T"],held_cost_disclaimer="Assumes the earlier one-body word pricing; the newly fitted first 76 words must be recompiled.",
        before_lambda_H2=lambda_h2(w,off),after_lambda_H2=lambda_h2(w1,o1),
        fixed_expression_trajectory=report,before=old,after=new,
        conditional_held_bill_before=old["lambda_eff"]*factor,
        conditional_held_bill_after=new["lambda_eff"]*factor)
    if a.reprice:
        actual=costs(words,(r,b,c),bits)[0]
        price=actual["total_T"]*actual["total_Q"]
        out.update(resources=[actual],recompiled_word_cost_before=old["lambda_eff"]*price,
                   recompiled_word_cost_after=new["lambda_eff"]*price)
    print(json.dumps(out,indent=2),flush=True)
    a.out.mkdir(parents=True,exist_ok=False)
    f=a.out/"chart.npz"
    np.savez_compressed(f,bits=bits,actual=words,u=u,w=w1,tree_edges=tree,
                       angle_words=words,U=u,W=w1,H2_I=o1+w1.sum(axis=1),
                       H1_I=np.array(0.),Hsym_lower=np.zeros(n*(n+1)//2))
    out["optimized_archive_sha256"]=sha(f)
    (a.out/"receipt.json").write_text(json.dumps(out,indent=2)+"\n")

if __name__=="__main__":
    main()
