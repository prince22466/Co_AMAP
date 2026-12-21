"""Simultaneous FeMoCo group augmentation with packed residual mode banks.

Uses only the fixed organizer molecular tensor and prior original R23 geometry.
Nothing here adjusts the official verifier or estimates a verified score.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, qr
from quantized_pursuit import read_target, quantize
from compact_lookup_frontier import score_card, dfs_dims
from unlock_sixth import sha
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from dfthcsos.verify import load_inputs, evaluate_words
from decoded_support import exact_support

INTERIM_CAP=3355599588.3155375/(1.851791184745198+3.)
FINAL_CAP=3355599588.3155375/30.


def sym(x):
    return .5*(x+x.T)


def grouped(s, m, size, method):
    """Fixed group counts; only residual-mode assignment is changed."""
    d=s@s
    d=d.reshape(len(s),-1)
    d/=np.linalg.norm(d,axis=1)[:,None]
    aff=d@d.T
    todo=list(range(len(s)))
    groups=[]
    for j in range(len(s)//size):
        ix=[todo.pop(0)]
        while len(ix)<size:
            if method=="affinity":
                # Spectral overlap of the physical covariance matrices.
                # This colors contributions with shared physical directions.
                w=m[ix]**2
                k=int(np.argmax((w@aff[np.ix_(ix,todo)])/w.sum()))
            elif method=="ordered":
                k=0
            else:
                raise ValueError(method)
            ix.append(todo.pop(k))
        groups.append(ix)
    return groups,aff


def choose_rows(s, vals, modes, edges, pair, width, bits, retained=None):
    records=[]
    for u in s:
        v,q=eigh(u,check_finite=False)
        records.append(q[:,np.argsort(np.abs(v))[-width:]].T)
    den=np.einsum("m,mij,mjk->ik",vals**2,s,s,optimize=True)
    records.append(eigh(sym(den),check_finite=False)[1][:,-width:].T)
    v,q=eigh(np.einsum("m,mij->ij",vals,s),check_finite=False)
    records.append(q[:,np.argsort(np.abs(v))[-width:]].T)
    records.append(np.eye(pair.n))
    vectors=np.concatenate(records)
    words, u=quantize(np.concatenate((vectors,-vectors)),edges,bits)
    count=len(vectors)
    ff=pair.feature(u[:count])
    np.testing.assert_allclose(ff,pair.feature(u[count:]),rtol=0,atol=2e-14)
    # Choose only a storage sign; neither direction changes the quadratic row.
    pop=np.array([i.bit_count() for i in range(1<<bits)])
    gauge=pop[words[count:]].sum(axis=1)<pop[words[:count]].sum(axis=1)
    stored=words[np.arange(count)+count*gauge]
    keep=np.sort(np.unique(np.round(ff,13),axis=0,return_index=True)[1])
    ff,stored=ff[keep],stored[keep]
    weighted=modes*vals[None,:]
    prior=float(np.square(vals).sum())
    bank=ff.copy()
    if retained is not None:
        _,sing,v=np.linalg.svd(retained,full_matrices=False)
        core=v[sing>sing[0]*2e-10]
        bank-=(bank@core.T)@core
    norm=np.einsum("ij,ij->i",bank,bank)
    qs=[]
    chosen=[]
    for k in range(width):
        numerator=np.square(bank@weighted).sum(axis=1)
        merit=np.divide(numerator,norm,out=np.full_like(norm,-1),where=norm>1e-12)
        i=int(np.argmax(merit))
        assert norm[i]>1e-12
        z=bank[i]/np.sqrt(norm[i])
        if qs:
            q=np.stack(qs)
            z-=q.T@(q@z)
            z/=np.linalg.norm(z)
        qs.append(z); chosen.append(i)
        bank-=np.outer(bank@z,z)
        norm=np.einsum("ij,ij->i",bank,bank)
    fraction=float(np.square(np.stack(qs)@weighted).sum()/prior)
    return stored[chosen],fraction


def capped_psd(x,c):
    v,U=eigh(sym(x),check_finite=False,subset_by_index=(max(0,len(x)-c),len(x)-1))
    use=v>1e-12
    if not np.any(use):
        return np.zeros((len(x),len(x))),np.empty((len(x),0))
    coeff=U[:,use]*np.sqrt(v[use])
    return coeff@coeff.T,coeff


def fit_union(t,f,w,sweeps,lock_groups=0):
    """Cyclic block PSD fit with exact cross-group interactions in compressed coordinates."""
    r,b,c=w.shape
    d=[np.linalg.svd(a,full_matrices=False) for a in f]
    # Remove numerical zeros only for the fit, not for support certification.
    d=[(u[:,s>s[0]*2e-10],s[s>s[0]*2e-10],v[s>s[0]*2e-10]) for u,s,v in d]
    v=[s[-1] for s in d]
    h=[sym((q@t)@q.T) for q in v]
    overlap=[[q@s.T for s in v] for q in v]
    z=[(s[:,None]*(u.T@wg)) for (u,s,_),wg in zip(d,w,strict=True)]
    D=[c0@c0.T for c0 in z]
    t2=float(np.vdot(t,t))
    def error():
        result=t2-2*sum(float(np.vdot(hi,Di)) for hi,Di in zip(h,D,strict=True))
        result+=sum(float(np.square(z[i].T@overlap[i][j]@z[j]).sum())*(1 if i==j else 2)
                    for i in range(r) for j in range(i+1))
        return float(np.sqrt(max(0.,result)))
    trace=[error()]
    for sweep in range(sweeps):
        for i in range(lock_groups,r):
            rest=h[i].copy()
            for j in range(r):
                if i==j: continue
                cross=overlap[i][j]@z[j]
                rest-=cross@cross.T
            D[i],z[i]=capped_psd(rest,c)
        trace.append(error())
    assert max(np.diff(trace),default=0.)<5e-9,trace
    ww=np.zeros_like(w)
    for i,((u,s,_),z0) in enumerate(zip(d,z,strict=True)):
        ww[i,:,:z0.shape[1]]=(u/s)@z0
    return ww,trace



def stock_pricing(actual,shape,bits):
    from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
    from compact_qrom import bit_table
    from prefix_dfs import anf_coefficients,output_basis
    from compact_lookup_frontier import mixed_count
    from rebase_lookup import quotient_rebase
    n=(len(actual)-1).bit_length()
    cards=[]
    for j in (3,4,5,6,7,8):
        for lo in (4,5,6):
            width,cache=dfs_dims(n,j*bits,lo,0)
            if width>128: continue
            costs=[]
            for d in batch_deltas(actual,j):
                tab,_,_=quotient_rebase(bit_table(d,bits),lo)
                a=anf_coefficients(output_basis(tab)[0])
                costs.append(int(cache+mixed_count(a,lo,0)))
            card=score_card(shape,bits,j,sum(costs),width,f"stock b{bits} quotient DFS", L=lo, per_batch_T=costs)
            card["interim_cap_at_lambda52_T_pass"]=int((INTERIM_CAP/(card["total_Q"]*52)-(card["total_T"]-2*sum(costs)))/2)
            card["interim_required_lambda_max"]=INTERIM_CAP/(card["total_Q"]*card["total_T"])
            cards.append(card)
    return sorted(cards,key=lambda x:x["proxy_lambda52"])


def support_floor(t,pair,words,edges,bits):
    support=exact_support(words.reshape(-1,words.shape[-1]),edges,bits)
    fp=(support[:,pair.i]&support[:,pair.j]).reshape(*words.shape[:2],-1)
    label=np.any(fp,axis=1)
    covered=label.T.astype(np.uint16)@label.astype(np.uint16)>0
    missing=np.where(covered,0,t)
    return float(np.linalg.norm(missing)),int(covered.sum()),np.sum(support,axis=1).tolist()


def union_floor(t,f):
    """Group-blind relaxed union span; enlarged by retaining all thin QR columns."""
    q=qr(f.reshape(-1,f.shape[-1]).T,mode="economic",check_finite=False)[0]
    h=(q.T@t)@q
    return float(np.sqrt(max(0.,float(np.vdot(t,t))-float(np.vdot(h,h)))))


def write(p,x):
    p.write_text(json.dumps(x,indent=2)+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("incumbent",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--groups",type=int,default=10)
    p.add_argument("--modes-per-group",type=int,default=4)
    p.add_argument("--sweeps",type=int,default=8)
    p.add_argument("--bits",type=int,help="new row precision at least as large as the seed")
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    t,pair,edges=read_target(args.s14)
    with np.load(args.incumbent,allow_pickle=False) as d:
        before={k:d[k] for k in d.files}
    w0=before["w"]; words=before["actual"]; r,b,c=w0.shape
    old_bits=int(before["bits"])
    bits=args.bits if args.bits is not None else old_bits
    assert old_bits<=bits<=10 and np.array_equal(before["tree_edges"],edges)
    assert np.all(words<(1<<old_bits))
    words=words<<(bits-old_bits)
    orbit=lambda a: reconstruct_u_vectors(a/(1<<(bits-1)),edges)
    old=words[pair.n:].reshape(r,b,-1)
    f0=pair.feature(orbit(words[pair.n:])).reshape(r,b,-1)
    x0=(w0.transpose(0,2,1)@f0).reshape(r*c,-1)
    residual=sym(t-x0.T@x0)
    ev=eigh(residual,eigvals_only=True,check_finite=False)
    lower=float(np.linalg.norm(ev[ev<0]))
    args_n=args.groups*args.modes_per_group
    mu,modes=eigh(residual,subset_by_index=(len(t)-args_n,len(t)-1),check_finite=False)
    mu,modes=mu[::-1],modes[:,::-1]
    assert mu[-1]>0
    s=pair.unpack(modes.T)
    base=float(np.linalg.norm(residual))
    receipt=dict(source_sha256=sha(args.s14),input_sha256=sha(args.incumbent),seed_shape=w0.shape,
         incumbent_E2_Ha=base,additive_locked_PSD_floor_Ha=lower,incumbent_positive_residual_norm_Ha=float(np.linalg.norm(ev[ev>0])),
         residual_mode_eigenvalues_Ha=mu.tolist(),groups=args.groups,modes_per_group=args.modes_per_group,precision_bits=bits,
         interim_cost_cap=INTERIM_CAP,final_cost_cap=FINAL_CAP,arms={})
    print("negative spectral floor",lower,"E2",base,"bank projection norm",np.linalg.norm(mu),flush=True)
    for method in ("frozen","ordered","affinity"):
        if method=="frozen":
            new_words=old
            ww=w0
            details=[]
        else:
            ix,aff=grouped(s,mu,args.modes_per_group,method)
            details=[]; new=[]
            for ind in ix:
                rr,frac=choose_rows(s[ind],mu[ind],modes[:,ind],edges,pair,b,bits)
                new.append(rr)
                details.append(dict(residual_modes=ind,weighted_coverage=frac,
                                    mean_pair_affinity=float(np.mean(aff[np.ix_(ind,ind)][np.triu_indices(len(ind),1)]))))
            new_words=np.concatenate((old,np.asarray(new)),axis=0)
            ww=np.concatenate((w0,np.zeros((len(new),b,c))),axis=0)
        shape=ww.shape
        actual=np.concatenate((words[:pair.n],new_words.reshape(-1,len(edges))),axis=0)
        u=orbit(actual[pair.n:]).reshape(*shape[:2],-1)
        f=pair.feature(u)
        floor,covered,support=support_floor(t,pair,new_words,edges,bits)
        room=union_floor(t,f)
        cards=stock_pricing(actual,shape,bits)
        print(method,"shape",shape,"floors",floor,room,"price",cards[0],flush=True)
        if method=="frozen":
            warm=ww
            entry=[]
        else:
            # One equal new-only injection sweep for both augmented arms,
            # followed by full-bank coefficient adaptation for all arms.
            warm,entry=fit_union(t,f,ww,1,lock_groups=r)
        w,trace=fit_union(t,f,warm,args.sweeps)
        obj=load_inputs(dict(U=u,W=w,H2_I=w.sum(axis=1),H1_I=np.array(0.),
                             Hsym_lower=np.zeros(pair.n*(pair.n+1)//2)))
        e2=evaluate_words(obj,actual,edges,bits)["error_2"]
        assert abs(e2-trace[-1])<2e-8, (e2,trace)
        fitted=(w.transpose(0,2,1)@f).reshape(-1,t.shape[0])
        fn=args.out/f"{method}.npz"
        np.savez_compressed(fn,actual=actual,u=u,w=w,bits=bits,tree_edges=edges,words=new_words)
        receipt["arms"][method]=dict(E2_Ha=e2,sha256=sha(fn),shape=shape,
                joint_trace_Ha=trace,locked_augmentation_trace_Ha=entry,
                packed_union_span_floor_Ha=room,symbolic_support_floor_Ha=floor,
                packed_pairs_covered_count=covered,
                mean_physical_support_per_new_row=None if method=="frozen" else float(np.mean(support[r*b:])),
                fitted_rank=int(np.linalg.matrix_rank(fitted,tol=1e-8)),geometry=details,
                resource_prices=cards,
                official_gate_pass=bool(e2<=.02),
                interim_lambda52_scenario_pass=bool(cards[0]["proxy_lambda52"]<=INTERIM_CAP),
                final_lambda52_scenario_pass=bool(cards[0]["proxy_lambda52"]<=FINAL_CAP))
        write(args.out/"receipt.json",receipt)
        print(method,"E2",e2,"locked",entry,"joint",trace,"rank",receipt["arms"][method]["fitted_rank"],flush=True)


if __name__=="__main__":
    main()
