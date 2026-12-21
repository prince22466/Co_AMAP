"""Fixed FeMoCo b6 diagnostic of ancestor-closed orbital support."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from compact_integer import chart, group_value_gradient, exact_loss
from quantized_pursuit import fit_block, read_target
from check_compact_words import screen
from compact_lookup_frontier import case, dfs_dims, mixed_count
from banked_anf import anf_coefficients, output_basis
from compact_qrom import bit_table
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas


def choose(weights,edges,size):
    """Max weight connected support of exactly size vertices containing root."""
    children=[[] for _ in weights]
    for p,q in edges:
        children[p].append(q)
    def visit(i):
        d={1:(float(weights[i]),1<<int(i))}
        for j in children[i]:
            sub=visit(j)
            nd=d.copy()
            for a,(x,ix) in d.items():
                for b,(y,iy) in sub.items():
                    if a+b<=size and (a+b not in nd or x+y>nd[a+b][0]):
                        nd[a+b]=x+y,ix|iy
            d=nd
        return d
    chosen=visit(0)[size][1]
    return np.array([bool(chosen&(1<<i)) for i in range(len(weights))])


def fit(t,pair,edges,bits,saved_words,old_w,mask,sweeps):
    unit=np.pi/(1<<(bits-1)); mod=1<<bits
    words=np.where(mask[:,None,:],saved_words,0)
    u=chart(words.reshape(-1,words.shape[-1])*unit,edges,pair.n)[0].reshape(len(words),words.shape[1],pair.n)
    w=old_w.copy()
    x=w.transpose(0,2,1)@pair.feature(u)
    xx=x.reshape(-1,x.shape[-1])
    residual=t-xx.T@xx
    trace=[float(np.linalg.norm(residual))]
    for _ in range(sweeps):
        for r in range(len(words)):
            residual+=x[r].T@x[r]
            gain,best_w,best_x=fit_block(residual,pair.feature(u[r]),w.shape[2])
            best_word,best_u=words[r],u[r]
            _,grad=group_value_gradient(words[r]*unit,pair,edges,best_w,residual)
            grad[:,~mask[r]]=0.
            if np.any(grad):
                starts=[np.rint(-k*grad/np.max(np.abs(grad))).astype(np.int64) for k in (1,2,4,8)]
                per=np.zeros_like(words[r]); row=np.arange(len(grad)); arg=np.argmax(np.abs(grad),axis=1)
                per[row,arg]=-np.sign(grad[row,arg]).astype(np.int64)
                single=np.zeros_like(words[r]); ij=np.unravel_index(np.argmax(np.abs(grad)),grad.shape)
                single[ij]=-int(np.sign(grad[ij]))
                for delta in [*starts,per,single]:
                    new_word=(words[r]+delta)%mod
                    new_u=chart(new_word*unit,edges,pair.n)[0]
                    val,new_w,new_x=fit_block(residual,pair.feature(new_u),w.shape[2])
                    if val>gain+1e-12:
                        gain,best_w,best_x,best_word,best_u=val,new_w,new_x,new_word,new_u
            old_gain=2*np.sum((x[r]@residual)*x[r])-np.square(x[r]@x[r].T).sum()
            if gain+1e-10>=old_gain:
                words[r],u[r],w[r]=best_word,best_u,best_w
                x[r].fill(0.); x[r,:len(best_x)]=best_x
            residual-=x[r].T@x[r]
        tr=float(np.linalg.norm(residual))
        np.testing.assert_allclose(tr,exact_loss(t,pair,u,w),atol=5e-10,rtol=5e-10)
        if tr>trace[-1]+1e-9: raise ArithmeticError("nonmonotone fit")
        trace.append(tr)
    assert not np.any(np.where(mask[:,None,:],0,words))
    return words,u,w,trace


def counts(path):
    j,l,k=7,6,0
    shape,bits,w,g,err,metrics=case(path)
    n=(len(g)-1).bit_length()
    q,over=dfs_dims(n,bits*j,l,k)
    count_mixed=0; slots=0
    for batch in batch_deltas(g,j):
        f=anf_coefficients(output_basis(bit_table(batch,bits))[0])
        count_mixed+=mixed_count(f,l,k)
        slots+=1
    return dict(angle_T_pass=count_mixed+over*slots,angle_width=q,mixed_t=count_mixed,
                cache_t=over*slots,E2_ha=metrics["error_2"])


def check():
    edges=np.array([[0,1],[0,2],[1,3],[2,4]])
    weights=np.array([1.,0.,1.,9.,3.])
    np.testing.assert_array_equal(choose(weights,edges,3),[True,True,False,True,False])
    bits=6; words=np.array([[7,0,3,0]])
    v=chart(words*np.pi/32,edges,len(weights))[0]
    np.testing.assert_array_equal(v[:,[2,4]],0.)
    print("tree DP and exactly zero omitted branches passed")


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--source",type=Path)
    a.add_argument("--seed",type=Path)
    a.add_argument("--out",type=Path)
    a.add_argument("--size",type=int,default=64)
    a.add_argument("--sweeps",type=int,default=2)
    a.add_argument("--arm",choices=("control","local","common","random"),default="local")
    a.add_argument("--selftest",action="store_true")
    args=a.parse_args()
    if args.selftest: return check()
    t,pair,edges=read_target(args.source)
    with np.load(args.seed,allow_pickle=False) as dat:
        u,w,bits,words=(dat[k] for k in ("u","w","bits","words")); bits=int(bits)
        np.testing.assert_array_equal(edges,dat["tree_edges"])
    importance=np.einsum("rbj,rb->rj",u*u,np.square(w).sum(axis=2))
    if args.arm=="control":
        vertex=np.ones((len(u),pair.n),bool)
    elif args.arm=="common":
        v=choose(importance.sum(axis=0),edges,args.size)
        vertex=np.repeat(v[None,:],len(u),axis=0)
    else:
        if args.arm=="random":
            importance=np.random.default_rng(7446).random(importance.shape)
        vertex=np.array([choose(p,edges,args.size) for p in importance])
    mask=vertex[:,edges[:,1]]
    assert np.all(mask<=vertex[:,edges[:,0]])
    nw,nu,neww,trace=fit(t,pair,edges,bits,words,w,mask,args.sweeps)
    assert np.max(np.abs(np.where(vertex[:,None,:],0.,nu)))<1e-15
    args.out.mkdir(parents=True,exist_ok=False)
    path=args.out/"diagnostic_seed.npz"
    np.savez_compressed(path,u=nu,w=neww,bits=bits,words=nw,tree_edges=edges)
    official=screen(path); np.testing.assert_allclose(official["metrics"]["error_2"],trace[-1],rtol=1e-10,atol=1e-10)
    r=dict(scope="FeMoCo word-only support diagnostic, no full verifier score",shape=list(w.shape),bits=bits,
           arm=args.arm,support=int(vertex[0].sum()),sweeps=args.sweeps,trajectory=trace,
           mean_orbital_nonzero=float((np.abs(nu)>1e-14).sum(axis=2).mean()),
           fraction_zero_angle_words=float(np.mean(nw==0)),
           frozen_word_count=int(np.sum(~mask))*u.shape[1],
           source_sha256=hashlib.sha256(args.seed.read_bytes()).hexdigest(),
           chemistry=official,lookup=counts(path))
    np.testing.assert_allclose(r["lookup"]["E2_ha"],trace[-1],rtol=1e-10,atol=1e-10)
    (args.out/"support-receipt.json").write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    print(json.dumps(r))


if __name__=="__main__":
    main()
