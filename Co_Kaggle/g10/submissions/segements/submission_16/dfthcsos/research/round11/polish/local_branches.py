"""Finite FeMoCo b5 fixed-label branch screening with cached exact group objectives."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, eigvalsh
from dfthcsos.verify import evaluate_words
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from quantized_pursuit import read_target, fit_block
from joint_windows import bill, e2_change, gain, sha, table
from window_templates import resource_rows
from union_floor import floor


def projected_score(g, k, cap):
    """Same optimum as fit_block by projected Gram, plus condition guard."""
    s, l = eigh(g, check_finite=False)
    if s[0] <= max(s[-1] * 1e-10, 1e-14):
        return None  # Use stable SVD in near-degenerate cases.
    basis = l / np.sqrt(s)
    vals = np.maximum(eigvalsh(basis.T @ k @ basis, check_finite=False)[-cap:], 0)
    return float(vals @ vals)


def shortlists(words, f, w, x, residual, pair, edges, pool, num, mode):
    b, dim = words.shape
    rows = np.repeat(np.arange(b), dim)
    cols = np.tile(np.arange(dim), b)
    alt = words[rows].copy()
    alt[np.arange(len(alt)), cols] ^= 24
    u = reconstruct_u_vectors(alt / 16, edges)
    # Fast reject for pure physical sign changes or inactive Givens turns.
    old = reconstruct_u_vectors(words / 16, edges)
    shift2 = 2*np.maximum(0., 1 - np.square(np.sum(u*old[rows], axis=1)))
    keep = shift2 > 1e-12
    rows,cols,u = rows[keep],cols[keep],u[keep]
    if not len(rows): return rows,cols,np.empty((0,f.shape[1])),None
    delta = pair.feature(u) - f[rows]
    h = w[:,:len(x)] @ x
    rh = h @ residual
    linear = -4*np.einsum("ij,ij->i", delta, rh[rows])
    hit = np.argsort(linear, kind="stable")[:pool]
    rr,cc,delta = rows[hit],cols[hit],delta[hit]
    if mode == "finite":
        z = e2_change(residual,delta,h[rr],np.square(w[rr]).sum(axis=1))
    else:
        z = linear[hit]
    sel = np.argsort(z, kind="stable")[:num]
    return rr[sel],cc[sel],f[rr[sel]]+delta[sel],dict(
        shift_pool=len(hit), minimum_score=float(z.min()))


def optimize(words, f, basew, basex, res, cap, pair, edges, pool, num, beam, mode):
    b=len(f)
    rr,cc,ff,summary = shortlists(words,f,basew,basex,res-basex.T@basex,
                                  pair,edges,pool,num,mode)
    if not len(rr): return words,basew,basex,dict(tests=0, flips=0)
    stack=np.concatenate((f,ff))
    g=stack@stack.T
    k=(stack@res)@stack.T
    best=gain(res,basex)
    saved=()
    tests=0
    predictions={}
    def score(picks):
        nonlocal tests,best,saved
        key=tuple(sorted(picks))
        if key in predictions:return predictions[key]
        id=np.arange(b)
        for j in key:id[rr[j]]=b+j
        val=projected_score(g[np.ix_(id,id)],k[np.ix_(id,id)],cap)
        if val is None:val=fit_block(res,stack[id],cap)[0]
        tests+=1
        predictions[key]=val
        if val>best+1e-12:
            best=val;saved=key
        return val
    # A matched beam through up to 3 disjoint-row moves. The empty
    # incumbent remains the promotion comparator even at a deeper level.
    active=[()]
    for depth in (1,2,3):
        extensions=set()
        for state in active:
            present={int(rr[j]) for j in state}
            for j in range(len(rr)):
                if int(rr[j]) not in present:extensions.add(tuple(sorted((*state,j))))
        if not extensions:break
        active=sorted(extensions,key=lambda ix:(-score(ix),ix))[:beam]
    if not saved:return words,basew,basex,dict(tests=tests,flips=0,**summary)
    new=words.copy()
    for j in saved:new[rr[j],cc[j]]^=24
    checked,w,x=fit_block(res,pair.feature(reconstruct_u_vectors(new/16,edges)),cap)
    # Returned group is always the numerically stable exact SVD solution.
    np.testing.assert_allclose(checked,best,rtol=2e-7,atol=2e-9)
    if checked<gain(res,basex)+1e-12:return words,basew,basex,dict(tests=tests,flips=0,**summary)
    return new,w,x,dict(tests=tests,flips=len(saved),**summary)


def test():
    rng=np.random.default_rng(11639)
    for i in range(12):
        f=rng.normal(size=(6,19))
        r=rng.normal(size=(19,19));r=(r+r.T)/2
        q=projected_score(f@f.T,f@r@f.T,4)
        np.testing.assert_allclose(q,fit_block(r,f,4)[0],rtol=2e-13,atol=1e-12)
    f[1]=f[0]
    assert projected_score(f@f.T,f@r@f.T,4) is None
    print("Projected group score matches exact SVD; singular dictionaries use fallback.")


def run(a):
    t,pair,edges=read_target(a.s14)
    with np.load(a.seed,allow_pickle=False) as d:
        words=d["words"].copy(); w=d["w"].copy(); tab=d["templates"].copy()
        assert int(d["mask"])==7 and int(d["bits"])==5
    R,b,c=w.shape; n=pair.n
    words=words.reshape(R,b,n-1)
    inp, actual,u=table(w,words.reshape(-1,n-1),tab,edges,n)
    zg=w.transpose(0,2,1)@pair.feature(u)
    res=t.copy()
    for x in zg:res-=x.T@x
    e2=float(evaluate_words(inp,actual,edges,5)["error_2"])
    np.testing.assert_allclose(np.linalg.norm(res),e2,atol=2e-10)
    a.out.mkdir(parents=True,exist_ok=False)
    trace=[dict(sweep=0,error_2_ha=e2,forward_t=bill(actual))]
    for sweep in range(1,a.sweeps+1):
        saved=(words.copy(),w.copy(),zg.copy(),res.copy())
        gn=[]
        for j in (range(R) if sweep%2 else reversed(range(R))):
            oldg=zg[j].copy()
            res+=oldg.T@oldg
            f=pair.feature(reconstruct_u_vectors(words[j]/16,edges))
            _,ww,x=fit_block(res,f,c)
            assert gain(res,x)+1e-10>=gain(res,oldg)
            if a.mode!="weights":
                words[j],ww,x,inf=optimize(words[j],f,ww,x,res,c,pair,edges,a.pool,a.num,a.beam,a.mode)
                gn.append(inf)
            else: gn.append(dict(tests=0,flips=0))
            w[j]=ww
            zg[j].fill(0)
            zg[j,:len(x)]=x
            res-=x.T@x
        inp,actual,u=table(w,words.reshape(-1,n-1),tab,edges,n)
        tpass=bill(actual)
        e2=float(np.linalg.norm(res)); err=float(evaluate_words(inp,actual,edges,5)["error_2"])
        np.testing.assert_allclose(e2,err,atol=2e-10)
        assert e2<=trace[-1]["error_2_ha"]+1e-10
        record=dict(sweep=sweep,error_2_ha=e2,forward_t=tpass,
                    group_flips=[x["flips"] for x in gn],tests=sum(x["tests"] for x in gn))
        print(a.mode,record,flush=True)
        if tpass>a.cap:
            words,w,zg,res=saved
            break
        trace.append(record)
    inp,actual,u=table(w,words.reshape(-1,n-1),tab,edges,n)
    cards=resource_rows(actual,5,w.shape,compile=True)
    assert cards[0]["angle_T_pass"]==bill(actual)<=a.cap
    dst=a.out/"diagnostic.npz"
    np.savez_compressed(dst,u=u,w=w,bits=5,words=words,tree_edges=edges,
                        actual=actual,templates=tab,mask=7)
    f=floor(actual,edges,5,R*c,(n,pair.i,pair.j,pair.d,t))
    data=dict(scope="fixed FeMoCo word-only chemistry and exact emitted lookup, not a full score",
              mode=a.mode,s14_sha256=sha(a.s14),start_sha256=sha(a.seed),archive_sha256=sha(dst),
              cap=a.cap,pool=a.pool,shortlist=a.num,beam=a.beam,sweeps=a.sweeps,
              trace=trace,resources=cards,frozen_relaxed_floor=f)
    (a.out/"receipt.json").write_text(json.dumps(data,indent=2)+"\n")
    print(a.mode,"complete",trace[-1],f,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--s14",type=Path);p.add_argument("--seed",type=Path);p.add_argument("--out",type=Path)
    p.add_argument("--mode",choices=("weights","linear","finite"),default="finite")
    p.add_argument("--sweeps",type=int,default=3);p.add_argument("--pool",type=int,default=96)
    p.add_argument("--num",type=int,default=24);p.add_argument("--beam",type=int,default=3)
    p.add_argument("--cap",type=int,default=1245);p.add_argument("--test",action="store_true")
    a=p.parse_args()
    if a.test:test()
    else:run(a)
