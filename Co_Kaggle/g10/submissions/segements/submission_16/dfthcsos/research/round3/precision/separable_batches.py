"""Fit differential FeMoCo word tables with high-address-only low bit lanes.

For adjacent batches, equalizing an angle's parity saves an entire XOR
table output without requiring both angles to be even. Discrete projected
moves use the same fixed molecular tensor and verifier precision as the seed.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import numpy as np

from alternate_quant import report, coefficient_polish
from angle_screen import Problem, to_angles
from angle_gauge import gauge_words
from compact_refine import State, angle_pullback
from dfthcsos.verify import evaluate_words, passes_accuracy
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas


def parity_pair(words, i, j, grad, curv, bits, target):
    rows = np.flatnonzero(((words[:, i] ^ words[:, j]) & 1) != target)
    if not len(rows):
        return words.copy(), 0.0, 0
    step = np.pi / (1 << (bits - 1))
    costs = (curv[np.ix_(rows,[i,j])]*step**2
             - np.abs(grad[np.ix_(rows,[i,j])])*step)
    opt = np.argmin(costs,axis=1)
    cs = np.where(opt,j,i)
    updated=words.copy()
    updated[rows,cs] = (updated[rows,cs] + np.where(grad[rows,cs]<0,1,-1)) % (1<<bits)
    return updated, float(costs[np.arange(len(rows)),opt].sum()), len(rows)


def fit_target(p, w, grad, curv, i, j, nbits, block):
    parity=(w[:,i]^w[:,j])&1
    step=np.pi/(1<<(nbits-1))
    v=np.min(curv[:,[i,j]]*step**2-np.abs(grad[:,[i,j]])*step,axis=1)
    addr=p.n+np.arange(len(w))
    g=addr//block
    n=(p.n+len(w)+block-1)//block
    cost_if_zero=np.bincount(g,weights=v*parity,minlength=n)
    cost_if_one=np.bincount(g,weights=v*(1-parity),minlength=n)
    z=(cost_if_one<cost_if_zero).astype(np.int64)
    # All official address padding words are zero. Do not assign 1 to an
    # unfinished final block, otherwise its mixed part would not vanish.
    if (p.n+len(w))%block: z[-1]=0
    return z, float(np.where(z,cost_if_one,cost_if_zero).sum())


def one_body(p, e, bits, x, pairs, block):
    vs=p.spectral_one(x)
    turns=to_angles(vs,e,short=True)*(1<<(bits-1))/np.pi
    w=np.rint(turns).astype(np.int64)
    pack=np.einsum("rc,rck->k",p.inputs.W,x,optimize=True)/p.scale
    h1=p.h1 - 0.5*p.inputs.ref["electrons"]*p.inputs.S + p.inputs.beta_1*np.eye(p.n)-p.unpack(pack[None]*p.scale)[0]
    eigen=np.einsum("ij,jk,ik->i",vs,h1,vs)
    for i,j,h in pairs:
        u=p.vectors(w%(1<<bits),e,bits)
        resid=u.T@(eigen[:,None]*u)-h1
        adj=4*eigen[:,None]*(u@resid)
        masses,(grad,)=angle_pullback(e,w%(1<<bits),bits,u,adj)
        curv=2*eigen[:,None]**2*masses
        w=parity_pair(w,i,j,grad,curv,bits,h[np.arange(len(w))//block])[0]
    return w % (1<<bits)


def gauge_with_parity(words, e, bits, pairs, block):
    """Preserve exact projector gauge and put low bits back only in dead rotations."""
    before=words
    words,error=gauge_words(before,e,bits)
    live=np.zeros((len(words),len(e)+1),dtype=bool)
    live[:,0]=True
    dead=np.zeros_like(words,dtype=bool)
    q=1<<(bits-2)
    for k,(p,c) in enumerate(e):
        dead[:,k]=~live[:,p]
        live[:,c]=live[:,p] & (words[:,k]!=0)
        live[:,p] &= (words[:,k]!=q) & (words[:,k]!=3*q)
    for i,j,h in pairs:
        exp=h[np.arange(len(words))//block]
        obs=(words[:,i]^words[:,j])&1
        rows=np.flatnonzero(obs!=exp)
        if not len(rows): continue
        if not np.all(dead[rows,i]|dead[rows,j]):
            raise ArithmeticError("Gauge changed parity of two live rotations")
        cols=np.where(dead[rows,i],i,j)
        words[rows,cols] ^= 1
    if np.any(((words>>(bits-1))^(words>>(bits-2)))&1):
        raise ArithmeticError("Top-bit gauge not preserved")
    return words,error


def score(p, e, bits, w, pairs, batch, block):
    x=p.packed_x(p.vectors(w,e,bits))
    one=one_body(p,e,bits,x,pairs,block)
    allwords,gauge_err=gauge_with_parity(np.concatenate((one,w)),e,bits,pairs,block)
    deltas=batch_deltas(allwords,batch)
    for i,j,h in pairs:
        exp=h[np.arange(len(allwords))//block]
        obs=deltas[j//batch,:,j%batch]&1
        if not np.array_equal(exp,obs): raise ArithmeticError("High-address-only parity broken")
        if len(allwords)%block and h[-1]: raise ArithmeticError("Padding parity invalid")
    return evaluate_words(p.inputs,allwords,e,bits), allwords, gauge_err


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("source",type=Path); a.add_argument("out",type=Path)
    a.add_argument("--bits",type=int,default=11); a.add_argument("--batch",type=int,default=3)
    a.add_argument("--attempts",type=int,default=8); a.add_argument("--max-pairs",type=int,default=6)
    a.add_argument("--polish",type=int,default=8)
    a.add_argument("--low-address-bits",type=int,default=6)
    q=a.parse_args(); q.out.mkdir(exist_ok=False,parents=True)
    block=1<<q.low_address_bits
    p=Problem(q.source); n=p.n; bits=q.bits
    digest=hashlib.sha256(q.source.read_bytes()).hexdigest()
    e=p.data["tree_edges"]; w=p.data["angle_words"][n:]
    report(phase="source",source=q.source.name,source_sha256=digest,bits=bits,shape=list(p.w.shape),
           metrics=evaluate_words(p.inputs,p.data["angle_words"],e,bits))
    used=set(); pairs=[]; fail=set()
    block_id=(p.n+np.arange(len(w)))//block
    for trial in range(1,q.attempts+1):
        state=State(p,e,w,bits)
        grad,hess=state.grad()
        choices=[]
        for i in range(w.shape[1]-q.batch):
            j=i+q.batch
            if (i,j) in fail or i in used or j in used: continue
            h,risk=fit_target(p,w,grad,hess,i,j,bits,block)
            choices.append((risk,i,j,h))
        if not choices: break
        risk,i,j,h=min(choices,key=lambda v:v[:3])
        z,actual_risk,nchanged=parity_pair(w,i,j,grad,hess,bits,h[block_id])
        if abs(actual_risk-risk)>1e-10: raise ArithmeticError("Block fit cost drift")
        trial_pairs=pairs+[(i,j,h)]
        describe=[(i,j,np.flatnonzero(h).tolist()) for i,j,h in trial_pairs]
        metrics, allwords, gauge_err=score(p,e,bits,z,trial_pairs,q.batch,block)
        report(phase="parity",trial=trial,changed_two_body_rows=nchanged,pairs=describe,
               predicted_total_e2_squared_change=risk,metrics=metrics)
        old_w=p.w; old_in=p.inputs
        if not passes_accuracy(metrics) and q.polish and metrics["error_2"]<0.022 and metrics["error_1"]<.020:
            coefficient_polish(p,e,z,bits,q.polish,f"parity-coeff-{trial}",limit=.0194)
            metrics,allwords,gauge_err=score(p,e,bits,z,trial_pairs,q.batch,block)
            report(phase="parity-after-polish",trial=trial,pairs=describe,metrics=metrics)
        if not passes_accuracy(metrics):
            p.w,p.inputs=old_w,old_in
            fail.add((i,j))
            continue
        w=allwords[n:]
        pairs=trial_pairs
        used.update((i,j))
        out=q.out/f"parity-{len(pairs)}-PASS.npz"
        data=p.data|dict(U=p.vectors(w,e,bits).reshape(p.w.shape[:2]+(n,)),
                         W=p.w,H2_I=p.inputs.W+p.w.sum(axis=1),angle_words=allwords)
        with out.open("xb") as h:
            np.savez_compressed(h,**data)
        deltas = batch_deltas(allwords,q.batch)
        report(phase="save",bits=bits,batch_size=q.batch,shape=list(p.w.shape),candidate=out.name,
               candidate_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),pairs=describe,
               purely_high_lowbit_outputs=[(j//q.batch,j%q.batch) for i,j,h in pairs],
               low_address_bits=q.low_address_bits,physical_gauge_max_aligned_error=gauge_err,
               low_bit_zero_outputs=[(k,j) for k,j in np.argwhere(~np.any(deltas&1,axis=1)).tolist()],
               verified_circuit=False,passed_word_gates=True,metrics=metrics)
        if len(pairs)>=q.max_pairs: break

if __name__=="__main__":
    main()
