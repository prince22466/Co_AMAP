"""Fit differential FeMoCo word tables with fewer nonconstant low bit lanes.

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
from angle_screen import Problem, encode, to_angles
from compact_refine import State, angle_pullback
from dfthcsos.verify import evaluate_words, passes_accuracy
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas


def parity_pair(words, i, j, grad, curv, bits):
    rows = np.flatnonzero((words[:, i] ^ words[:, j]) & 1)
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


def one_body(p, e, bits, x, pairs, batch):
    vs=p.spectral_one(x)
    turns=to_angles(vs,e,short=True)*(1<<(bits-1))/np.pi
    w=np.rint(turns).astype(np.int64)
    pack=np.einsum("rc,rck->k",p.inputs.W,x,optimize=True)/p.scale
    h=p.h1 - 0.5*p.inputs.ref["electrons"]*p.inputs.S + p.inputs.beta_1*np.eye(p.n)-p.unpack(pack[None]*p.scale)[0]
    eigen=np.einsum("ij,jk,ik->i",vs,h,vs)
    for i,j in pairs:
        u=p.vectors(w%(1<<bits),e,bits)
        resid=u.T@(eigen[:,None]*u)-h
        adj=4*eigen[:,None]*(u@resid)
        masses,(grad,)=angle_pullback(e,w%(1<<bits),bits,u,adj)
        curv=2*eigen[:,None]**2*masses
        w=parity_pair(w,i,j,grad,curv,bits)[0]
    return w % (1<<bits)


def score(p, e, bits, w, pairs, batch):
    x=p.packed_x(p.vectors(w,e,bits))
    one=one_body(p,e,bits,x,pairs,batch)
    allwords=np.concatenate((one,w))
    deltas=batch_deltas(allwords,batch)
    for i,j in pairs:
        if np.any(deltas[j//batch,:,j%batch]&1): raise ArithmeticError("Parity broken")
    return evaluate_words(p.inputs,allwords,e,bits), allwords


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("source",type=Path); a.add_argument("out",type=Path)
    a.add_argument("--bits",type=int,default=11); a.add_argument("--batch",type=int,default=3)
    a.add_argument("--attempts",type=int,default=8); a.add_argument("--max-pairs",type=int,default=6)
    a.add_argument("--polish",type=int,default=8)
    q=a.parse_args(); q.out.mkdir(exist_ok=False,parents=True)
    p=Problem(q.source); n=p.n; bits=q.bits
    digest=hashlib.sha256(q.source.read_bytes()).hexdigest()
    e=p.data["tree_edges"]; w=p.data["angle_words"][n:]
    report(phase="source",source=q.source.name,source_sha256=digest,bits=bits,shape=list(p.w.shape),
           metrics=evaluate_words(p.inputs,p.data["angle_words"],e,bits))
    used=set(); pairs=[]; fail=set()
    for trial in range(1,q.attempts+1):
        state=State(p,e,w,bits)
        grad,hess=state.grad()
        choices=[]
        for i in range(w.shape[1]-q.batch):
            j=i+q.batch
            if (i,j) in fail or i in used or j in used: continue
            z,risk,nchanged=parity_pair(w,i,j,grad,hess,bits)
            choices.append((risk,nchanged,i,j))
        if not choices: break
        risk,nchanged,i,j=min(choices)
        z=parity_pair(w,i,j,grad,hess,bits)[0]
        trial_pairs=pairs+[(i,j)]
        metrics, allwords=score(p,e,bits,z,trial_pairs,q.batch)
        report(phase="parity",trial=trial,changed_two_body_rows=nchanged,pairs=trial_pairs,
               predicted_total_e2_squared_change=risk,metrics=metrics)
        old_w=p.w; old_in=p.inputs
        if not passes_accuracy(metrics) and q.polish and metrics["error_2"]<0.022 and metrics["error_1"]<.020:
            coefficient_polish(p,e,z,bits,q.polish,f"parity-coeff-{trial}",limit=.0194)
            metrics,allwords=score(p,e,bits,z,trial_pairs,q.batch)
            report(phase="parity-after-polish",trial=trial,pairs=trial_pairs,metrics=metrics)
        if not passes_accuracy(metrics):
            p.w,p.inputs=old_w,old_in
            fail.add((i,j))
            continue
        w=z
        pairs=trial_pairs
        used.update((i,j))
        out=q.out/f"parity-{len(pairs)}-PASS.npz"
        data=p.data|dict(U=p.vectors(w,e,bits).reshape(p.w.shape[:2]+(n,)),
                         W=p.w,H2_I=p.inputs.W+p.w.sum(axis=1),angle_words=allwords)
        with out.open("xb") as h:
            np.savez_compressed(h,**data)
        deltas = batch_deltas(allwords,q.batch)
        report(phase="save",bits=bits,batch_size=q.batch,shape=list(p.w.shape),candidate=out.name,
               candidate_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),pairs=pairs,
               low_bit_zero_outputs=[(k,j) for k,j in np.argwhere(~np.any(deltas&1,axis=1)).tolist()],
               verified_circuit=False,passed_word_gates=True,metrics=metrics)
        if len(pairs)>=q.max_pairs: break

if __name__=="__main__":
    main()
