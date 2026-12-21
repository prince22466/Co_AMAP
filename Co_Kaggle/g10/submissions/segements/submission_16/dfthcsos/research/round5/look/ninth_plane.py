"""Constrained ninth parity plane diagnostic for one pinned FeMoCo b10 artifact."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from angle_screen import Problem
from compact_refine import State, angle_pullback
from dfthcsos.verify import evaluate_words, passes_accuracy
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from prefix_dfs import anf_coefficients, output_basis
from compact_qrom import bit_table

DENSE_SHA = "4f6471e9a7fb3f47b1e7f44f7128e24ab9d38e0db18c6d7e9232cf1ff32ad815"
STAGE8_SHA = "032659d6cb030e89f1fc0c37c07734fb0281fd3068dfbf7bfb500ecf0a098fe2"
BITS=10
J=5
STEP=np.pi/512

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def say(**x):
    print(json.dumps(x,allow_nan=False),flush=True)

def static_t(words):
    """Count exactly for this 12-address-bit, L6/M2, prefix5 layout."""
    assert words.shape==(3976,75)
    a=[]
    for delta in batch_deltas(words,J):
        table,_=output_basis(bit_table(delta,BITS))
        f=anf_coefficients(table).reshape(64,64,50)
        mixed=f[:,1:]
        # Each bank has at most two high monomials, hence rank <=2.
        # The paired rank compiler spends one T iff the bank is nonzero.
        active=mixed.reshape(32,2,63,50).any(axis=(1,2))
        a.append(57+26+31+int(active.sum()))
    return a

def assert_constraints(words, full, partial):
    assert not np.any(((words>>9)^(words>>8))&1)
    deltas=batch_deltas(words,J)
    for i,j,h in full:
        assert j-i==J
        np.testing.assert_array_equal(deltas[j//J,:,j%J]&1,
                                      np.isin(np.arange(len(words))//64,h))
        assert not 62 in h
    for i,j in partial:
        assert j-i==J
        f=anf_coefficients(bit_table(deltas[j//J],BITS)).reshape(64,64,50)
        assert not f[62:,1:,(j%J)*10].any()

def move_choice(words, grad, curv, i,j):
    edges = [i,j]
    cur = words[:,edges]
    arr=(cur[:,:,None]+np.array([1,-1]))%1024
    safe=(arr<256)|(arr>=768)
    motion=curv[:,edges,None]*STEP**2+grad[:,edges,None]*STEP*np.array([1,-1])
    motion=np.where(safe,motion,np.inf).reshape(len(words),4)
    pick=motion.argmin(axis=1)
    return (motion[np.arange(len(words)),pick],
            np.asarray(edges)[pick//2],
            np.array([1,-1])[pick%2])

def one_gradient(p, one, edges, x):
    u=p.vectors(one,edges,BITS)
    contraction=np.einsum("rc,rck->k",p.inputs.W,x,optimize=True)
    target=p.h1-.5*p.inputs.ref["electrons"]*p.inputs.S+p.inputs.beta_1*np.eye(p.n)-p.unpack(contraction[None])[0]
    v=p.spectral_one(x)
    ev=np.einsum("ij,jk,ik->i",v,target,v,optimize=True)
    r=u.T@(ev[:,None]*u)-target
    mass,(grad,)=angle_pullback(edges,one,BITS,u,4*ev[:,None]*(u@r))
    return grad, 2*ev[:,None]**2*mass

def targets(i,j,words,penalties, first_scale):
    n=len(penalties[0])
    c=np.concatenate((penalties[0]*first_scale,penalties[1]))
    parity=(words[:,i]^words[:,j])&1
    block=np.arange(len(words))//64
    cost_if_zero=np.bincount(block,weights=c*parity,minlength=63)
    cost_if_one=np.bincount(block,weights=c*(1-parity),minlength=63)
    h=(cost_if_one<cost_if_zero)
    h[-1]=False # official padding remains zero
    changed=np.flatnonzero(parity!=h[block])
    return h,changed,float(np.sum(c[changed]))

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("source",type=Path);a.add_argument("history",type=Path);a.add_argument("partial_log",type=Path)
    a.add_argument("out",type=Path);a.add_argument("--trials",type=int,default=20)
    q=a.parse_args();assert digest(q.source)==DENSE_SHA
    p=Problem(q.source); n=p.n; words=p.data["angle_words"]; e=p.data["tree_edges"]
    s=State(p,e,words[n:].copy(),BITS)
    history=json.loads(q.history.read_text())
    full=next(r["pairs"] for r in history if r["candidate_sha256"]==STAGE8_SHA)
    partial=json.loads(q.partial_log.read_text().splitlines()[-1])["pairs"]
    assert_constraints(words,full,partial)
    t0=static_t(words)
    metrics0=evaluate_words(p.inputs,words,e,BITS)
    assert passes_accuracy(metrics0)
    score0=metrics0["lambda_eff"]*(8480+2*sum(t0))*681
    say(phase="source",sha256=DENSE_SHA,metrics=metrics0,angular_t=t0,
        forward_t=sum(t0),static_local_score=score0)
    g,k=s.grad()
    g1,k1=one_gradient(p,words[:n],e,s.x)
    blocked={v for x in full for v in x[:2]}
    partial_used={v for x in partial for v in x}
    options=[]
    for i in range(words.shape[1]-J):
        j=i+J
        if i in blocked or j in blocked:
            continue
        overlap=i in partial_used or j in partial_used
        m1=move_choice(words[:n],g1,k1,i,j)
        m2=move_choice(words[n:],g,k,i,j)
        seen=set()
        for scale in (.01,.1,1.0,0.0):
            h,changed,risk=targets(i,j,words,(m1[0],m2[0]),scale)
            key=tuple(h)
            if key in seen:continue
            seen.add(key)
            options.append((risk,overlap,i,j,h,changed,m1,m2,scale))
    options.sort(key=lambda t:(t[0],t[1],t[2],t[8]))
    best=(score0,None)
    for index,(risk,overlap,i,j,h,changed,m1,m2,scale) in enumerate(options[:q.trials]):
        r=changed[changed>=n]-n
        change,tmp=s.trial(r,m2[1][r],m2[2][r])
        err=(s.cost2+change)**.5
        rec={"phase":"trial","trial":index+1,"pair":[i,j],"analytic_e2":err,
             "risk":risk,"changed_two_body_rows":len(r),"changed_one_body_rows":int(np.sum(changed<n)),
             "intersects_partial_columns":overlap,"first_body_weight":scale}
        if err>=.020:
            say(**rec)
            continue
        allw=words.copy()
        o=changed[changed<n]
        allw[o,m1[1][o]]=(allw[o,m1[1][o]]+m1[2][o])%1024
        allw[n+r,m2[1][r]]=(allw[n+r,m2[1][r]]+m2[2][r])%1024
        keep=partial if not overlap else [(a,b) for a,b in partial if not (i in (a,b) or j in (a,b))]
        used=full+[(i,j,np.flatnonzero(h).tolist())]
        assert_constraints(allw,used,keep)
        metrics=evaluate_words(p.inputs,allw,e,BITS)
        if abs(metrics["error_2"]-err)>1e-10: raise ArithmeticError("Two-body reconstruction disagrees")
        t=static_t(allw)
        score=metrics["lambda_eff"]*(8480+2*sum(t))*681
        ok=passes_accuracy(metrics);say(**rec,metrics=metrics,passes_word_gate=bool(ok),
                                      forward_t=sum(t),static_local_score=score)
        if ok and score<best[0]:
            best=(score,(allw,used,keep,metrics,t))
    if best[1]:
        words,used,keep,m,t=best[1]
        data=p.data|dict(U=p.vectors(words[n:],e,BITS).reshape(p.w.shape[:2]+(n,)),angle_words=words)
        with q.out.open("xb") as h:
            np.savez_compressed(h,**data)
        say(phase="best",archive=q.out.name,sha256=digest(q.out),full=used,retained_partial=keep,
            metrics=m,angular_t=t,forward_t=sum(t),static_local_score=best[0],verified_circuit=False)
    else:
        say(phase="reject",reason="No ninth-plane word-gated improvement in bounded search",
            trials=min(len(options),q.trials))

if __name__=="__main__":main()
