"""Cross-row exact lattice descent on a fixed FeMoCo one-body Hamiltonian."""
import argparse
import json
from pathlib import Path
import numpy as np
from polish_e1 import Physical, candidates_one, decode, hash_file, rayleigh


def gram_proposals(new, old, coeff):
    """Frobenius Gram of harmonic signed differences of rank-one rays."""
    u=new@old.T
    z=np.square(new@new.T)-np.square(u)-np.square(u.T)+np.square(old@old.T)
    return z*(coeff[:,None]*coeff)


def pair_sweep(ph, a, words, shortlist=12):
    n=ph.n
    old_u=decode(words[:n],ph.edges,ph.bits)
    h,ev,v,rr,cc,vals=ph.spectrum(a,old_u)
    model=(old_u.T*vals)@old_u
    R=h-model
    old=res=ph.stats(a,words)["E1_Ha"]
    deltas=np.array([-2,-1,1,2])
    ids=[];moves=[];new=[];oldvec=[];co=[];dc=[]
    for i,mu in enumerate(vals):
        u,cand=candidates_one(words[i],ph.edges,ph.bits,deltas)
        q=(u@R@u)-rayleigh(cand,R)
        overlaps=cand@u
        change=2*mu*q+2*mu*mu*(1-overlaps**2)
        # Exclude exact state-preserving edits. They may help compilation
        # but are not part of this chemistry optimization.
        change=np.where(np.abs(overlaps)>=1.-2.e-15,np.inf,change)
        options=np.argsort(change.ravel(),kind="stable")[:shortlist]
        g,e=np.unravel_index(options,change.shape)
        good=np.isfinite(change[g,e]);g,e=g[good],e[good]
        for j,k in zip(g,e):
            ids.append(i);moves.append((i,k,deltas[j]))
            new.append(cand[j,k].copy());oldvec.append(u.copy());co.append(mu)
            dc.append(change[j,k])
    if not ids:
        return words,dict(accepted_pairs=0,accepted_singles=0,predicted_improvement=0.)
    ids,moves=np.array(ids),np.array(moves)
    cov=2*gram_proposals(np.array(new),np.array(oldvec),np.array(co))
    cost=np.asarray(dc).copy()
    blocked=np.zeros(len(ids),dtype=bool)
    newword=words.copy()
    predicted=0.; counts=[0,0]
    for _ in range(n):
        tmp=np.where(blocked,np.inf,cost)
        full=tmp[:,None]+tmp+cov
        full[ids[:,None]==ids]=np.inf
        i,j=np.unravel_index(np.argmin(full),full.shape)
        k=int(np.argmin(tmp))
        if min(full[i,j],tmp[k])>=-1.e-13:
            break
        if full[i,j]<tmp[k]:
            use=[i,j];benefit=-full[i,j];counts[1]+=1
        else:
            use=[k];benefit=-tmp[k];counts[0]+=1
        predicted+=benefit
        for cid in use:
            row,col,d=moves[cid]
            newword[row,col]=(newword[row,col]+d) % (1<<ph.bits)
            blocked[ids==row]=True
            cost+=cov[:,cid]
    if counts==[0,0]:
        return words,dict(accepted_pairs=0,accepted_singles=0,predicted_improvement=0.)
    u=decode(newword[:n],ph.edges,ph.bits)
    fixed_R=h-(u.T*vals)@u
    miss=old*old-np.vdot(fixed_R,fixed_R)-predicted
    assert abs(miss)<1.e-10
    true=ph.stats(a,newword)["E1_Ha"]
    if true>=res-1.e-12:
        return words,dict(accepted_pairs=0,accepted_singles=0,predicted_improvement=0.,
                          rejected_after_literal_reassignment=True)
    return newword,dict(accepted_pairs=counts[1],accepted_singles=counts[0],
                        predicted_improvement=predicted)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--steps",type=int,default=10)
    p.add_argument("--shortlist",type=int,default=12)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    ph=Physical(a.archive)
    w=ph.seed_words.copy();s=ph.seed_a
    start=ph.audit(s,w)
    trace=[]
    for j in range(a.steps):
        w,d=pair_sweep(ph,s,w,a.shortlist)
        rec=dict(step=j+1,**d,**ph.stats(s,w))
        trace.append(rec);print(rec,flush=True)
        if not (d["accepted_pairs"] or d["accepted_singles"]):
            break
    metrics=ph.audit(s,w)
    assert metrics["error_2"]==start["error_2"] and metrics["lambda_eff"]==start["lambda_eff"]
    checkpoint=a.out/"pair.npz"
    np.savez_compressed(checkpoint,**ph.word_shift(s,w))
    obj=dict(seed_sha256=hash_file(a.archive),candidate_sha256=hash_file(checkpoint),
             seed_word_metrics=start,word_metrics=metrics,steps=trace,
             shortlist=a.shortlist)
    (a.out/"receipt.json").write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    print(metrics,flush=True)

if __name__=="__main__":
    main()
