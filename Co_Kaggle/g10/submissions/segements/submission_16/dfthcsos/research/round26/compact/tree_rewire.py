"""Rewire physical leaf parents at frozen FeMoCo ANGLE words and resource bill.

The input word table has an independently exact realization. A different
valid Givens chart gives it a new molecular meaning and must be checked
against the unchanged chemistry objective.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh,norm
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from dfthcsos.verify import load_inputs,evaluate_words
from quantized_pursuit import read_target
from spectral_bank import fit_union
from address_regroup import SEED_SHA, digest, BITS, N, J

def descriptors(words, edges):
    """Amplitude just before each rotation, and remaining leaf influence."""
    x=np.zeros((len(words),N));x[:,0]=1.
    cs=np.cos(words*np.pi/32);sn=np.sin(words*np.pi/32)
    before=[]
    for j,(p,c) in enumerate(edges):
        before.append(x.copy())
        a=x[:,p].copy()
        x[:,p]=a*cs[:,j]-x[:,c]*sn[:,j]
        x[:,c]=a*sn[:,j]+x[:,c]*cs[:,j]
    return np.asarray(before),np.asarray(1-cs),sn

def target_offers(words, tree, w, seed):
    r,b,c=w.shape
    leaves=set(range(N))-set(tree[:,0]); rng=np.random.default_rng(seed)
    before,_,sine=descriptors(words,tree)
    seen=[0];res=[]
    strength=np.linalg.norm(w,axis=2).ravel()
    for j,(p,v) in enumerate(tree):
        if v in leaves and len(seen)>4:
            # Close old/new parent amplitudes on acted-u addresses, and
            # contrast with a random/energy-high challenger. Whole trees
            # selected by actual molecular E2, not this cheap prior.
            qs=np.asarray([u for u in seen if u!=p])
            x=before[j,N:];scale=np.abs(sine[N:,j])*strength
            dist=np.sum(((x[:,qs]-x[:,p,None])*scale[:,None])**2,axis=0)
            mass=np.sum((x[:,qs]*scale[:,None])**2,axis=0)
            seq=np.r_[np.argsort(dist)[:4],np.argsort(-mass)[:2],rng.choice(len(qs),size=3,replace=False)]
            for q in np.unique(qs[seq]):
                res.append((j,int(q)))
        seen.append(int(v))
    return res

def replay_table(words,edges):
    return reconstruct_u_vectors(words/(1<<(BITS-1)),edges)

def shifted_tree(tree, edits):
    tree=tree.copy()
    for i,p in edits:tree[i,0]=p
    seen={0}
    for p,c in tree:
        if p not in seen or c in seen:
            raise ValueError(f"unrooted or repeated edge: {tree}")
        seen.add(c)
    assert len(seen)==N
    return tree

def main():
    c=argparse.ArgumentParser(description=__doc__)
    c.add_argument("s14",type=Path); c.add_argument("seed",type=Path);c.add_argument("out",type=Path)
    c.add_argument("--sketch-rank",type=int,default=380);c.add_argument("--steps",type=int,default=5)
    c.add_argument("--screen",type=int,default=10)
    a=c.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    assert digest(a.seed)==SEED_SHA
    d=dict(np.load(a.seed,allow_pickle=False));w=d["w"];R,B,C=w.shape
    t,pair,_=read_target(a.s14)
    edges=d["tree_edges"]; table=d["actual"]
    n=len(t)
    ev,vec=eigh(t,subset_by_index=(n-a.sketch_rank,n-1),check_finite=False)
    sketch=(ev@ev)
    tail=norm(t-(vec*ev)@vec.T)
    print("PSD rank sketch tail",tail,flush=True)
    source=replay_table(table,edges)
    assert np.max(np.abs(source[N:].reshape(R,B,N)-d["u"]))<2.e-13
    def loss(uv):
        f=pair.feature(uv[N:]).reshape(R,B,-1)
        x=(w.transpose(0,2,1)@f).reshape(R*C,n)
        g=x@x.T;z=x@vec
        return float(np.sqrt(max(0.,np.vdot(g,g)-2*np.sum(z*z*ev)+sketch)))
    control=loss(source)
    raw=[]
    for j,q in target_offers(table,edges,w,20261221):
        e=shifted_tree(edges,[(j,q)])
        u=replay_table(table,e)
        d1=int(np.sum(np.max(np.abs(u[:N]-source[:N]),axis=1)>1.e-12))
        d2=int(np.sum(np.max(np.abs(u[N:]-source[N:]),axis=1)>1.e-12))
        if not d2:continue
        row=dict(edits=[(j,q)],changed_onebody=d1,changed_twobody=d2,fast_Ha=loss(u))
        raw.append(row)
    raw.sort(key=lambda x:x["fast_Ha"])
    short=raw[:a.screen]
    # Propose compatible pairs of strong leaf edits. This gives many row
    # changes without touching the actual compiler input.
    for i,x in enumerate(raw[:6]):
        for y in raw[i+1:8]:
            if x["edits"][0][0]==y["edits"][0][0]:continue
            pp=x["edits"]+y["edits"]
            e=shifted_tree(edges,pp)
            uv=replay_table(table,e)
            row=dict(edits=pp,changed_onebody=int(np.sum(np.max(abs(uv[:N]-source[:N]),axis=1)>1.e-12)),
                changed_twobody=int(np.sum(np.max(abs(uv[N:]-source[N:]),axis=1)>1.e-12)),fast_Ha=loss(uv))
            short.append(row)
    short=[dict(edits=[],changed_onebody=0,changed_twobody=0,fast_Ha=control)]+sorted(short,key=lambda x:x["fast_Ha"])[:a.screen]
    result=[]
    for k,res in enumerate(short):
        tree=shifted_tree(edges,res["edits"])
        u=replay_table(table,tree)[N:].reshape(R,B,N)
        f=pair.feature(u)
        wt,trace=fit_union(t,f,w,a.steps)
        target=load_inputs(dict(U=u,W=wt,H2_I=wt.sum(axis=1),H1_I=np.array(0.),
                                Hsym_lower=np.zeros(N*(N+1)//2)))
        check=evaluate_words(target,table,tree,BITS)["error_2"]
        assert abs(check-trace[-1])<2.e-8
        trace=[float(v) for v in trace]
        path=a.out/f"tree-{k:02}.npz"
        np.savez_compressed(path,u=u,w=wt,tree_edges=tree,bits=np.array(BITS),actual=table,words=table[N:].reshape(R,B,-1))
        z=dict(res,exact_E2_Ha=check,trace=trace,archive_sha256=digest(path))
        result.append(z)
        print(k,z,flush=True)
    (a.out/"receipt.json").write_text(json.dumps(dict(seed_sha256=SEED_SHA,
        target_sha256=digest(a.s14),scope="Same bit tuples, altered legitimate Givens geometry. Word E2 only.",
        sketch_rank=a.sketch_rank,sketch_tail_Ha=tail,proposals=len(raw),proposals_preserving_onebody=sum(x["changed_onebody"]==0 for x in raw),
        fixed_angle_T=1226,peak_ANGLE_Q=128,matched_sweeps=a.steps,results=result),indent=2)+"\n")

if __name__=="__main__":
    main()
