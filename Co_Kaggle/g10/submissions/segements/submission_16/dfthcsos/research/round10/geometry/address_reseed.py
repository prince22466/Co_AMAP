"""Reseed compact FeMoCo group dictionaries in the native slot-conditioned chart."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh
from compact_cofit import first_words
from angle_gauge import gauge_words
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from dfthcsos.verify import evaluate_words
from quantized_pursuit import fit_block, quantize, read_target
from early_templates import nearest_builder
from union_floor import floor
from window_templates import resource_rows


def spectral_bank(residual, pair, modes, per_mode, seed):
    """Positive packed-Gram modes and physical rank-one chart proposals."""
    rng = np.random.default_rng(seed)
    ev, v = eigsh(residual, k=modes, which="LA",
                  v0=rng.standard_normal(len(residual)), tol=1e-7, maxiter=300)
    # Eigenvector signs do not matter to the scoring metric, but tie breaks
    # for atom signs and encodings should use one fixed order.
    ev, v = ev[::-1], v[:, ::-1]
    unpacked = pair.unpack(v.T)
    atoms = []
    for m in unpacked:
        e, u = eigh(m, check_finite=False)
        atoms.extend(u[:, np.argsort(abs(e))[::-1][:per_mode]].T)
    mul = np.maximum(0., ev)
    density = np.einsum("i,ipq,iqs->ps", mul, unpacked, unpacked, optimize=True)
    _, u = eigh(density, check_finite=False)
    atoms.extend(u[:, -per_mode:].T)
    atoms.extend(np.eye(pair.n))
    return np.asarray(atoms), v * np.sqrt(mul)


def choose_bank(u, y, b, n, diverse, anchors=()):
    """Select one projected vector per slot, with a matched independent control."""
    # Kernel for packed symmetric rank-one features: dot(f(u), f(v)) = (u.v)^2.
    # Classical Gram-Schmidt in this kernel, retaining only projected powers,
    # row norms, and coefficients against already selected orthogonal directions.
    work = y.copy()
    norm = np.ones(len(u))
    coef = np.zeros((len(u), b))
    selected = np.full(b, -1, dtype=int)
    available = np.ones(len(u), dtype=bool)
    anchors=set(anchors)
    anchored=sorted(anchors)
    for k in range(b):
        good = available & (norm > 1e-9)
        score = np.where(good, np.square(work).sum(axis=1) / np.maximum(1e-9, norm), -np.inf)
        if k < len(anchored):
            slot=anchored[k]
            pick=(slot+1)*n-1  # exact incumbent
        elif not diverse:
            # At the first free row, apply the same anchored projector to
            # every candidate, but ignore additional rows selected thereafter.
            best=score.reshape(b,n).argmax(axis=1)
            selected=np.where(selected>=0,selected,best+np.arange(b)*n)
            break
        else:
            if not good.any():
                break
            pick = int(np.argmax(score))
            slot = pick//n
        selected[slot] = pick
        available[slot*n:(slot+1)*n] = False
        if norm[pick]<=1e-9:
            continue
        p = np.square(u @ u[pick]) - coef[:, :k] @ coef[pick, :k]
        resnorm = np.sqrt(norm[pick])
        coef[:, k] = p / resnorm
        work -= coef[:,k,None] * (work[pick] / resnorm)
        norm -= np.square(coef[:, k])
    # A missing slot only occurs when all of its candidates are in-span.
    # Last member of each slot is the exact incumbent.
    return np.where(selected >= 0, selected, (np.arange(b)+1)*n-1)


def make_candidate(old_words, residual, pair, edges, bits, project, ids,
                   diverse, modes, per_mode, seed, anchors=()):
    a, y_basis = spectral_bank(residual, pair, modes, per_mode, seed)
    old_u = reconstruct_u_vectors(old_words/(1<<(bits-1)), edges)
    a = np.concatenate((a, old_u), axis=0)
    bank = gauge_words(quantize(a, edges, bits)[0], edges, bits)[0]
    b, length = old_words.shape
    mini = np.concatenate((np.broadcast_to(bank,(b,*bank.shape)),old_words[:,None,:]),axis=1)
    n = mini.shape[1]
    flat = project(mini.reshape(-1,length),edges,bits,[],np.repeat(ids,n))
    u = reconstruct_u_vectors(flat/(1<<(bits-1)), edges)
    f = pair.feature(u)
    y = f @ y_basis
    picks = choose_bank(u, y, b, n, diverse, anchors)
    return flat[picks], u[picks], y[picks], len(u)


def solve(args, t, pair, edges, archive, mode):
    bits = int(archive["bits"])
    w = archive["w"].copy()
    old_words = archive["words"]
    words = old_words.copy()
    r,b,c = w.shape
    n = pair.n
    a = archive["actual"]
    tab = archive["templates"]
    mask = int(archive["mask"])
    assert np.array_equal(a & mask, tab)
    project = nearest_builder(tab,bits,mask)
    u = reconstruct_u_vectors(words.reshape(-1,n-1)/(1<<(bits-1)),edges).reshape(r,b,n)
    zg = w.transpose(0,2,1) @ pair.feature(u)

    residual = t.copy()
    for x in zg:
        residual -= x.T@x
    start_error = float(np.linalg.norm(residual))
    trajectory = [start_error]
    accepted, groups, screened = [], [], 0
    for s in range(args.sweeps):
        counts = {}
        for g in range(r):
            residual += zg[g].T@zg[g]
            _, bestw, bestx = fit_block(residual,pair.feature(u[g]),c)
            oldw, oldu = words[g],u[g]
            name = "same_words"
            if mode != "weights":
                anchors = np.argsort(np.linalg.norm(bestw,axis=1))[-args.keep:] if args.keep else ()
                proposal, uu, _, count = make_candidate(oldw,residual,pair,edges,bits,project,
                      n + g*b + np.arange(b), mode=="diverse",args.modes,args.atoms,args.seed+s*r+g,anchors)
                screened += count
                cur = lambda x: 2*np.sum((x@residual)*x) - np.square(x@x.T).sum()
                gain, wp, xp = fit_block(residual,pair.feature(uu),c)
                if gain>cur(bestx) + 1e-12:
                    oldw,oldu,bestw,bestx,name=proposal,uu,wp,xp,"reseeded"
                    groups.append({"sweep":s+1, "group":g, "replaced_slots":int(np.any(proposal!=words[g],axis=1).sum())})
            words[g],u[g],w[g]=oldw,oldu,bestw
            zg[g].fill(0)
            zg[g,:len(bestx)] = bestx
            residual -= bestx.T@bestx
            counts[name] = counts.get(name,0) + 1
        e2 = float(np.linalg.norm(residual))
        assert e2<=trajectory[-1]+1e-10
        trajectory.append(e2)
        accepted.append(counts)
        print(mode,s+1,counts,e2,flush=True)
    d,first = first_words(u,w,edges,bits)
    actual = np.concatenate((project(first,edges,bits,[],np.arange(n)),words.reshape(-1,n-1)))
    np.testing.assert_array_equal(actual&mask,tab)
    metrics = evaluate_words(d,actual,edges,bits)
    e2=float(metrics["error_2"])
    np.testing.assert_allclose(trajectory[-1],e2,atol=2e-10)
    path=args.out/(f"{mode}-keep{args.keep}" if args.keep else mode); path.mkdir(parents=True,exist_ok=False)
    dst=path/"diagnostic.npz"
    np.savez_compressed(dst,u=u,w=w,bits=bits,tree_edges=edges,words=words,actual=actual,
                        templates=tab,mask=mask)
    gates=resource_rows(actual,bits,w.shape,compile=True)
    data=dict(scope="fixed FeMoCo word-only chemistry and exact emitted lookup; not a full score",
              mode=mode, retained_incumbent_slots=args.keep, shape=list(w.shape),bits=bits,mask=mask,seed=args.seed,sweeps=args.sweeps,
              spectral_modes=args.modes, atoms_per_mode=args.atoms, trajectory=trajectory,
              exact_word_e2_ha=e2, source_sha256=sha(args.source), start_sha256=sha(args.archive),
              diagnostic_sha256=sha(dst), group_choices=accepted, reseeds=groups,
              projected_candidates_screened=screened, resources=gates)
    (path/"receipt.json").write_text(json.dumps(data,indent=2)+"\n")
    print(mode, "exact", e2, gates[0]["angle_T_pass"], flush=True)
    data["frozen_relaxed_floor"]=floor(actual,edges,bits,r*c,(n,pair.i,pair.j,pair.d,t))
    (path/"receipt.json").write_text(json.dumps(data,indent=2)+"\n")
    print(mode, "floor", data["frozen_relaxed_floor"], flush=True)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def selftest():
    from quantized_pursuit import PairBasis
    p=PairBasis(3)
    # Same magnitude atom wins independent selection in both slots; marginal
    # selection gives the exact maximum (both independent axis directions).
    u=np.array([[1.,0.,0.],[0.,1.,0.],[1.,0.,0.],[0.,1.,0.]])
    f=p.feature(u); y=f[:,[0,2]]*np.array([2.,1.])
    ind=choose_bank(u,y,2,2,False)
    div=choose_bank(u,y,2,2,True)
    assert np.linalg.matrix_rank(f[ind])==1
    assert np.linalg.matrix_rank(f[div])==2
    assert all(x//2==i for i,x in enumerate(div))
    # Compare kernel-ranked choices with explicit projection in pair space.
    rng=np.random.default_rng(9911)
    b,n=4,10
    p=PairBasis(6)
    u=rng.normal(size=(b*n,p.n))
    u/=np.linalg.norm(u,axis=1)[:,None]
    f=p.feature(u)
    V=rng.normal(size=(f.shape[1],5))
    y=f@V
    expected=[None]*b
    available=np.ones(len(u),dtype=bool)
    basis=np.empty((f.shape[1],0))
    for k in range(b):
        ft=f-(f@basis)@basis.T
        score=np.square(ft@V).sum(axis=1)/np.square(ft).sum(axis=1).clip(1e-9)
        pick=(2+1)*n-1 if k==0 else int(np.argmax(np.where(available,score,-np.inf)))
        j=pick//n
        available[j*n:(j+1)*n]=False
        expected[j]=pick
        basis=np.column_stack((basis,ft[pick]/np.linalg.norm(ft[pick])))
    np.testing.assert_array_equal(choose_bank(u,y,b,n,True,[2]),expected)
    print("Projected Gram kernel avoids duplicates and matches explicit anchored projection", flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path)
    p.add_argument("--archive",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--mode",choices=("weights","independent","diverse"),default="diverse")
    p.add_argument("--sweeps",type=int,default=2)
    p.add_argument("--keep",type=int,default=0,help="Anchor this many high row-norm incumbent slots")
    p.add_argument("--modes",type=int,default=6)
    p.add_argument("--atoms",type=int,default=10)
    p.add_argument("--seed",type=int,default=10479)
    p.add_argument("--test",action="store_true")
    args=p.parse_args()
    if args.test:
        selftest()
    else:
        t,pair,edges=read_target(args.source)
        with np.load(args.archive,allow_pickle=False) as dat:
            stored={k:dat[k] for k in dat.files}
        np.testing.assert_array_equal(edges,stored["tree_edges"])
        solve(args,t,pair,edges,stored,args.mode)
