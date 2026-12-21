"""Round 24: aggressive fixed-FeMoCo teacher-union compression diagnostics."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment
from compact_lookup_frontier import dfs_dims, mixed_count, score_card
from compact_qrom import bit_table
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from dfthcsos.verify import load_inputs, evaluate_words
from envelope import LAM_FLOOR
from prefix_dfs import anf_coefficients, output_basis
from quantized_pursuit import read_target, quantize
from rebase_lookup import quotient_rebase
from spectral_frames import chart_fit

BASELINE = 3355599588.3155375
BEST = 1.851791184745198
CAP = BASELINE / (BEST + 3.0)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def group_pairing(x, merge_count, mode, seed):
    """Fixed-capacity pairing; no group is used twice."""
    r, c, _ = x.shape
    if mode == "ordered":
        order = np.arange(r)
    elif mode == "random":
        order = np.random.default_rng(seed).permutation(r)
    else:
        inner = x.reshape(r*c, -1) @ x.reshape(r*c, -1).T
        inner = (inner.reshape(r,c,r,c)**2).sum((1,3))
        strength = inner.diagonal().copy()
        rel = inner / np.sqrt(strength[:,None]*strength[None,:])
        np.fill_diagonal(rel,-1.)
        order = []
        for _ in range(merge_count):
            a,b = np.unravel_index(np.argmax(rel), rel.shape)
            assert a!=b and rel[a,b]>=0
            order.extend((a,b))
            rel[[a,b],:]=-1.
            rel[:,[a,b]]=-1.
        order = np.r_[order, np.setdiff1d(np.arange(r),order)]
    return sorted([sorted(order[i:i+2].tolist()) for i in range(0,2*merge_count,2)] +
                  [[int(i)] for i in order[2*merge_count:]])


def group_pair_triplet(x,target_r):
    """Make target_r groups with capacity two or three, then solve exact leftover matching."""
    r,c,_=x.shape
    if not 2*target_r<=r<=3*target_r:
        raise ValueError("two/three-way balanced unions require 2R<=source R<=3R")
    first=group_pairing(x,target_r,"affinity",34916)
    pairs=[p for p in first if len(p)==2]
    single=[p[0] for p in first if len(p)==1]
    inner=(x.reshape(r*c,-1)@x.reshape(r*c,-1).T).reshape(r,c,r,c)
    gram=np.square(inner).sum((1,3))
    diag=gram.diagonal()
    merit=np.zeros((len(single),len(pairs)))
    for i,slot in enumerate(single):
        for j,(a,b) in enumerate(pairs):
            merit[i,j]=(gram[slot,a]+gram[slot,b])/np.sqrt(diag[slot]*(diag[a]+diag[b]+2*gram[a,b]))
    ra,rb=linear_sum_assignment(-merit)
    for i,j in zip(ra,rb,strict=True):
        pairs[j].append(single[i])
    return sorted(sorted(p) for p in pairs)

def feature_pivots(features, projected_objective, width):
    """Greedy exact Frobenius projection increments on the candidate span."""
    rows = features.copy()
    selected, increments = [], []
    cc = np.empty((features.shape[1],0))
    for k in range(width):
        norm2 = np.sum(rows*rows,axis=1)
        v = rows/np.sqrt(np.maximum(norm2,1e-16))[:,None]
        tv = v @ projected_objective
        diag = np.einsum("ni,ni->n",tv,v)
        gains = np.square(diag) + 2*np.square(tv@cc).sum(axis=1)
        gains[norm2<1e-11] = -np.inf
        pick = int(np.argmax(gains))
        if not np.isfinite(gains[pick]):
            break
        vp = v[pick].copy()
        increments.append(float(gains[pick]))
        selected.append(pick)
        rows -= np.outer(rows@vp,vp)
        cc = np.column_stack((cc,vp))
    return np.array(selected, dtype=np.int64), np.asarray(increments),cc


def innovation_atoms(z,pair,take):
    """Signed spectral residual channels expose new rank-one orbital rows."""
    _,sing,v = np.linalg.svd(z,full_matrices=False)
    mats = pair.unpack(v[:take])
    vals, vecs = eigh(mats[0],check_finite=False) if len(mats)==1 else np.linalg.eigh(mats)
    vals, vecs = np.atleast_2d(vals),vecs.reshape(len(mats),pair.n,pair.n)
    order = np.argsort(np.abs(vals),axis=1)[:,-3:]
    axes = np.stack([vecs[i][:,j].T for i,j in enumerate(order)])
    return axes.reshape(-1,pair.n)


def group_atoms(u,x,pair,resid,groups,width,novel,look_weight):
    """Group teacher plus projected true molecular miss, not old weights."""
    result = []
    discoveries = []
    for group in groups:
        rows = u[group].reshape(-1,pair.n)
        channels = x[group].reshape(-1,x.shape[-1])
        old_size = len(rows)
        if novel:
            # First-pass teacher capture, then decompose channel directions
            # missed by that same-width projector into candidate orbitals.
            f = pair.feature(rows)
            q,_=np.linalg.qr(f.T,mode="reduced")
            z = channels @ q
            old_pick,_,space=feature_pivots(f@q,z.T@z,width)
            qq = q@space
            remainder = channels-(channels@qq)@qq.T
            rows = np.vstack((rows,innovation_atoms(remainder,pair,min(10,len(channels)))))
        f = pair.feature(rows)
        q,_=np.linalg.qr(f.T,mode="reduced")
        z = channels @ q
        h = z.T@z
        if look_weight:
            h += look_weight * (q.T@(resid@q))
        selected, inc, span = feature_pivots(f@q,h,min(width,len(rows)))
        if not len(selected):
            raise ValueError(f"group {group} has no independent projector rows")
        # For a singleton with fewer rows than B, retain its whole span and
        # repeat the last actual word into the declared padded row slots.
        ss=np.sort(selected)
        result.append(rows[np.pad(ss,(0,width-len(ss)),mode="edge")])
        discoveries.append({"groups":group,"new_atoms":int(sum(selected>=old_size)),
                            "projection_mass":float(sum(inc)),"indices":sorted(selected.tolist())})
    return np.stack(result), discoveries


def teacher_warm_fit(t,f,groups,teacher,cap,sweeps):
    """Project whole teacher blocks into each new chart and continue PSD fits."""
    r,b,n=f.shape
    d,v=[],[]
    for y in f:
        l,s,q=np.linalg.svd(y,full_matrices=False)
        good=s>max(s[0]*2e-10,1e-14)
        d.append(l[:,good]/s[good]); v.append(q[good])
    sizes=np.cumsum([0]+[len(q) for q in v])
    sl=[slice(a,b) for a,b in zip(sizes[:-1],sizes[1:])]
    q=np.concatenate(v,axis=0)
    add=q@q.T; base=q@t@q.T
    z=np.zeros((r*cap,len(q)))
    w=np.zeros((r,b,cap))
    for g,group in enumerate(groups):
        # Best rank-c PSD approximation to the teacher's projected block.
        own=teacher[group].reshape(-1,n)@v[g].T
        _,sig,axes=np.linalg.svd(own,full_matrices=False)
        sub=(sig[:cap,None]*axes[:cap])
        z[g*cap:g*cap+len(sub),sl[g]]=sub
        w[g,:,:len(sub)]=d[g]@sub.T
    def loss():
        out=z@q
        return float(np.linalg.norm(t-out.T@out))
    trace=[loss()]
    for k in range(sweeps):
        order=range(r) if k%2==0 else reversed(range(r))
        for g in order:
            rs=slice(g*cap,(g+1)*cap)
            sg=sl[g]
            z[rs]=0.
            zx=z@add[:,sg]
            val,vec=eigh(base[sg,sg]-zx.T@zx,check_finite=False)
            keep=np.flatnonzero(val>1e-13)[-cap:]
            y=(vec[:,keep]*np.sqrt(val[keep])).T
            z[rs,sg][:len(y)]=y
            w[g].fill(0.); w[g,:,:len(y)]=d[g]@y.T
        trace.append(loss())
    assert np.all(np.diff(trace)<1e-7)
    zz=w.transpose(0,2,1)@f
    np.testing.assert_allclose(zz.reshape(-1,n),z@q,atol=2e-9)
    return w, trace, z@q


def global_projection_floor(t,f):
    """Conservative chemistry bound allowing arbitrary global-span weights."""
    rr = f.reshape(-1,f.shape[-1])
    q,r = np.linalg.qr(rr.T,mode="reduced")
    # Keep every QR column, including numerically extra ones if there was a
    # dependence. Extra directions only relax this floor.
    assert q.shape[1] == len(rr)
    h = q.T @ (t @ q)
    return math.sqrt(max(0,float(np.vdot(t,t)-np.vdot(h,h))))


def costs(words,shape,bits):
    n=(len(words)-1).bit_length()
    cards=[]
    for j in (3,4,5,6,7,8):
        choices=[]
        for l in range(3,min(6,n-1)+1):
            for k in (0,1,2,n-l):
                if k>n-l:
                    continue
                q,t=dfs_dims(n,j*bits,l,k)
                if q<=128:
                    choices.append((l,k,q,t))
        if not choices: continue
        deltas=list(batch_deltas(words,j))
        tpass=np.array([row[3]*len(deltas) for row in choices])
        for a in deltas:
            tb=bit_table(a,bits)
            cache={}
            for i,(l,k,_,_) in enumerate(choices):
                if l not in cache:
                    qu,_,_=quotient_rebase(tb,l)
                    cache[l]=anf_coefficients(output_basis(qu)[0])
                tpass[i]+=mixed_count(cache[l],l,k)
        for t,(l,k,q,_) in zip(tpass,choices):
            card=score_card(shape,bits,j,int(t),q,"quotient DFS",L=l,K=k)
            tq=card["total_T"]*card["total_Q"]
            card.update(round_cap_at_lambda52=math.floor((CAP/(52*card["total_Q"])-
                (card["total_T"]-2*int(t)))/2),round_lambda_eff_max=CAP/tq,
                optimistic_floor_lambda_cost=LAM_FLOOR*tq,projected_speedup_at_lambda52=BASELINE/(52*tq))
            cards.append(card)
    return sorted(cards,key=lambda d:d["proxy_lambda52"])


def word_e2(w, rows, words, edges, bits):
    n=rows.shape[-1]
    d=load_inputs(dict(U=rows,W=w,H2_I=w.sum(axis=1),H1_I=np.array(0.),
                       Hsym_lower=np.zeros(n*(n+1)//2)))
    return float(evaluate_words(d,words,edges,bits)["error_2"])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("r19",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--width",type=int,default=28);p.add_argument("--merges",type=int,default=32)
    p.add_argument("--groups",type=int)
    p.add_argument("--channels",type=int,default=20);p.add_argument("--bits",type=int,default=8)
    p.add_argument("--sweeps",type=int,default=3)
    p.add_argument("--arms",nargs="+",default=["random","affinity","innovation"])
    p.add_argument("--cost-only-best",action="store_true")
    p.add_argument("--warm",action="store_true")
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    t,pair,tree=read_target(a.s14)
    d=np.load(a.r19,allow_pickle=False)
    teacher=load_inputs(a.r19); r,b,c=teacher.w.shape; n=pair.n
    xwords=d["angle_words"]
    tree=d["tree_edges"].copy()
    u=reconstruct_u_vectors(xwords[n:]/512,tree).reshape(r,b,n)
    x=teacher.w.transpose(0,2,1)@pair.feature(u)
    xx=x.reshape(r*c,-1);res=t-xx.T@xx
    source_err=float(np.linalg.norm(res))
    assert 0.0199 < source_err < .02003, source_err
    first,_=quantize(reconstruct_u_vectors(xwords[:n]/512,tree),tree,a.bits)
    rd=dict(source_teacher_sha256=sha(a.r19),s14_sha256=sha(a.s14),
            teacher_error_ha=source_err,merged_pairs=a.merges if a.groups is None else None,groups=a.groups,width=a.width,channels=a.channels,
            matched_sweeps=a.sweeps,teacher_warm_start=a.warm,bits=a.bits,round_baseline=BASELINE,
            round_start_best=BEST,round_target=BEST+3,round_cost_cap=CAP,arms={})
    path=a.out/"receipt.json"
    best=None
    for arm in a.arms:
        groups=group_pair_triplet(x,a.groups) if a.groups is not None else group_pairing(x,a.merges,arm,34916)
        uu, rec=group_atoms(u,x,pair,res,groups,a.width,arm=="innovation",0.35 if arm=="innovation" else 0)
        q,decoded=quantize(uu.reshape(-1,n),tree,a.bits)
        decoded=decoded.reshape(uu.shape)
        shape=(len(uu),a.width,a.channels)
        qw=np.concatenate((first,q))
        continuous=pair.feature(uu)
        f=pair.feature(decoded)
        floor0=global_projection_floor(t,continuous)
        floor=global_projection_floor(t,f)
        print(arm,"relaxed global bound: float",floor0,"lattice",floor,flush=True)
        fit = (lambda g: teacher_warm_fit(t,g,groups,x,a.channels,a.sweeps)) if a.warm else (lambda g: chart_fit(t,g,a.channels,a.sweeps))
        _,trans0,_=fit(continuous)
        w,trace,z=fit(f)
        exact=word_e2(w,decoded,qw,tree,a.bits)
        np.testing.assert_allclose(exact,trace[-1],atol=2e-8,rtol=0.)
        dst=a.out/(arm+".npz")
        np.savez_compressed(dst,bits=a.bits,actual=qw,words=q.reshape(*uu.shape[:-1],-1),
                           u=decoded,w=w,tree_edges=tree)
        row=dict(shape=shape,global_projection_lb_continuous_Ha=floor0,
                 global_projection_lb_words_Ha=floor,
                 continuous_trace_Ha=trans0,word_trace_Ha=trace,
                 E2_exact_Ha=exact,rank=int(np.linalg.matrix_rank(z,tol=1e-8)),
                 archive_sha256=sha(dst),allocation=rec)
        rd["arms"][arm]=row
        path.write_text(json.dumps(rd,indent=2)+"\n")
        print(arm,shape,"word E2",exact,"continuous",trans0[-1],
              "new atoms",sum(v["new_atoms"] for v in rec),flush=True)
        if best is None or exact<best[0]:
            best=(exact,arm,qw,shape)
        if not a.cost_only_best:
            row["resources"]=costs(qw,shape,a.bits)[:8]
            path.write_text(json.dumps(rd,indent=2)+"\n")
            print(arm,"best exact static cost",row["resources"][0],flush=True)
    if a.cost_only_best:
        _,arm,qw,shape=best
        row=rd["arms"][arm]
        row["resources"]=costs(qw,shape,a.bits)[:8]
        path.write_text(json.dumps(rd,indent=2)+"\n")
        print(arm,"best exact static cost",row["resources"][0],flush=True)


if __name__=="__main__":
    main()
