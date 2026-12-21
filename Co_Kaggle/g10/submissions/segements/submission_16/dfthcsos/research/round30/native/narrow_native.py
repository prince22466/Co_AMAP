"""Fixed original FeMoCo: matched compression of the Round 19 physical cohorts."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, norm, qr
from scipy.linalg.blas import dger
from quantized_pursuit import read_target
from channel_frontier import local_psd, refit
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors


def compress(gram, cross, width, mode, rng):
    """Select a nested subset from one rounded physical group.
    
    cross[i,j] is the inner product of ray i with weighted teacher
    channel j. Deleting ray i increases residual channel norm by
    ||(gram^-1 cross)[i]||²/(gram^-1)[i,i]. Recompute this exact
    conditional loss after each deletion by Schur downdating.
    """
    raw_rows = len(gram)
    if mode == "random":
        return np.sort(rng.choice(raw_rows, width, replace=False))
    vals, vecs = eigh(gram, check_finite=False)
    if vals[0] <= 1e-10 * vals[-1]:
        raise ArithmeticError(f"singular physical basis: {vals[0]:.4g}")
    prec = (vecs / vals) @ vecs.T
    z = prec @ cross
    chosen = np.arange(raw_rows)
    if mode == "magnitude":
        return np.sort(np.argsort(np.sum(z*z, axis=1), kind="stable")[-width:])
    if mode != "conditional":
        raise ValueError(mode)
    while len(chosen) > width:
        losses = np.sum(z*z, axis=1) / np.diag(prec)
        i = int(np.argmin(losses))
        keep = np.arange(len(chosen)) != i
        col = prec[keep,i]
        z = z[keep] - (col / prec[i,i])[:,None] * z[i]
        prec = prec[np.ix_(keep,keep)] - np.outer(col,col) / prec[i,i]
        chosen = chosen[keep]
    return chosen


def basis(F):
    """Return rank-revealing orthonormal basis for the union of rows."""
    Q, r, _ = qr(F.T, mode="economic", pivoting=True, check_finite=False)
    rank = np.count_nonzero(np.abs(r.diagonal()) > 1e-9 * abs(r[0,0]))
    Q = Q[:, :rank]
    details = dict(rank=int(rank), max_observed_projection_error=0.)
    # Use direct residual checks as well as pivots; this is a numerical
    # witness for these rows, not a proof over all b7 dictionaries.
    for fs in np.array_split(F, max(1,len(F)//64)):
        dev = fs - (fs @ Q) @ Q.T
        details["max_observed_projection_error"] = max(
            details["max_observed_projection_error"], float(np.max(np.linalg.norm(dev, axis=1))))
    if details["max_observed_projection_error"] > 2e-8:
        raise ArithmeticError(f"Untrustworthy union basis: {details}")
    return Q, details


def complementary(H, F, teachers, parents, core, width, redistributed=False):
    """Fill matched physical quotas using exact one-sided global leverage.

    If q is the new normalized residual direction, ||H q||² is the
    decrease in ||H(I-P)||². The final two-sided witness is separate.
    Optional transfer slots are routed to chemically affine groups.
    """
    R,B,N=F.shape
    r,head=core.shape
    native=parents[:,None]*B+core
    selected=[list(map(int,t)) for t in native]
    source=(np.arange(R*B) if redistributed else
            (parents[:,None]*B+np.arange(B)).ravel())
    pool=np.setdiff1d(source,native.ravel())
    a=F.reshape(R*B,N)[pool]
    Q, _=basis(F.reshape(R*B,N)[native.ravel()])
    F0=np.asfortranarray(a-(a@Q)@Q.T)
    Y=np.asfortranarray(F0@H)
    del Q,a
    norm2=np.einsum("ij,ij->i",F0,F0)
    power=np.einsum("ij,ij->i",Y,Y)
    owner_map=np.full(R,-1,np.int64)
    owner_map[parents]=np.arange(r)
    owner=owner_map[pool//B]
    open_slots=np.full(r,width-head)
    borrowed=np.zeros(r,dtype=np.int64)
    # Convert affinity to a within-group scale so very strong teacher
    # cohorts cannot attract every transferred ray. Own groups always
    # get first refusal when eligible.
    affinity=None
    if redistributed:
        affinity=np.empty((len(pool),r))
        for g in range(r):
            X=teachers[parents[g]]
            v=np.square(F.reshape(R*B,N)[pool] @ X.T).sum(axis=1)
            affinity[:,g]=v/max(np.quantile(v,.975),1e-20)
    live=np.ones(len(pool),bool)
    known_decrease=0.
    for _ in range(r*(width-head)):
        affinity_choices=None
        if redistributed:
            own=(owner>=0)&(open_slots[np.maximum(owner,0)]>0)
            slots=(open_slots>0)&(borrowed<min(5,width-head))
            eligible=np.where(slots[None,:],affinity,-np.inf)
            route=np.argmax(eligible,axis=1)
            affinity_choices=eligible[np.arange(len(pool)),route]
            # Disallow a transfer unless the orbit carries positive
            # teacher signal in the destination (normalized top 2.5%).
            eligible=own | (affinity_choices>=.1)
            merit=np.where(eligible & live & (norm2>1.e-10),
                            power/np.maximum(norm2,1.e-30),-np.inf)
        else:
            assert np.min(owner)>=0
            merit=np.where((open_slots[owner]>0)&live&(norm2>1.e-10),
                            power/np.maximum(norm2,1.e-30),-np.inf)
        j=int(np.argmax(merit))
        if not np.isfinite(merit[j]):
            raise ArithmeticError("No linearly independent eligible ray left.")
        g=int(owner[j])
        if g<0 or open_slots[g]==0:
            g=int(route[j])
            borrowed[g]+=1
        selected[g].append(int(pool[j]))
        open_slots[g]-=1
        live[j]=False
        known_decrease+=float(merit[j])
        # Projection maintains F0=(I-P)F and Y=F0 H. The updates
        # subtract exact rank-one projections, independently of W.
        q=F0[j].copy()/np.sqrt(norm2[j])
        y=Y[j].copy()/np.sqrt(norm2[j])
        coef=F0@q
        dot=Y@y
        norm2-=coef**2
        power+=coef**2*np.dot(y,y)-2*coef*dot
        F0=dger(-1.,coef,q,a=F0,overwrite_a=1)
        Y=dger(-1.,coef,y,a=Y,overwrite_a=1)
        if sum(open_slots)%200==0:
            norm2=np.einsum("ij,ij->i",F0,F0)
            power=np.einsum("ij,ij->i",Y,Y)
    assert np.all(open_slots==0)
    return np.sort(np.array(selected),axis=1),dict(one_sided_squared_decrease=known_decrease,
                        transferred_count=int(borrowed.sum()),
                        retired_source_count=int(sum(int(k)//B not in parents for v in selected for k in v)),
                        core_rows_per_group=head)

def witness(H, F):
    """Unrestricted signed symmetric Gram minimum at this fixed orbital union."""
    Q, details = basis(F)
    HQ = H @ Q
    diff = H - Q @ ((Q.T @ HQ) @ Q.T)
    details["E2_span_floor_Ha"] = float(norm(diff))
    return details


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14", type=Path)
    p.add_argument("teacher", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--shape", nargs=3, type=int, default=[65,35,14])
    p.add_argument("--bits", type=int, default=7)
    p.add_argument("--sweeps", type=int, default=3)
    p.add_argument("--fit-cutoff", type=float, default=.10)
    p.add_argument("--arms", nargs="+", choices=["conditional","magnitude","random","complement","redistributed"],
                   default=["conditional", "magnitude", "random"])
    p.add_argument("--core", type=int, default=25)
    p.add_argument("--price", action="store_true")
    p.add_argument("--precision-control", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    H, pair, _ = read_target(a.s14)
    d = dict(np.load(a.teacher, allow_pickle=False))
    n = pair.n
    R, B, C = d["W"].shape
    r, b, c = a.shape
    assert 0 < r <= R and 0 < b <= B and 0 < c <= C
    tree, all_words = d["tree_edges"], d["angle_words"]
    inbits = 10
    assert a.bits <= inbits
    factor = 1 << (inbits - a.bits)
    low_words = np.rint(all_words / factor).astype(np.int64) % (1 << a.bits)
    teacher_words = all_words[n:]
    teacher_u = reconstruct_u_vectors(teacher_words / (1 << (inbits-1)), tree).reshape(R,B,n)
    np.testing.assert_allclose(teacher_u, d["U"], rtol=0., atol=5e-14)
    teacher_F = pair.feature(teacher_u)
    teacher_X = d["W"].transpose(0,2,1) @ teacher_F
    teacher_x = teacher_X.reshape(R*C,-1)
    teacher_error = float(norm(H - teacher_x.T @ teacher_x))
    local_sizes = np.sum(np.square(teacher_X @ teacher_X.transpose(0,2,1)),axis=(1,2))
    parents = np.sort(np.argsort(local_sizes, kind="stable")[-r:])
    active_u = reconstruct_u_vectors(low_words[n:]/(1 << (a.bits-1)),tree).reshape(R,B,n)
    active_F = pair.feature(active_u)
    targets = []
    grams = []
    for g in parents:
        # Keep the largest c native channels and weight them by the
        # sqrt of their amplitude. Crucially all ranking controls
        # use the same physical gauge-invariant teacher targets.
        X = teacher_X[g]
        ev,V = eigh(X@X.T,check_finite=False)
        Y = (V[:,-c:].T@X) * np.maximum(ev[-c:],0.)[:,None]**.25
        A = active_F[g]
        targets.append(A@Y.T)
        grams.append(A@A.T)
    sha = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
    receipt = dict(teacher_sha256=sha(a.teacher), fixed_target_sha256=sha(a.s14), teacher_shape=[R,B,C],
                   original_teacher_E2_Ha=teacher_error, teacher_bits=inbits, shape=[r,b,c],
                   bits=a.bits, parents=parents.tolist(), target_gate_Ha=.02, budget_cutoff_Ha=a.fit_cutoff,
                   matched_sweeps=a.sweeps, arms={})
    def emit():
        (a.out/"receipt.json").write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n")
    for mode in a.arms:
        rng=np.random.default_rng(81459)
        budget={}
        if mode in ("complement","redistributed"):
            assert 0 < a.core < b
            core=np.stack([compress(G,X,a.core,"conditional",rng) for G,X in zip(grams,targets)])
            id0,budget=complementary(H,active_F,teacher_X,parents,core,b,mode=="redistributed")
        else:
            offsets=np.stack([compress(G,X,b,mode,rng) for G,X in zip(grams,targets)])
            id0=parents[:,None]*B+offsets
        U=active_u.reshape(R*B,n)[id0]
        F=active_F.reshape(R*B,-1)[id0]
        words=low_words[n:][id0]
        record=witness(H,F.reshape(r*b,-1))
        record["kept_row_ids_sha256"]=hashlib.sha256(id0.astype("<i8").tobytes()).hexdigest()
        record.update(budget)
        grams0=[]
        warm=np.zeros((r,b,c))
        for j,g in enumerate(parents):
            L,s,V=np.linalg.svd(F[j],full_matrices=False)
            X=teacher_X[g]@V.T
            z=local_psd(X.T@X,c)
            warm[j,:,:len(z)]=(L/s)@z.T
            grams0.append(z@V)
        g0=np.concatenate(grams0)
        record["exact_E2_before_refits_Ha"]=float(norm(H-g0.T@g0))
        if a.precision_control and mode == "conditional" and a.bits != inbits:
            F_hi=teacher_F.reshape(R*B,-1)[id0]
            record["same_rows_native_precision"]=witness(H,F_hi.reshape(r*b,-1))
        receipt["arms"][mode]=record
        print(mode,{k:v for k,v in record.items() if k != "kept_row_indices"},flush=True)
        emit()
        if record["E2_span_floor_Ha"] > a.fit_cutoff:
            record["decision"]="Reject fixed support by span witness before further fitting or pricing."
            emit()
            continue
        cs,coef=refit(H,F,warm,[c],a.sweeps,return_weights=True)
        W=coef[c]
        table=np.concatenate((low_words[:n],words.reshape(r*b,-1)))
        df=a.out/f"{mode}.npz"
        np.savez_compressed(df,u=U,w=W,bits=a.bits,tree_edges=tree,words=words,actual=table)
        record.update(exact_refit=cs[c],archive_sha256=sha(df))
        if a.price:
            from oriented_pages import plan
            record["static_price"]=plan(table,a.bits,W.shape)
        emit()


if __name__=="__main__":
    main()
