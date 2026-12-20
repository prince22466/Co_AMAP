"""Compare common orbital bases for the pinned FeMoCo integral tensor only."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment

from fe_veronese_gn import PairBasis, exact_error, quantize, target_fe
from coord_channels import top_psd


def abs_basis(a, b):
    z, v = np.linalg.eigh(a)
    return v[:, np.argsort(np.abs(z))[::-1][:b]]


def joint_diagonalize(mats, v, sweeps):
    """Monotonic weighted diagonal energy within a fixed active subspace."""
    v = v.copy()
    m = v.T @ mats @ v
    before = float(np.square(np.diagonal(m, axis1=-2, axis2=-1)).sum())
    for _ in range(sweeps):
        n = v.shape[-1]
        for p in range(n-1):
            for q in range(p+1,n):
                diff = .5 * (m[:,p,p] - m[:,q,q])
                off = m[:,p,q]
                theta = .25 * np.arctan2(2.*np.vdot(diff,off), np.vdot(diff,diff)-np.vdot(off,off))
                if abs(theta) < 1.e-10:
                    continue
                rot = np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
                ix = [p,q]
                v[:,ix] = v[:,ix] @ rot
                m[:,:,ix] = m[:,:,ix] @ rot
                m[:,ix,:] = rot.T @ m[:,ix,:]
    after = float(np.square(np.diagonal(m, axis1=-2, axis2=-1)).sum())
    if after + 1.e-10 < before:
        raise ArithmeticError("Jacobi objective fell")
    np.testing.assert_allclose(m, v.T @ mats @ v, atol=1e-10)
    return v, before, after


def partition(pair, eigenv, eigval, mats, r, b, c, mode, seed):
    picks = np.arange(r, r*c)
    if mode == "contiguous":
        return np.arange(r*c).reshape(r,c)
    if mode == "random":
        alt = np.random.default_rng(seed).permutation(picks)
        return np.c_[np.arange(r),alt.reshape(r,c-1)]
    basis = np.asarray([abs_basis(x,b).T for x in mats[:r]])
    features = pair.feature(basis).reshape(-1,len(pair.i))
    scores = np.square((features @ eigenv[:,picks]).reshape(r,b,-1)).sum(axis=1)
    slots = np.repeat(np.arange(r),c-1)
    # Weighted capture, computed before fitting or quantization.
    ij, col = linear_sum_assignment(-(scores[:, :] * eigval[picks])[slots])
    groups = [[] for _ in range(r)]
    for i, j in zip(ij, col):
        groups[slots[i]].append(int(picks[j]))
    out = np.c_[np.arange(r),np.sort(groups,axis=-1)]
    np.testing.assert_array_equal(np.sort(out.ravel()),np.arange(r*c))
    return out


def cross_select(pair, v, mats, edges, bits):
    """Select legal angle-word atoms by explained projected mode energy."""
    b = v.shape[1]
    i, j = np.triu_indices(b, k=1)
    vp, vm = (v[:,i]+v[:,j]).T/np.sqrt(2.), (v[:,i]-v[:,j]).T/np.sqrt(2.)
    pool = np.concatenate((v.T,vp,vm),axis=0)
    rounded,_ = quantize(pool[None,:],edges,bits)
    f = pair.feature(rounded[0])
    gram = f @ f.T
    x = f @ (mats[:,pair.i,pair.j]*pair.d).T
    diagonal = np.diag(gram).copy()
    ids = []
    for _ in range(b):
        need = np.divide(np.square(x).sum(axis=1),diagonal,
                         out=np.zeros_like(diagonal),where=diagonal>1.e-7)
        idx = int(np.argmax(need))
        if diagonal[idx] <= 1.e-7 or idx in ids:
            raise ArithmeticError('No independent angle-word atom')
        ids.append(idx)
        a = gram[:,idx]/np.sqrt(diagonal[idx])
        y = x[idx].copy()/np.sqrt(diagonal[idx])
        x -= a[:,None] * y[None,:]
        gram -= a[:,None] * a[None,:]
        diagonal -= a*a
    return pool[ids].T, sum(i>=b for i in ids)


def fixed_refit(pair, target, u, c, sweeps):
    f = pair.feature(u)
    r,b,p = f.shape
    left,s,q = np.linalg.svd(f, full_matrices=False)
    active = s>s[:,:1]*1.e-8
    q[~active] = 0.
    flat = q.reshape(r*b,p)
    projected = (flat @ target).reshape(r,b,p) @ q.swapaxes(1,2)
    cross = (flat @ flat.T).reshape(r,b,r,b).transpose(0,2,1,3).copy()
    cross_t = cross.swapaxes(2,3)
    residual = projected.copy()
    gs = np.zeros_like(projected)
    factors = np.zeros((r,b,c),dtype=np.float64)
    target_norm2 = float(np.square(target).sum())
    tr = []
    for _ in range(sweeps):
        for g in range(r):
            fc = top_psd(residual[g]+gs[g],c,active[g])
            gm = fc @ fc.T
            residual += cross[:,g] @ (gs[g]-gm) @ cross_t[:,g]
            gs[g], factors[g] = gm,fc
        tr.append(np.sqrt(max(0.,target_norm2-np.sum(gs*(projected+residual)))))
    w = left @ np.divide(factors,s[:,:,None],out=np.zeros_like(factors),where=active[:,:,None])
    err = exact_error(pair,target,u,w)
    np.testing.assert_allclose(tr[-1],err,atol=5.e-9,rtol=1.e-11)
    if np.any(np.diff(tr)>1.e-10):
        raise ArithmeticError("Coordinate PSD error rose")
    return w, tr


def run_dim(pair,target,eigenv,eigval,mats,edges,config,args):
    r,b,c,bits = config
    results = []
    best = None
    for gmode in args.group_modes:
        groups = partition(pair,eigenv,eigval,mats,r,b,c,gmode,args.seed)
        for mode in args.basis_modes:
            aux = []
            orbitals = []
            cross_count = 0
            for ids in groups:
                ms = mats[ids]
                main = ms[0]
                if mode == "anchor":
                    v = abs_basis(main,b)
                else:
                    m = np.sum(ms @ ms, axis=0)
                    _,v = np.linalg.eigh(m)
                    v = v[:,-b:]
                    v = v @ abs_basis(v.T @ main @ v,b)
                    if mode in {"jacobi","cross"}:
                        v,stat1,stat2 = joint_diagonalize(ms,v,args.jacobi_sweeps)
                        aux.append([stat1,stat2])
                    if mode == "cross":
                        v,count = cross_select(pair,v,ms,edges,bits)
                        cross_count += count
                orbitals.append(v.T)
            u = np.asarray(orbitals)
            uq,words = quantize(u,edges,bits)
            wc, trc = fixed_refit(pair,target,u,c,args.refit_sweeps)
            wq, trq = fixed_refit(pair,target,uq,c,args.refit_sweeps)
            name = f"r{r}b{b}c{c}bits{bits}-{gmode}-{mode}"
            row = {"name":name,"shape":[r,b,c],"precision":bits,"grouping":gmode,"basis":mode,
                   "continuous_e2_ha":trc[-1],"word_e2_ha":trq[-1],"continuous_trace":trc,
                   "word_trace":trq,"groups":groups.tolist()}
            if mode == "cross":
                row["cross_atoms_selected"] = cross_count
            if aux:
                row["joint_diagonal_energy_before_after"] = np.sum(aux,axis=0).tolist()
            results.append(row)
            print(json.dumps({k:v for k,v in row.items() if k not in {"groups","continuous_trace","word_trace"}}),flush=True)
            if best is None or trq[-1] < best[0]:
                best = (trq[-1],name,u,wc,uq,wq,words)
    _,name,u,wc,uq,wq,words = best
    with (args.out/(name+".npz")).open("xb") as f:
        np.savez_compressed(f,u=uq,w=wq,words=words,tree_edges=edges,bits=bits,continuous_u=u,continuous_w=wc)
    return results


def selftest():
    rng=np.random.default_rng(42)
    v=np.linalg.qr(rng.standard_normal((7,7)))[0]
    m=(v*rng.standard_normal((5,7))[:,None,:]) @ v.T
    x,b,a=joint_diagonalize(m,np.eye(7),12)
    np.testing.assert_allclose(a,np.square(m).sum(),atol=1.e-10)
    np.testing.assert_allclose(x.T@x,np.eye(7),atol=1.e-12)
    if not b<a:
        raise ArithmeticError('Jacobi fixture failed to recover joint diagonalization')
    p=PairBasis(4)
    star=np.c_[np.zeros(3,dtype=int),np.arange(1,4)]
    ax=np.eye(4)[:,:3]
    sym=np.zeros((1,4,4))
    sym[0,0,1]=sym[0,1,0]=1.
    selected,count=cross_select(p,ax,sym,star,8)
    if count==0:
        raise ArithmeticError('Cross fixture did not expose a required mixed atom')
    np.testing.assert_allclose(np.linalg.norm(selected,axis=0),1.)
    u=np.eye(4).reshape(2,2,4)
    w=np.array([[[1.,0.],[0.,2.]],[[3.,0.],[0.,4.]]])
    xs=(w.swapaxes(1,2)@p.feature(u)).reshape(4,-1)
    tgt=xs.T@xs
    _,tr=fixed_refit(p,tgt,u,2,2)
    np.testing.assert_allclose(tr[-1],0.,atol=1.e-10)
    print('PASS: Jacobi covariance transport/monotonicity, commuting recovery, cross-atom fixture, and exact frozen PSD reconstruction',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tree",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--shape",type=int,nargs=4,action="append")
    p.add_argument("--group-modes",nargs="+",default=["compat","contiguous","random"],choices=["compat","contiguous","random"])
    p.add_argument("--basis-modes",nargs="+",default=["anchor","covariance","jacobi"],choices=["anchor","covariance","jacobi","cross"])
    p.add_argument("--refit-sweeps",type=int,default=5)
    p.add_argument("--jacobi-sweeps",type=int,default=4)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--selftest",action="store_true")
    args=p.parse_args()
    if args.selftest:
        selftest()
        if args.out is None:
            return
    if args.tree is None or args.out is None:
        p.error("--tree and --out are required")
    args.out.mkdir(parents=True,exist_ok=False)
    with np.load(args.tree,allow_pickle=False) as archive:
        edges=archive["tree_edges"].copy()
    pair,target=target_fe()
    settings=args.shape or [[16,20,20,8],[27,15,12,7]]
    if args.refit_sweeps<1 or args.jacobi_sweeps<1:
        p.error("sweeps must be positive")
    for r,b,c,bits in settings:
        if r<1 or not 1<=c<=b<=pair.n or not 2<=bits<=16 or r*c>len(target):
            p.error("shape requires positive R,C<=B<=N, 2<=bits<=16, R*C no larger than the packed spectrum")
    k=max(r*c for r,b,c,bits in settings)
    e,q=eigh(target,subset_by_index=[len(target)-k,len(target)-1],check_finite=False)
    e,q=e[::-1].copy(),q[:,::-1].copy()
    mats=pair.matrix(q.T)*np.sqrt(e)[:,None,None]
    out={"scope":"Original FeMoCo E2 only. Not a full verifier or score.","refit_sweeps":args.refit_sweeps,
         "jacobi_sweeps":args.jacobi_sweeps,"seed":args.seed,"tree_sha256":hashlib.sha256(args.tree.read_bytes()).hexdigest(),
         "settings":settings,"rows":[]}
    for config in settings:
        out["rows"].extend(run_dim(pair,target,q,e,mats,edges,config,args))
        (args.out/"summary.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
