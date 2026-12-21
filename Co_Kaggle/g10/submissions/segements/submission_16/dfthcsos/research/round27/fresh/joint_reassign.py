"""Reallocate FeMoCo orbitals across old/new groups, with exact paired refits."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, norm, qr
from quantized_pursuit import read_target
from teacher_union import global_projection_floor, word_e2
from donor_reallocation import refit
from wave_profile import solve_group

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def compress(F, res):
    q = qr(F.T, mode="economic", check_finite=False)[0]
    B = F @ q
    assert np.max(np.abs(B @ q.T - F)) < 2e-10
    H = q.T @ res @ q
    return q, B, (H + H.T) * 0.5

def fit_basis(B):
    l, s, v = np.linalg.svd(B, full_matrices=False)
    use = s > max(s[0]*2e-10, 1e-14)
    return (l[:, use]/s[use]), v[use]

def joint_objective(X, H):
    Z = X.reshape(-1, X.shape[-1])
    return float(np.sum((Z @ Z.T)**2) - 2*np.vdot(Z@H, Z))

def fit_pair(B, H, ids, X0, cap, sweeps):
    factors = [fit_basis(B[i]) for i in ids]
    r = len(H)
    X = np.zeros((2,cap,r))
    W = np.zeros((2,len(ids[0]),cap))
    for k,(inv, v) in enumerate(factors):
        X[k] = (X0[k]@v.T)@v
        W[k] = inv@(v@X0[k].T)
    for k in range(sweeps):
        for j in (0,1) if k%2 == 0 else (1,0):
            inv, v = factors[j]
            pv = X[1-j]@v.T
            h = v@H@v.T - pv.T@pv
            ev,q=eigh((h+h.T)*.5, check_finite=False)
            ix=np.flatnonzero(ev>0)[-cap:]
            z=q[:,ix]*np.sqrt(ev[ix])
            X[j].fill(0.); X[j,:len(ix)]=z.T@v
            W[j].fill(0.); W[j,:,:len(ix)]=inv@z
    return joint_objective(X,H), W, X

def candidate_swaps(B,H,W,X):
    b = W.shape[1]
    combine = X.reshape(-1,len(H))
    residual = H - combine.T@combine
    potentials = []
    for k in (0,1):
        kept = B[k*b:(k+1)*b]
        offer = B[(1-k)*b:(2-k)*b]
        _, v = fit_basis(kept)
        p = offer-(offer@v.T)@v
        size=np.linalg.norm(p,axis=1)
        p /= np.maximum(size[:,None],1e-16)
        m=p@residual
        # Exact paired PSD profiles decide acceptance, not this relaxed capture.
        benefit=2*np.square(m@v.T).sum(axis=1)+np.maximum(np.einsum("nd,nd->n",m,p),0.)**2
        benefit[size<1e-10]=0.
        potentials.append(benefit)
    costs=np.linalg.norm(W,axis=-1)**2
    rks=np.argsort(np.argsort(costs,axis=1),axis=1)/(b-1)
    b0, b1=potentials
    upper=b1[:,None]+b0[None,:]
    upper/=max(upper.max(),1e-30)
    upper -= .24*(rks[0,:,None]+rks[1,None,:])
    # Force coverage of both smallest-loss outgoing rows and strongest
    # incoming prospects, followed by some multi-ray changes.
    top=np.argsort(upper,axis=None)[::-1]
    flat = [(int(t//b),int(t%b)) for t in top[:120]]
    paired=[]
    for ij in flat:
        if sum(ij[0]==ab[0] for ab in paired)<3 and sum(ij[1]==ab[1] for ab in paired)<3:
            paired.append(ij)
        if len(paired)==16:break
    for z in [(int(np.argmin(costs[0])),int(np.argmin(costs[1]))),
              (int(np.argmax(b1)),int(np.argmin(costs[1]))),
              (int(np.argmin(costs[0])),int(np.argmax(b0)))]:
        if z not in paired:paired.append(z)
    unique=[]
    for h in flat:
        if any(h[0]==p[0] or h[1]==p[1] for p in unique):continue
        unique.append(h)
        if len(unique)==5:break
    yield (), np.arange(2*b).reshape(2,b)
    for item in [tuple([ij]) for ij in paired]+[tuple(unique[:k]) for k in (2,3,5) if len(unique)>=k]:
        ix=np.arange(2*b).reshape(2,b)
        for i,j in item:
            ix[0,i],ix[1,j]=ix[1,j],ix[0,i]
        yield item,ix

def choose_pair(t,pair,u,w,h,old=33):
    X=w.transpose(0,2,1)@pair.feature(u)
    xx=X.reshape(-1,len(t))
    residual=t-xx.T@xx
    M=X[:old].reshape(-1,len(t))@residual@X[h].T
    g=np.linalg.norm(M.reshape(old,w.shape[-1],w.shape[-1]),axis=(1,2))
    denom=np.maximum(np.linalg.norm(X[:old],axis=(1,2)),1e-10)**.65
    return g/denom

def exchange(t,pair,u,w,words,fixed_pairs,sweeps,method):
    u,w,words=u.copy(),w.copy(),words.copy()
    X=w.transpose(0,2,1)@pair.feature(u)
    x=X.reshape(-1,len(t)); residual=t-x.T@x
    b,c=w.shape[1:]
    logs=[]
    for g,h in fixed_pairs:
        ij=np.array((g,h))
        p0=X[ij]
        M=residual+sum(v.T@v for v in p0)
        F=pair.feature(u[ij]).reshape(2*b,-1)
        q,B,H=compress(F,M)
        X0=p0@q
        best=None
        control=None
        pool = [((),np.arange(2*b).reshape(2,b))] if method=="adapt" else list(candidate_swaps(B,H,w[ij],X0))
        sense=joint_objective(X0,H)
        cand_count=0
        for change,ids in pool:
            v,W1,X1=fit_pair(B,H,ids,X0,c,sweeps)
            if not change:control=v
            if best is None or v<best[0]-1.e-12:
                best=(v,change,ids,W1,X1)
            cand_count+=1
        v,change,ids,W1,X1=best
        assert v <= sense+1.e-9 and v<=control+1.e-10
        Wstrong=F[ids];xnew=X1@q.T
        np.testing.assert_allclose(W1.transpose(0,2,1)@Wstrong,xnew,rtol=0.,atol=5.e-9)
        u[ij]=u[ij].reshape(2*b,-1)[ids]
        w[ij]=W1
        words[ij]=words[ij].reshape(2*b,-1)[ids]
        X[ij]=xnew
        residual=M-sum(x.T@x for x in xnew)
        card=dict(pair=[int(g),int(h)],swaps=[list(x) for x in change],
                  tested=cand_count,match_local_no_exchange_delta_sq=sense-control,
                  ownership_gain_sq=control-v,E2_Ha=float(norm(residual)))
        print(method,card,flush=True)
        logs.append(card)
    x=X.reshape(-1,len(t))
    np.testing.assert_allclose(residual,t-x.T@x,rtol=0.,atol=2.e-9)
    return u,w,words,logs

def adapt(t,pair,u,w,words,edges,bits,order,steps,method):
    X=w.transpose(0,2,1)@pair.feature(u)
    x=X.reshape(-1,len(t))
    residual=t-x.T@x
    log=[]
    dh=np.pi/(1<<(bits-1))
    for g in order:
        M=residual+X[g].T@X[g]
        a0=joint_objective(X[g][None,:],M)
        v,nwords,nu,nw,nx,rec=solve_group(words[g],M,pair,edges,w.shape[-1],dh,method,steps,.35,5.)
        assert v <= a0+2e-8,(v,a0)
        u[g],w[g],words[g],X[g]=nu,nw,nwords,nx
        residual=M-nx.T@nx
        rec.update(group=int(g),fit_gain_sq=a0-v,E2_Ha=float(norm(residual)))
        print(method,rec,flush=True)
        log.append(rec)
    return u,w,words,log

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("expanded",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--old-groups",type=int,default=33)
    p.add_argument("--steps",type=int,default=45);p.add_argument("--sweeps",type=int,default=3)
    p.add_argument("--same-role-pairs",type=int,default=3);p.add_argument("--adapt-extras",type=int,default=6)
    p.add_argument("--arms",nargs="+",default=["fixed","adapt","swap"],choices=("fixed","adapt","swap"))
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    t,pair,edge0=read_target(a.s14)
    d=dict(np.load(a.expanded,allow_pickle=False));u0=d["u"];w0=d["w"];v0=d["words"]
    bits=int(d["bits"]);edges=d["tree_edges"]
    old=a.old_groups; r,b,c=w0.shape
    assert 1 <= r-old <= 6 and b==59 and bits==7
    pairs=[]
    for h in range(old,r):
        g=np.argsort(-choose_pair(t,pair,u0,w0,h,old=old),kind="stable")[:a.same_role_pairs]
        pairs.extend((int(j),int(h)) for j in g)
    # Same score-guided physical visits in all arms, independent of successful swaps.
    old_priority=np.sum([choose_pair(t,pair,u0,w0,h,old=old) for h in range(old,r)],axis=0)
    order=list(dict.fromkeys([h for h in range(old,r)]+[g for g,h in pairs]+np.argsort(-old_priority,kind="stable")[:a.adapt_extras].tolist()))
    r0=word_e2(w0,u0,d["actual"],edges,bits)
    rec=dict(seed_sha256=sha(a.expanded),s14_sha256=sha(a.s14),initial_E2_Ha=r0,
             pairs=pairs,visits=order,steps=a.steps,refit_sweeps=a.sweeps,arms={})
    out=a.out/"receipt.json"
    for arm in a.arms:
        u,w,words,ex=exchange(t,pair,u0,w0,v0,pairs,2,"swap" if arm=="swap" else "adapt")
        u,w,words,local=adapt(t,pair,u,w,words,edges,bits,order,a.steps,("frozen" if arm=="fixed" else "metric"))
        sampled,trace=refit(t,pair,u,w,a.sweeps)
        actual=np.concatenate((d["actual"][:76],words.reshape(-1,len(edges))))
        E2=word_e2(sampled,u,actual,edges,bits)
        lo=global_projection_floor(t,pair.feature(u))
        assert abs(E2-trace[-1])<2e-8
        dest=a.out/f"{arm}.npz"
        np.savez_compressed(dest,u=u,w=sampled,bits=d["bits"],tree_edges=edges,actual=actual,words=words)
        rec["arms"][arm]=dict(E2_Ha=E2,span_floor_Ha=lo,archive_sha256=sha(dest),exchange=ex,orbit=local,last_refits=trace)
        out.write_text(json.dumps(rec,indent=2)+"\n")
        print("final",arm,E2,lo,sha(dest),flush=True)

if __name__=="__main__":
    main()
