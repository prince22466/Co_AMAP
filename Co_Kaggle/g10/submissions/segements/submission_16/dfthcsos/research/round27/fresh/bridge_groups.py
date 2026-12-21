"""Fit molecular residual groups with exact compressed PSD anchor selection."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, qr, norm

from quantized_pursuit import read_target, fit_block
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from teacher_union import global_projection_floor, word_e2
from donor_reallocation import refit

PIN="e708f2a3943502ae26e557e5cde82174653ed8ceae86187babe0354a6ca7ba87"

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def select(R, seed, F, allowed, slots, c):
    z=qr(seed.T,mode="economic",check_finite=False)[0].T
    zr=z@R
    f=F-(F@z.T)@z
    fr=f@R
    rows=[]
    for typ in slots:
        den=np.linalg.norm(f,axis=1)
        mix=fr@z.T
        diag=np.einsum("nd,nd->n",f,fr)
        s2=np.maximum(den**2,1e-22)
        cm=mix/np.sqrt(s2[:,None])
        cd=diag/s2
        merit=2.*np.square(cm).sum(axis=1)+np.square(np.maximum(cd,0.))
        mask=allowed[typ].copy()
        mask[rows]=False
        merit[~mask | (den<1e-9)]=-np.inf
        short=np.argsort(merit,kind="stable")[-8:][::-1]
        dim=len(z)
        a=np.empty((dim+1,dim+1))
        m=zr@z.T
        a[:-1,:-1]=(m+m.T)*.5
        win=(-np.inf,None)
        for k in short:
            if not np.isfinite(merit[k]):continue
            a[-1,:-1]=a[:-1,-1]=cm[k]
            a[-1,-1]=cd[k]
            ev=eigh(a,subset_by_index=(max(0,dim+1-c),dim),eigvals_only=True,check_finite=False)
            cap=float(np.square(np.maximum(ev,0.)).sum())
            if cap>win[0]:win=cap,int(k)
        assert win[1] is not None
        k=win[1]
        u=f[k]/den[k]
        ur=fr[k]/den[k]
        d=f@u
        f-=np.outer(d,u)
        fr-=np.outer(d,ur)
        z=np.vstack((z,u))
        zr=np.vstack((zr,ur))
        rows.append(k)
    assert np.max(np.abs(z@z.T-np.eye(len(z))))<1e-8
    return rows

def seed_slots(seed_counts, b, anchors):
    initial=seed_counts
    new=b-initial-anchors
    if anchors:
        # Keep a common fresh prefix, then interleave anchors with further
        # fresh words. This exposes useful couplings during the pursuit.
        order=[]
        for i in range(new):
            if i>=9 and (i-9)%2==0 and order.count("old")<anchors:
                order.append("old")
            order.append("new")
        order += ["old"]*(anchors-order.count("old"))
    else:
        order=["new"]*new
    assert len(order)==b-initial and order.count("old")==anchors
    return order

def fit(t,pair,base,positive,projected,old_anchor_count=17,sweeps=3):
    U=base["u"];W=base["w"];A=base["actual"]
    n=len(U[0,0]); r,b,c=W.shape
    N=r*b
    edges=base["tree_edges"];bits=int(base["bits"]);scale=(1<<(bits-1))
    pos=positive["words"][r:]
    k0=12
    fixed_seed=pos[:,:k0].copy()
    old=A[n:]
    old_keys={w.tobytes() for w in old}
    seeds={w.tobytes() for w in fixed_seed.reshape(-1,n-1)}
    ar=np.vstack((pos[:,k0:].reshape(-1,n-1),projected)).astype(A.dtype)
    new=np.unique(ar,axis=0)
    new=np.asarray([w for w in new if w.tobytes() not in old_keys|seeds])
    num_new=len(new)
    old_feat=pair.feature(U).reshape(N,-1)
    old_key=np.unique(old,axis=0,return_index=True)[1]
    pool=np.vstack((new,old[old_key]))
    F=pair.feature(reconstruct_u_vectors(pool/scale,edges))
    fpos=pair.feature(reconstruct_u_vectors(fixed_seed.reshape(-1,n-1)/scale,edges)).reshape(len(pos),k0,-1)
    x=W.transpose(0,2,1)@old_feat.reshape(r,b,-1)
    xx=x.reshape(-1,len(t))
    R=t-xx.T@xx
    u0=[];w0=[];a0=[];notes=[]
    unused=np.ones(len(pool),bool)
    is_new=np.arange(len(pool))<num_new
    for j in range(len(pos)):
        slots=seed_slots(k0,b,old_anchor_count)
        seed=fpos[j]
        if old_anchor_count:
            # Just use deterministic top 128 residual couplers to the
            # group's seeded physical ray span as anchor proposals.
            q=qr(seed.T,mode="economic",check_finite=False)[0]
            m=F[num_new:]@(R@q)
            power=np.sum(m*m,axis=1)
            roster=np.argsort(power,kind="stable")[-128:]+num_new
        else:roster=np.empty(0,dtype=int)
        roster=np.r_[np.flatnonzero(is_new&unused),roster]
        roster_new=is_new[roster]
        row=roster[select(R,seed,F[roster],{"new":roster_new,"old":~roster_new},slots,c)]
        unused[row[is_new[row]]]=False
        words=np.vstack((fixed_seed[j],pool[row]))
        u=reconstruct_u_vectors(words/scale,edges)
        value,w,z=fit_block(R,pair.feature(u),c)
        R-=z.T@z
        u0.append(u);w0.append(w);a0.append(words)
        rec=dict(group=r+j,nfresh=b-old_anchor_count,nanchors=old_anchor_count,
                 local_E2_Ha=float(norm(R)),coefficient_capture_sq=value)
        print(rec,flush=True)
        notes.append(rec)
    u=np.concatenate((U,np.asarray(u0)))
    w0=np.concatenate((W,np.asarray(w0)))
    a0=np.vstack((A,np.asarray(a0).reshape(-1,n-1)))
    fit,trace=refit(t,pair,u,w0,sweeps)
    e2=word_e2(fit,u,a0,edges,bits)
    floor=global_projection_floor(t,pair.feature(u))
    assert abs(e2-trace[-1])<2e-8
    return dict(u=u,w=fit,bits=bits,tree_edges=edges,actual=a0,words=a0[n:].reshape(len(u),b,n-1)),dict(E2_Ha=e2,span_floor_Ha=floor,visits=notes,trace=trace)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for x in ("s14","seed","positive","projected","out"):
        p.add_argument(x,type=Path)
    p.add_argument("--anchors",type=int,nargs="+",default=[0,17])
    a=p.parse_args()
    assert sha(a.seed)==PIN
    a.out.mkdir(parents=True,exist_ok=False)
    t,pair,edges=read_target(a.s14)
    base=dict(np.load(a.seed,allow_pickle=False)); positive=dict(np.load(a.positive,allow_pickle=False))
    assert positive["w"].shape==(36,59,28)
    receipt=json.loads(a.projected.read_text())
    assert receipt["seed_sha256"]==PIN
    projected=np.asarray(receipt["arms"]["from_joint_modes"]["extra_word_tables"])
    rec=dict(seed_sha256=PIN,positive_sha256=sha(a.positive),projected_sha256=sha(a.projected),s14_sha256=sha(a.s14),arms={})
    for k in a.anchors:
        d,res=fit(t,pair,base,positive,projected,k)
        arm=a.out/f"anchors{k}.npz"
        np.savez_compressed(arm,**d)
        res.update(archive_sha256=sha(arm))
        rec["arms"][str(k)]=res
        (a.out/"receipt.json").write_text(json.dumps(rec,indent=2)+"\n")
        print(k,res,flush=True)
if __name__=="__main__":
    main()
