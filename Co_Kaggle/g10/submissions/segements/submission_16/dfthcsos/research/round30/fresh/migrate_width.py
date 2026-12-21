"""Reseed wider fixed FeMoCo charts by migrating discarded channel directions."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, svd, norm

from quantized_pursuit import read_target, quantize, fit_block
from teacher_union import global_projection_floor, word_e2
from donor_reallocation import refit
from projective_cohort import improve
from rebuild_geodesics import eigenpool, PSDvalue

PIN="7b71b9f31cc4ce90da930fab56661dc4cbd70218f4bcd2523f792fc038c5908e"

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def compress(X,w,C):
    # Singular modes are intrinsic to the molecular factor chart and do
    # not depend on the input's LCU channel rotation or relabeling.
    U,S,V=svd(X,full_matrices=False,check_finite=False)
    W=w@U
    return W[:,:C], S[:C,None]*V[:C], W[:,C:], S[C:,None]*V[C:]

def groups_for_drop(D, E, extra):
    """Balanced sign-invariant affinities on discarded packed factors."""
    N,dim=D.shape
    s=np.linalg.norm(D,axis=1)
    A=D/np.maximum(s[:,None],1.e-16)
    response=np.einsum("nd,nd->n",A@E,A)
    quality=np.maximum(response,0.)+s*s
    P=np.square(A@A.T)
    centers=[int(np.argmax(quality))]
    for _ in range(extra-1):
        certainty=np.max(P[:,centers],axis=1)
        vals=quality*(1.-np.minimum(certainty,1.))
        vals[centers]=-np.inf
        centers.append(int(np.argmax(vals)))
    labels=np.full(N,-1,dtype=int)
    for k,i in enumerate(centers):labels[i]=k
    width=(N+extra-1)//extra
    for i in np.argsort(-quality,kind="stable"):
        if labels[i]>=0:continue
        sizes=np.bincount(labels[labels>=0],minlength=extra)
        v=np.asarray([np.mean(P[i,labels==j]) for j in range(extra)])
        bias=.15*P[i,centers]
        rank=v+bias
        rank[sizes>=width]=-np.inf
        labels[i]=int(np.argmax(rank))
    assert np.min(labels)==0 and np.max(np.bincount(labels))<=width
    return labels,quality

def pursue(F,E,B,C,base=None):
    """Exact bordered PSD gain with a cheap rank-one shortlist."""
    q=np.zeros((0,F.shape[1])) if base is None else base.copy()
    Z=F-(F@q.T)@q
    ZR=Z@E
    qr=q@E; use=[]
    chosen=[]
    for j in range(len(q),len(q)+B):
        den=np.linalg.norm(Z,axis=1)
        ds=np.maximum(den**2,1.e-22)
        dy=np.einsum("ij,ij->i",Z,ZR)/ds
        L=(ZR@q.T)/np.sqrt(ds[:,None])
        v=2.*(L*L).sum(axis=1)+np.maximum(dy,0.)**2
        v[den<2.e-8]=-np.inf
        v[use]=-np.inf
        if not np.any(np.isfinite(v)):break
        top=np.argsort(v,kind="stable")[-12:][::-1]
        A=np.empty((j+1,j+1))
        A[:-1,:-1]=qr@q.T
        best=(-np.inf,None); ntrial=0
        for k in top:
            if not np.isfinite(v[k]):continue
            A[:-1,-1]=A[-1,:-1]=L[k]
            A[-1,-1]=dy[k]
            val=PSDvalue(A,C)
            if val>best[0]+1.e-14:
                best=val,int(k)
            ntrial+=1
        val,k=best
        if k is None:break
        z=Z[k]/den[k]; r=ZR[k]/den[k]
        dd=Z@z
        Z-=np.outer(dd,z)
        ZR-=np.outer(dd,r)
        q=np.vstack((q,z))
        qr=np.vstack((qr,r))
        use.append(k)
        chosen.append((val,ntrial))
    assert len(use)==B and np.max(np.abs(q@q.T-np.eye(len(q))))<1.e-8
    return use,chosen

def make_seed(t,pair,d,R,C,method):
    u0,w0=d["u"],d["w"]
    F=pair.feature(u0)
    X0=w0.transpose(0,2,1)@F
    n0,B,C0=w0.shape
    T,X,DW,D=zip(*[compress(X0[g],w0[g],C) for g in range(n0)])
    W0=np.asarray(T); X=np.asarray(X)
    loss=np.asarray(D)
    DW=np.asarray(DW)
    Xf=X.reshape(-1,len(t))
    E0=t-Xf.T@Xf
    trunc=float(norm(E0))
    labels,quality=groups_for_drop(loss.reshape(-1,len(t)),E0,R-n0)
    latent=loss.reshape(-1,len(t))
    owner=np.arange(len(latent))//(C0-C)
    old_scores=np.linalg.norm(DW,axis=2)**2

    # Before adding new groups, every arm makes the same narrowed
    # coefficient pass with the original physical words exactly fixed.
    W0,trace0=refit(t,pair,u0,W0,1)
    X=W0.transpose(0,2,1)@F
    Xf=X.reshape(-1,len(t))
    E=t-Xf.T@Xf
    n=pair.n
    old_words=d["actual"][n:].reshape(n0,B,n-1)
    e=d["tree_edges"];bits=int(d["bits"])
    ws=[];du=[];dw=[];report=[]
    seen=set()
    original={x.tobytes() for x in old_words.reshape(-1,n-1)}
    for g in range(R-n0):
        val,v=eigh(E,subset_by_index=(len(E)-22,len(E)-1),check_finite=False)
        qpos=v[:,::-1].T
        bank,tw=eigenpool(pair,qpos,8)
        rr=np.flatnonzero(labels==g)
        donors=np.unique(owner[rr])
        n_cluster=len(rr)
        if method=="migrate":
            # Use two complementary donor lists: channels specific to
            # this cluster, and shared directions from the wider lost space.
            rank=rr[np.argsort(-quality[rr],kind="stable")[:22]]
            _,_,vv=svd(latent[rr],full_matrices=False,check_finite=False)
            directed=np.vstack((latent[rank]/np.maximum(np.linalg.norm(latent[rank],axis=1,keepdims=True),1.e-15),
                                 vv[:12]))
            a,tw2=eigenpool(pair,directed,6)
            donorscores=np.where(np.isin(np.arange(n0),donors)[:,None],old_scores,-np.inf)
            ix=np.argsort(-donorscores.reshape(-1),kind="stable")[:84]
            donor_orbs=u0.reshape(-1,n)[ix]
            bank=np.concatenate((bank,a,donor_orbs),axis=0)
        else:
            # Matched capacity and exact greedy profile budget; positive
            # and cross-oriented eigendirections of the real residual only.
            a,_=eigenpool(pair,qpos,12)
            bank=np.concatenate((a,np.asarray(tw).reshape(-1,n)),axis=0)
        word,U=quantize(bank,e,bits)
        unique=np.unique(word,axis=0,return_index=True)[1]
        ids=[int(i) for i in unique if word[i].tobytes() not in seen]
        words=word[ids];u=U[ids];f=pair.feature(u)
        take,pick=pursue(f,E,B,C)
        uu=u[take];aw=words[take]
        for z in aw:seen.add(z.tobytes())
        value,ww,x=fit_block(E,f[take],C)
        assert abs(value-pick[-1][0])<2.e-8
        E-=x.T@x
        rec=dict(group=n0+g,mode=method,candidate_pool=len(ids),lost_cluster_size=n_cluster,
                 cluster_donor_groups=donors.tolist(),new_to_original=sum(z.tobytes() not in original for z in aw),
                 exact_profiles=sum(x[1] for x in pick),capture_sq=value,E2_Ha=float(norm(E)))
        report.append(rec);print("seed",rec,flush=True)
        ws.append(aw);du.append(uu);dw.append(ww)
    return (np.concatenate((u0,np.asarray(du))),np.concatenate((W0,np.asarray(dw))),
            np.concatenate((old_words,np.asarray(ws))),report,trunc,trace0)

def remodel(t,pair,u,w,words,tables,n0,mode,a):
    X=w.transpose(0,2,1)@pair.feature(u)
    xx=X.reshape(-1,len(t))
    E=t-xx.T@xx
    old=np.argsort([-norm(g@E) for g in X[:n0]],kind="stable").tolist()
    # Coarsely interleave new specialists with the strongest old blocks.
    order=[]
    for k,g in enumerate(old):
        if k< len(u)-n0:order.append(n0+k)
        order.append(g)
    recs=[]
    u,w,words=u.copy(),w.copy(),words.copy()
    for rep in range(a.cycles):
        for g in order if rep%2==0 else order[::-1]:
            E0=E+X[g].T@X[g]
            grow=mode=="all" or (mode=="new" and g>=n0)
            z,ww,x,aw,rec=improve(u[g],w[g],words[g],pair,E0,tables["edges"],tables["bits"],
                                  a.rows,a.steps,"projective-round" if grow else "frozen",.46)
            u[g],w[g],words[g]=z,ww,aw
            X[g].fill(0.); X[g,:len(x)]=x
            nxt=E0-X[g].T@X[g]
            assert norm(nxt)<=norm(E)+2.e-8
            E=nxt
            rec.update(cycle=rep,group=int(g),old_group=bool(g<n0),E2_Ha=float(norm(E)))
            recs.append(rec)
            print("remodel",mode,rec,flush=True)
    return u,w,words,order,recs

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("archive",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--R",type=int,default=36);p.add_argument("--C",type=int,default=22)
    p.add_argument("--steps",type=int,default=22);p.add_argument("--rows",type=int,default=42)
    p.add_argument("--cycles",type=int,default=1);p.add_argument("--refits",type=int,default=3)
    p.add_argument("--arms",nargs="+",default=("spectral","migrate","migrate-new","migrate-all"),
                   choices=("spectral","migrate","migrate-new","migrate-all","spectral-all"))
    a=p.parse_args()
    assert sha(a.archive)==PIN
    assert a.R in (35,36,37) and 20<=a.C<=24
    a.out.mkdir(parents=True,exist_ok=False)
    d=dict(np.load(a.archive,allow_pickle=False));u0=d["u"];w0=d["w"];A0=d["actual"]
    n0,B,C0=w0.shape; assert (n0,B,C0)==(33,64,28)
    bits=int(d["bits"]);edges=d["tree_edges"]
    t,pair,edges0=read_target(a.s14)
    n=pair.n
    results=dict(seed_sha256=sha(a.archive),s14_sha256=sha(a.s14),target_shape=[a.R,B,a.C],
                 initial_E2_Ha=word_e2(w0,u0,A0,edges,bits),rows=a.rows,cycles=a.cycles,
                 steps=a.steps,refits=a.refits,arms={})
    f=a.out/"receipt.json";seeds={}
    for arm in a.arms:
        key=arm.split("-")[0]
        if key not in seeds:
            u,w,word,seed,tr,ts=make_seed(t,pair,d,a.R,a.C,key)
            seeds[key]=u,w,word,seed,tr,ts
        u,w,word,seed,tr,ts=seeds[key]
        mode=arm.rsplit("-",1)[1] if "-" in arm else "frozen"
        u,w,word,order,rec=remodel(t,pair,u,w,word,{"edges":edges,"bits":bits},n0,mode,a)
        fit,trace=refit(t,pair,u,w,a.refits)
        actual=np.concatenate((A0[:n],word.reshape(-1,n-1)))
        E2=word_e2(fit,u,actual,edges,bits)
        floor=global_projection_floor(t,pair.feature(u))
        assert abs(E2-trace[-1])<2.e-8
        dst=a.out/f"{arm}.npz"
        np.savez_compressed(dst,u=u,w=fit,bits=bits,tree_edges=edges,actual=actual,words=word)
        results["arms"][arm]=dict(E2_Ha=E2,global_floor_Ha=floor,output_sha256=sha(dst),
                    initial_narrow_E2_Ha=tr,narrow_fixed_refit=ts,seed_groups=seed,visit_order=order,
                    rows_moved_old=sum(z["rows_moved"] for z in rec if z["old_group"]),
                    rows_moved_fresh=sum(z["rows_moved"] for z in rec if not z["old_group"]),
                    exact_refits=trace,geometry=rec)
        f.write_text(json.dumps(results,indent=2)+"\n")
        print("final",arm,E2,floor,sha(dst),flush=True)

if __name__=="__main__":
    main()
