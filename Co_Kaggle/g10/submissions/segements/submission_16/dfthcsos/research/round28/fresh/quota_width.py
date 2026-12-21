"""Grow physical FeMoCo group widths with complement-aware rank updates."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, qr, svd, norm

from quantized_pursuit import read_target, quantize, fit_block
from teacher_union import global_projection_floor, word_e2
from donor_reallocation import refit
from wave_profile import solve_group

PIN="8b087145d8783d685fd5c5bf03237a430e8cf2ea3dc76dbf9f1d500be6d2ca51"

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def compress_modes(pair, rays, count):
    out=[]
    for q in rays:
        val,vec=eigh(pair.unpack(q),check_finite=False)
        out.extend(vec[:,np.argsort(np.abs(val))[-count:]].T)
    return np.asarray(out)

def rank_capture(H,count):
    k=len(H)
    e=eigh(H,subset_by_index=(max(0,k-count),k-1),eigvals_only=True,check_finite=False)
    return float(np.square(np.maximum(e,0.)).sum())

def setup(t,pair,d):
    f=pair.feature(d["u"])
    r,b,n=f.shape
    x=d["w"].transpose(0,2,1)@f
    xx=x.reshape(-1,n)
    res=t-xx.T@xx
    qq=qr(f.reshape(-1,n).T,mode="full",check_finite=False)[0]
    A=qq[:,:r*b]
    V=qq[:,r*b:]
    tv=V.T@t; C=tv@A; D=tv@V; D=(D+D.T)*.5
    k=2.*(C@C.T)+D@D
    vals,zz=eigh(k,subset_by_index=(len(k)-96,len(k)-1),check_finite=False)
    L=zz*np.sqrt(np.maximum(vals,0.))
    global_dirs=(V@zz[:,-24:])[:,::-1].T
    global_pool=compress_modes(pair,global_dirs,4)
    order=np.argsort([-norm(g@res) for g in x],kind="stable").tolist()
    return f,x,res,V,L,global_pool,order

def grow(t,pair,d,data,num,mode):
    f0,x0,R0,V,L,global_pool,order=data
    bit=int(d["bits"]); e=d["tree_edges"]
    r,b,c=d["w"].shape;n=pair.n
    aw=d["actual"]
    w=np.pad(d["w"],((0,0),(0,num),(0,0)))
    words0=aw[n:].reshape(r,b,n-1)
    words=np.concatenate((words0,np.repeat(words0[:,:1],num,axis=1)),axis=1)
    u=np.concatenate((d["u"],np.repeat(d["u"][:,:1],num,axis=1)),axis=1)
    X=x0.copy();E=R0.copy()
    occupied={x.tobytes() for x in words0.reshape(-1,n-1)}
    added=[]
    records=[]
    for g in order:
        e0=E+X[g].T@X[g]
        Q=qr(f0[g].T,mode="economic",check_finite=False)[0].T
        fit_values=[]; use_only=set()
        before=float(norm(E))
        if mode!="clone":
            local=R0@Q.T
            local-=Q.T@(Q@local)
            modes,_s,_v=svd(local,full_matrices=False,check_finite=False)
            pool=np.vstack((compress_modes(pair,modes[:,:12].T,5),
                            compress_modes(pair,X[g][:8],3),global_pool))
            a,z=quantize(pool,e,bit)
            ids=np.unique(a,axis=0,return_index=True)[1]
            a,z=a[ids],z[ids]
            F=pair.feature(z)
            fresh=np.asarray([item.tobytes() not in occupied for item in a])
            fr=F@V
            if added:
                za=np.asarray(added)
                fr-= (fr@za.T)@za
            RQ=Q@e0
            W=F-(F@Q.T)@Q
            WR=W@e0
            for j in range(num):
                den=np.linalg.norm(W,axis=1)
                mix=(WR@Q.T)/np.maximum(den[:,None],1.e-14)
                dd=np.einsum("nd,nd->n",W,WR)/np.maximum(den**2,1.e-24)
                local_score=2.*(mix*mix).sum(axis=1)+np.maximum(dd,0.)**2
                avail=fresh&(den>2.e-8)
                for k in use_only:avail[k]=False
                local_score[~avail]=0.
                if not np.any(avail):break
                gden=np.linalg.norm(fr,axis=1)
                rankdot=np.square(fr@L).sum(axis=1)
                novelty=np.divide(rankdot,gden**2,out=np.zeros_like(rankdot),where=gden>1.e-8)
                novelty[~avail]=0.
                blend=local_score/max(local_score.max(),1.e-24)+.50*novelty/max(novelty.max(),1.e-24)
                # Same maximum number of exact rank profiles in both proposal arms.
                if mode=="local":
                    orderings=[(local_score,18)]
                else:
                    orderings=[(local_score,8),(blend,6),(novelty,4)]
                candidates=set()
                for signal,k in orderings:
                    pick=np.argsort(signal,kind="stable")[-k:]
                    candidates.update(int(p) for p in pick if avail[p])
                H=RQ@Q.T; H=(H+H.T)*.5
                base=rank_capture(H,c)
                A=np.empty((len(H)+1,len(H)+1));A[:-1,:-1]=H
                choices=[]
                for k in sorted(candidates):
                    A[-1,-1]=dd[k]
                    A[:-1,-1]=A[-1,:-1]=mix[k]
                    choices.append((rank_capture(A,c)-base,k))
                best,k0=max(choices,default=(0.,-1))
                if best<1.e-12:break
                if mode=="global":
                    hit,k=max((v for v in choices if v[0]>=.90*best),key=lambda p:(novelty[p[1]],p[0],-p[1]))
                else:hit,k=best,k0
                vz=W[k]/den[k]
                vr=WR[k]/den[k]
                weight=W@vz
                W-=np.outer(weight,vz);WR-=np.outer(weight,vr)
                Q=np.vstack((Q,vz));RQ=np.vstack((RQ,vr))
                if gden[k]>1.e-8:
                    vv=fr[k]/gden[k]
                    if added:
                        aa=np.asarray(added)
                        vv-=aa.T@(aa@vv)
                        vv/=norm(vv)
                    added.append(vv)
                    fr-=np.outer(fr@vv,vv)
                use_only.add(k)
                occupied.add(a[k].tobytes())
                fresh[k]=False
                u[g,b+j]=z[k]
                words[g,b+j]=a[k]
                fit_values.append(dict(added=j,exact_capture_gain_sq=hit,best_local_gain_sq=best,
                                       novelty=float(novelty[k]),complement_norm=float(gden[k]),
                                       candidates=len(candidates)))
        f=pair.feature(u[g])
        val,ww,x=fit_block(e0,f,c)
        if mode!="clone":
            cap=rank_capture(RQ@Q.T,c)
            assert abs(val-cap)<5.e-9,(val,cap)
        X[g].fill(0.); X[g,:len(x)]=x;w[g]=ww
        E=e0-x.T@x
        if mode=="clone":
            assert float(norm(E))<=before+2.e-8
        rec=dict(group=int(g),E2_Ha=float(norm(E)),new_words=len(fit_values),pursuit=fit_values)
        records.append(rec);print(mode,rec,flush=True)
    return u,w,words,records

def wave(t,pair,u,w,words,edges,bits,order,arms,steps,old):
    u,w,words=u.copy(),w.copy(),words.copy()
    X=w.transpose(0,2,1)@pair.feature(u)
    xx=X.reshape(-1,len(t))
    R=t-xx.T@xx
    track=[]
    h=np.pi/(1<<(bits-1))
    for g in order:
        A=R+X[g].T@X[g]
        before=words[g].copy()
        obj,re,nu,nw,nx,card=solve_group(before,A,pair,edges,w.shape[-1],h,arms,steps,.35,5.)
        u[g],w[g],X[g],words[g]=nu,nw,nx,re
        after=A-X[g].T@X[g]
        assert norm(after)<=norm(R)+2.e-8
        R=after
        card.update(group=int(g),E2_Ha=float(norm(R)),
                    old_rows_moved=int(np.count_nonzero(np.any(before[:old]!=re[:old],axis=1))),
                    new_rows_moved=int(np.count_nonzero(np.any(before[old:]!=re[old:],axis=1))))
        track.append(card);print(arms,card,flush=True)
    return u,w,words,track

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("seed",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--steps",type=int,default=32)
    p.add_argument("--sweeps",type=int,default=3)
    p.add_argument("--extra",type=int,default=4)
    p.add_argument("--adapt-visits",type=int,default=33)
    p.add_argument("--modes",nargs="+",default=("clone","local","global","global-adapt"),
                   choices=("clone","local","global","global-adapt"))
    a=p.parse_args()
    assert digest(a.seed)==PIN
    a.out.mkdir(parents=True,exist_ok=False)
    t,pair,edge0=read_target(a.s14)
    d=dict(np.load(a.seed,allow_pickle=False))
    bits=int(d["bits"]); edges=d["tree_edges"]
    R,B,C=d["w"].shape
    assert (R,B,C,bits)==(33,59,28,7)
    assert 1<=a.extra<=16
    data=setup(t,pair,d)
    order=data[-1]
    result=dict(seed_sha256=PIN,s14_sha256=digest(a.s14),pursuit_order=order,
                wave_order=order[:a.adapt_visits],extra=a.extra,steps=a.steps,
                refit_sweeps=a.sweeps,arms={})
    f=a.out/"receipt.json"
    seeds={}
    for arm in a.modes:
        key=arm.split("-")[0]
        if key not in seeds:
            u,w,words,picks=grow(t,pair,d,data,a.extra,key)
            seeds[key]=u,w,words,picks
        u,w,words,picks=seeds[key]
        u,w,words,move=wave(t,pair,u,w,words,edges,bits,order[:a.adapt_visits],
                           "metric" if arm.endswith("adapt") else "frozen",a.steps,B)
        fit,trace=refit(t,pair,u,w,a.sweeps)
        actual=np.concatenate((d["actual"][:pair.n],words.reshape(-1,len(edges))))
        E2=word_e2(fit,u,actual,edges,bits)
        lo=global_projection_floor(t,pair.feature(u))
        assert abs(E2-trace[-1])<2.e-8
        dest=a.out/f"{arm}.npz"
        np.savez_compressed(dest,u=u,w=fit,bits=bits,tree_edges=edges,actual=actual,words=words)
        result["arms"][arm]=dict(E2_Ha=E2,global_floor_Ha=lo,output_sha256=digest(dest),
                    shape=list(fit.shape),new_words=sum(p["new_words"] for p in picks),
                    metric_old_rows_moved=sum(p["old_rows_moved"] for p in move),
                    metric_new_rows_moved=sum(p["new_rows_moved"] for p in move),
                    pursuit=picks,geometry=move,refits=trace)
        f.write_text(json.dumps(result,indent=2)+"\n")
        print("final",arm,E2,lo,digest(dest),flush=True)

if __name__=="__main__":
    main()
