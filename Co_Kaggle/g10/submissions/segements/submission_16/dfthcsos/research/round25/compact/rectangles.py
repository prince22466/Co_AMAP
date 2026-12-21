"""Cross-group, low-T Boolean rectangle updates for the fixed FeMoCo b6 atlas."""
from __future__ import annotations
import argparse
from functools import lru_cache
import hashlib
from pathlib import Path
import numpy as np
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from dfthcsos.verify import load_inputs, evaluate_words
from compact_lookup_frontier import dfs_dims, score_card
from compact_qrom import bit_table
from quantized_pursuit import read_target
from joint_quantized import forward, reverse
from spectral_bank import fit_union, union_floor, support_floor, write
from iterated_basis import refine

BITS=6; J=8; STRIDE=64; LOWS=(5,6)
BUDGET=111853319.61051792
LAM=52.
R23='15358f8664caf71c13f1851b7b8aa008573ec9a80ba66a1ea742399f0fc35f8f'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=256)
def batch_bill(shape,blob):
    d=np.frombuffer(blob,np.int64).reshape(shape)
    costs=[]
    for low in LOWS:
        width,cache=dfs_dims((len(d)-1).bit_length(),J*BITS,low,0)
        _,_,r=refine(bit_table(d,BITS),low,3,4)
        fee=r["trace"][-1]["mixed_toffoli"] if len(r["trace"]) else 0
        costs.append((int(fee+cache),low,width))
    return min(costs)


def exact_bill(a,w):
    ls=[]
    for d in batch_deltas(a,J):
        ls.append(batch_bill(d.shape,np.ascontiguousarray(d,dtype=np.int64).tobytes()))
    total=sum(x[0] for x in ls)
    card=score_card(w.shape,BITS,J,total,max(x[-1] for x in ls),"per-batch bounded iterative mixed",counts=ls)
    return total,card


def make_controls(n,first):
    valid=(np.arange(((n+STRIDE-1)//STRIDE)*STRIDE).reshape(-1,STRIDE))
    usable=np.any((valid>=first)&(valid<n),axis=1)
    hi=np.flatnonzero(usable)
    addr=valid[hi]
    allowed=(addr>=first)&(addr<n)
    home=(addr-first)//31  # compact R20/B31 geometry; checked by caller
    picks=((np.arange(1,1<<len(hi))[:,None] >>np.arange(len(hi)))&1).astype(float)
    choose=(picks.sum(axis=1)>=2)&(picks.sum(axis=1)<=len(hi))
    picks=picks[choose]
    keep=(picks@(~allowed).astype(float))==0.
    return addr,home,allowed,picks,keep


def propose(a,g,curv,ctl,first,maximum,method):
    addr,groups,allowed,picks,keep=ctl
    n=len(a)
    ab=addr.clip(max=n-1)
    used={}
    def keep_best(entry,score):
        col,bit,rows,hs,ls=entry
        id=(col,bit,tuple(rows))
        if id not in used or score<used[id][0]:
            used[id]=(float(score),entry)
    for bit in (0,1,2):
        angular=(1<<bit)*np.pi/(1<<(BITS-1))
        changes=np.where(a[ab]&(1<<bit),-angular,angular)
        for eta in (.7,.20):
            merit=(g[ab]*changes)+eta*curv[ab]*angular**2
            merit=np.where(allowed[...,None],merit,0.)
            if method=="scatter":
                for col in range(a.shape[1]):
                    ff=merit[...,col].ravel()
                    ix=np.flatnonzero(allowed.ravel())
                    ix=ix[np.argsort(ff[ix])]
                    for k in (1,4,8,16):
                        ids=ix[:k]
                        cost=ff[ids].sum()
                        if cost<0:
                            keep_best((col,bit,np.sort(addr.ravel()[ids]),0,0),cost)
                continue
            # One tensor contraction scores every high-address choice. For a
            # given row set, taking all negative compatible low columns is
            # the exact best Cartesian set under this local surrogate.
            m=np.einsum("mh,hlc->mlc",picks,merit,optimize=True)
            okay=keep[...,None]&(m<0.)
            scores=np.where(okay,m,0.).sum(axis=1)
            scores=np.where(okay.sum(axis=1)>=2,scores,np.inf)
            loc=np.unravel_index(np.argpartition(scores.ravel(),maximum*2)[:maximum*2],scores.shape)
            for i,j in zip(*loc,strict=True):
                if not np.isfinite(scores[i,j]):
                    continue
                hi=np.flatnonzero(picks[i]); all_low=np.flatnonzero(okay[i,:,j])
                sl=all_low[np.argsort(m[i,all_low,j])]
                for k in (4,10,24,len(sl)):
                    lo=sl[:k]
                    if len(lo)<2:continue
                    rows=np.sort(addr[np.ix_(hi,lo)].ravel())
                    if len(np.unique(groups[np.ix_(hi,lo)]))<3:
                        continue
                    keep_best((int(j),bit,rows,len(hi),len(lo)),m[i,lo,j].sum())
    return [entry for _,entry in sorted(used.values(),key=lambda z:z[0])[:maximum]]


def objective_geometry(arr,w,t,pair,edges,n):
    r,b,c=w.shape; d=len(t)
    z,tape=forward((np.pi/(1<<(BITS-1)))*arr[n:],edges,pair.n)
    f=pair.feature(z).reshape(r,b,d)
    x=w.transpose(0,2,1)@f
    xx=x.reshape(r*c,d)
    E=xx.T@xx-t
    xe=(xx@E).reshape(r,c,d)
    v=(w@x).reshape(r*b,d)
    q=(w@xe).reshape(r*b,d)
    gr=reverse(8.*(pair.unpack(q)@z[...,None])[...,0],tape,edges)
    dv=reverse(2.*(pair.unpack(v)@z[...,None])[...,0],tape,edges)
    power=np.sum(v*v,axis=1,keepdims=True)
    curvature=4*power*(tape[0]**2+tape[1]**2)+2*dv**2
    g=np.zeros_like(arr,dtype=float);h=g.copy()
    g[n:]=gr;h[n:]=curvature
    return f,x,E,xe,g,h


def change_loss(arr,move,w,f,x,E,xe,pair,edges,n):
    col,bit,rows,*_=move
    r,b,c=w.shape
    local=rows-n
    if local.min()<0:raise ValueError("one-body words must remain frozen")
    trial=arr[rows].copy()
    trial[:,col]^=1<<bit
    rays=reconstruct_u_vectors(trial/(1<<(BITS-1)),edges)
    dd=pair.feature(rays)-f.reshape(r*b,-1)[local]
    gg=np.unique(local//b)
    d=np.zeros((len(gg),c,len(E)))
    for i,grp in enumerate(gg):
        mask=(local//b==grp)
        d[i]=(w[grp,local[mask]%b]).T@dd[mask]
    a=x[gg].reshape(-1,len(E)); dd=d.reshape(-1,len(E))
    ee=xe[gg].reshape(-1,len(E))
    ed=2.*float(np.vdot(dd,ee))+float(np.vdot(dd@E,dd))
    ww=dd@dd.T; zz=a@dd.T
    normal=2.*float(np.vdot(a@a.T,ww))+2.*float(np.vdot(zz,zz.T))
    normal+=4.*float(np.vdot(zz,ww))+float(np.vdot(ww,ww))
    return 2.*ed+normal


def arm(a0,w0,t,pair,edges,ctl,method,opt):
    arr=a0.copy(); w=w0.copy(); n=pair.n
    history=[]
    tot,price=exact_bill(arr,w)
    assert price["proxy_lambda52"]<=BUDGET+1e-8
    for step in range(1,opt.steps+1):
        f,x,E,xe,gr,cu=objective_geometry(arr,w,t,pair,edges,n)
        init=float(np.linalg.norm(E))
        offers=[] if method=="frozen" else propose(arr,gr,cu,ctl,n,opt.proposals,method)
        gains=[]
        for move in offers:
            change=change_loss(arr,move,w,f,x,E,xe,pair,edges,n)
            if change<-1.e-10:
                gains.append((change,move))
        gains.sort(key=lambda v:v[0])
        admitted=None
        checked=[]
        for change,(col,bit,rows,hi,lo) in gains[:opt.reprice]:
            trial=arr.copy()
            trial[rows,col]^=1<<bit
            cost,newprice=exact_bill(trial,w)
            checked.append(dict(col=col,bit=bit,rows=len(rows),T=cost,delta_E2_sq=change))
            if newprice["proxy_lambda52"]<=BUDGET+1.e-8:
                fnew=pair.feature(reconstruct_u_vectors(trial[n:]/32,edges)).reshape(f.shape)
                xx=(w.transpose(0,2,1)@fnew).reshape(-1,len(E))
                actual_cut=np.linalg.norm(xx.T@xx-t)**2-init**2
                np.testing.assert_allclose(actual_cut,change,atol=5.e-9,rtol=0.)
                admitted=dict(angle=col,bit=bit,rows=rows.tolist(),high_count=hi,low_count=lo,
                              physically_changed=int(np.count_nonzero(np.linalg.norm((fnew-f).reshape(-1,len(E)),axis=1)>1.e-12)),
                              touched_groups=np.unique((rows-n)//w.shape[1]).tolist(),
                              step_delta_E2_squared=change)
                arr,f,price,tot=trial,fnew,newprice,cost
                break
        w,trace=fit_union(t,f,w,1)
        rec=dict(step=step,E2_initial_Ha=init,E2_refit_Ha=trace[-1],exact_negative_offers=len(gains),
                 proposal_count=len(offers),checked=checked,T=tot,accepted=admitted)
        history.append(rec);print(method,rec,flush=True)
    u=reconstruct_u_vectors(arr[n:]/32,edges).reshape(*w.shape[:2],n)
    f=pair.feature(u)
    e2=evaluate_words(load_inputs(dict(U=u,W=w,H2_I=w.sum(axis=1),H1_I=np.array(0.),
                          Hsym_lower=np.zeros(n*(n+1)//2))),arr,edges,BITS)["error_2"]
    np.testing.assert_allclose(e2,history[-1]["E2_refit_Ha"],atol=1.e-8,rtol=0.)
    np.testing.assert_array_equal(arr[:n],a0[:n])
    dst=opt.out/f"{method}.npz"
    np.savez_compressed(dst,u=u,w=w,bits=np.array(BITS),actual=arr,tree_edges=edges,
                        words=arr[n:].reshape(*w.shape[:2],-1))
    u0=reconstruct_u_vectors(a0[n:]/32,edges).reshape(*w.shape[:2],n)
    changed=(np.abs(np.sum(u*u0,axis=2)) < 1.-2.e-14)
    return dict(E2_Ha=e2,sha256=digest(dst),history=history,resources=price,
                actual_changed_rows=int(changed.sum()),actual_changed_groups=int(np.any(changed,axis=1).sum()),
                exact_symbolic_floor_Ha=support_floor(t,pair,arr[n:].reshape(*w.shape[:2],-1),edges,BITS)[0],
                union_span_floor_Ha=union_floor(t,f),
                fitted_rank=int(np.linalg.matrix_rank((w.transpose(0,2,1)@f).reshape(-1,len(t)),tol=1.e-8)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("seed",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--steps",type=int,default=10)
    p.add_argument("--proposals",type=int,default=36)
    p.add_argument("--reprice",type=int,default=5)
    p.add_argument("--arms",nargs="+",default=["rectangle","scatter","frozen"])
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    assert digest(a.seed)==R23
    t,pair,_=read_target(a.s14)
    q=np.load(a.seed,allow_pickle=False)
    ww=q["w"]; tab=q["actual"].astype(np.int64); edges=q["tree_edges"]
    assert ww.shape==(20,31,15) and int(q["bits"])==BITS
    opts=make_controls(len(tab),pair.n)
    out=dict(archive_sha256=R23,s14_sha256=digest(a.s14),scope=__doc__,
             cap_30x=BUDGET,lambda_scenario=LAM,steps=a.steps,arms={})
    for name in a.arms:
        out["arms"][name]=arm(tab,ww,t,pair,edges,opts,name,a)
        write(a.out/"receipt.json",out)
        print(name,"FINAL",out["arms"][name]["E2_Ha"],out["arms"][name]["resources"]["angle_T_pass"],flush=True)

if __name__=="__main__":
    main()
