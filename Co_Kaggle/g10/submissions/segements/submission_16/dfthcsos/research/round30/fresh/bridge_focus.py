"""Refocus fresh FeMoCo groups on missing cross-group couplings."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import qr,svd,eigh,norm

from quantized_pursuit import read_target, quantize, fit_block
from teacher_union import global_projection_floor, word_e2
from donor_reallocation import refit
from projective_cohort import improve
from rebuild_geodesics import keep_scores, eigenpool
from migrate_width import pursue


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def select_edges(X,E,old,extra):
    r,c,D=X.shape
    x=X[:old].reshape(-1,D)
    z=(x@E@x.T).reshape(old,c,old,c)
    weight=np.linalg.norm(z,axis=(1,3))
    strength=np.maximum(np.linalg.norm(X[:old],axis=(1,2)),1.e-14)
    weight/=np.sqrt(strength[:,None]*strength[None,:])
    weight[np.tril_indices(old)]=-np.inf
    q=[]
    for _ in range(extra):
        i,j=np.unravel_index(np.argmax(weight),weight.shape)
        q.append((int(i),int(j),float(weight[i,j])))
        weight[[i,j],:]=-np.inf;weight[:,[i,j]]=-np.inf
    return q

def exact_triple(M,F,tables,start,c,cycles):
    x=start.copy(); w=np.zeros((3,F.shape[1],c))
    R=M-sum(q.T@q for q in x)
    trace=[]
    for step in range(cycles):
        for j in (2,0,1) if step%2==0 else (1,0,2):
            A=R+x[j].T@x[j]
            v,z,y=fit_block(A,F[j],c)
            x[j].fill(0.); x[j,:len(y)]=y
            w[j]=z
            R=A-x[j].T@x[j]
        trace.append(float(norm(R)))
    return w,x,trace

def bridge_pool(pair,M,world,X,U,W,word,edges,bits,drop):
    n=U.shape[-1]; c=W.shape[-1]
    F=pair.feature(U)
    q0=qr(X[0].T,mode="economic",check_finite=False)[0]
    q1=qr(X[1].T,mode="economic",check_finite=False)[0]
    l,s,r=svd(q0.T@world@q1,full_matrices=False,check_finite=False)
    k=min(12,len(s))
    A=(q0@l[:,:k]).T; B=r[:k]@q1.T
    z=np.vstack((A,B,A+B,A-B))
    z/=np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1.e-14)
    # Cover the original cross pair, the remaining molecular error and
    # proven physical subregions of neighboring banks in the same pool.
    E=M-X[0].T@X[0]-X[1].T@X[1]
    er,vc=eigh(E,subset_by_index=(len(E)-12,len(E)-1),check_finite=False)
    bank,tw=eigenpool(pair,np.vstack((z,vc[:,::-1].T)),6)
    wt=np.linalg.norm(F[:2].reshape(-1,len(E))@z.T,axis=1)
    jt=np.argsort(-wt,kind="stable")[:48]
    tword=word[:2].reshape(-1,word.shape[-1])[jt]
    tU=U[:2].reshape(-1,n)[jt]
    value,why=keep_scores(F[2],W[2])
    drop_ids=np.argsort(value,kind="stable")[:drop]
    rest=np.asarray(sorted(set(range(len(W[2])))-set(drop_ids)))
    wb,ub=quantize(bank,edges,bits)
    wb=np.vstack((wb,tword,word[2,drop_ids]))
    ub=np.vstack((ub,tU,U[2,drop_ids]))
    ids=np.unique(wb,axis=0,return_index=True)[1]
    baseword={z.tobytes() for z in word[2,rest]}
    ids=[int(j) for j in ids if wb[j].tobytes() not in baseword]
    wb,ub=wb[ids],ub[ids]
    Q=qr(F[2,rest].T,mode="economic",check_finite=False)[0].T
    sel,track=pursue(pair.feature(ub),E,drop,c,base=Q)
    win=U.copy();wa=word.copy()
    win[2,drop_ids]=ub[sel];wa[2,drop_ids]=wb[sel]
    z=pair.feature(win[2]);gain,*_=fit_block(E,z,c)
    assert abs(gain-track[-1][0])<2.e-8
    return win,wa,dict(donor_rank_rule=why,pool_size=len(ids),
             replacements=int(np.count_nonzero(np.any(wa[2]!=word[2],axis=1))),
             exact_profiles=sum(x[1] for x in track),bridge_leading_singular=float(s[0]))

def trial(t,pair,u,w,word,edges,bits,old,edges_run,mode,a):
    U,W,words=u.copy(),w.copy(),word.copy()
    X=W.transpose(0,2,1)@pair.feature(U)
    xx=X.reshape(-1,len(t))
    R=t-xx.T@xx
    rec=[]
    for h,(g,j,weight) in enumerate(edges_run,start=old):
        ids=np.asarray((g,j,h))
        M=R+sum(z.T@z for z in X[ids])
        F0=pair.feature(U[ids])
        WC,XC,tc=exact_triple(M,F0,words[ids],X[ids],W.shape[-1],a.triple_refits)
        val=np.inf
        details={}
        if mode=="bridge":
            un,wn,details=bridge_pool(pair,M,R,X[ids],U[ids],W[ids],words[ids],edges,bits,a.drop)
            Z=pair.feature(un)
            # Refit the trial bank against both old mentors before
            # applying exactly the same three-block schedule.
            X0=X[ids].copy()
            x0=X0[:2].reshape(-1,len(t))
            v,w0,m=fit_block(M-x0.T@x0,Z[2],W.shape[-1])
            X0[2].fill(0.);X0[2,:len(m)]=m
            WG,XG,tg=exact_triple(M,Z,wn,X0,W.shape[-1],a.triple_refits)
            val=tg[-1]
            details["bridge_trace"]=tg
        wk,xk=WC,XC
        captured=val<tc[-1]-1.e-10
        if captured:
            U[ids],words[ids],wk,xk=un,wn,WG,XG
        W[ids]=wk;X[ids]=xk
        R=M-sum(z.T@z for z in xk)
        card=dict(group=h,partners=[g,j],initial_coupling=weight,
                  matched_no_exchange=tc,accepted=captured,E2_Ha=float(norm(R)),**details)
        rec.append(card)
        print(mode,card,flush=True)
    return U,W,words,X,R,rec

def active_sweep(t,pair,U,W,words,X,R,edges,bits,old,edges_run,a,on):
    geom=[]
    U,W,words,X,R=U.copy(),W.copy(),words.copy(),X.copy(),R.copy()
    pairs=[(g,j,h) for h,(g,j,z) in enumerate(edges_run,start=old)]
    visit=[g for q in pairs for g in q]
    for cycle in range(a.cycles):
        for g in visit if cycle%2==0 else visit[::-1]:
            M=R+X[g].T@X[g]
            uu,ww,xx,w0,rec=improve(U[g],W[g],words[g],pair,M,edges,bits,a.rows,a.steps,
                                      "projective-round" if on else "frozen",.5)
            U[g],W[g],words[g]=uu,ww,w0
            X[g].fill(0.);X[g,:len(xx)]=xx
            E=M-X[g].T@X[g]
            assert norm(E)<=norm(R)+2.e-8
            R=E
            rec.update(cycle=cycle,group=g,E2_Ha=float(norm(R)),fresh=bool(g>=old))
            geom.append(rec);print("focus",on,rec,flush=True)
    return U,W,words,geom

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("archive",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--old",type=int,default=33);p.add_argument("--drop",type=int,default=24)
    p.add_argument("--triple-refits",type=int,default=3);p.add_argument("--cycles",type=int,default=4)
    p.add_argument("--steps",type=int,default=28);p.add_argument("--rows",type=int,default=50)
    p.add_argument("--refits",type=int,default=3)
    p.add_argument("--arms",nargs="+",default=("fixed","bridge","bridge-focus"),
                   choices=("fixed","bridge","bridge-focus"))
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    t,pair,edge0=read_target(a.s14)
    d=dict(np.load(a.archive,allow_pickle=False));u=d["u"];w=d["w"];A=d["actual"]
    r,B,C=w.shape;n=pair.n
    words=A[n:].reshape(r,B,n-1)
    edges=d["tree_edges"];bits=int(d["bits"])
    X=w.transpose(0,2,1)@pair.feature(u)
    xx=X.reshape(-1,len(t))
    R=t-xx.T@xx
    er=select_edges(X,R,a.old,r-a.old)
    rec=dict(seed_sha256=sha(a.archive),source_sha256=sha(a.s14),initial_E2_Ha=float(norm(R)),
             old=a.old,shape=list(w.shape),drop=a.drop,cycles=a.cycles,steps=a.steps,rows=a.rows,
             assigned_edges=er,arms={})
    out=a.out/"receipt.json";seeds={}
    for arm in a.arms:
        key=arm.split("-")[0]
        if key not in seeds:
            Up,Wp,w0,Xp,Rp,fold=trial(t,pair,u,w,words,edges,bits,a.old,er,key,a)
            seeds[key]=Up,Wp,w0,Xp,Rp,fold
        Up,Wp,w0,Xp,Rp,fold=seeds[key]
        U,W,ws,glog=active_sweep(t,pair,Up,Wp,w0,Xp,Rp,edges,bits,a.old,er,a,arm.endswith("focus"))
        fw,trace=refit(t,pair,U,W,a.refits)
        tab=np.concatenate((A[:n],ws.reshape(-1,n-1)))
        E2=word_e2(fw,U,tab,edges,bits)
        floor=global_projection_floor(t,pair.feature(U))
        assert abs(E2-trace[-1])<2.e-8
        dest=a.out/f"{arm}.npz"
        np.savez_compressed(dest,u=U,w=fw,bits=bits,tree_edges=edges,actual=tab,words=ws)
        rec["arms"][arm]=dict(E2_Ha=E2,global_floor_Ha=floor,output_sha256=sha(dest),triples=fold,
                              rows_moved_old=sum(q["rows_moved"] for q in glog if not q["fresh"]),
                              rows_moved_fresh=sum(q["rows_moved"] for q in glog if q["fresh"]),
                              geometry=glog,exact_refits=trace)
        out.write_text(json.dumps(rec,indent=2)+"\n")
        print("final",arm,E2,floor,sha(dest),flush=True)

if __name__=="__main__":
    main()
