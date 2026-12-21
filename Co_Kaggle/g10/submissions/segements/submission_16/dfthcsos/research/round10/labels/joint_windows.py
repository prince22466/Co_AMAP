"""Co-optimize FeMoCo b5 shared window labels and binary orbital branch choices."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from dfthcsos.verify import evaluate_words
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from quantized_pursuit import read_target,fit_block
from compact_cofit import first_words,admissible
from compact_integer import group_value_gradient
from early_templates import nearest_builder
from window_templates import resource_rows
from compact_lookup_frontier import mixed_count,dfs_dims
from compact_qrom import bit_table
from banked_anf import anf_coefficients,output_basis

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def gain(res,x):
    return 2*np.sum((x@res)*x)-np.square(x@x.T).sum()

def e2_change(r,d,h,beta):
    """Exact E2 squared increment for a single atom replacement at fixed W."""
    s=np.einsum("ij,ij->i",d,d)
    q=np.einsum("ij,ij->i",h,d)
    dr=d@r
    return (-4*np.einsum("ij,ij->i",h,dr)-2*beta*np.einsum("ij,ij->i",d,dr)
            +2*np.einsum("ij,ij->i",h,h)*s+2*q*q+4*beta*q*s+beta*beta*s*s)

def branch_proposals(res,base,rows,col,pair,edges,c):
    """Nearest projection + best finite frozen-weight branch flips."""
    u=reconstruct_u_vectors(base/16,edges)
    f=pair.feature(u)
    g,w,x=fit_block(res,f,c)
    yield g,w,x,base
    if not len(rows):return
    alt=base.copy()
    # With mask7 at b5, admissible phase words are label or label+24.
    # This flip preserves the label and rotates the local Givens by a quarter turn.
    alt[rows,col]^=24
    fu=pair.feature(reconstruct_u_vectors(alt[rows]/16,edges))
    d=fu-f[rows]
    a=w[rows]
    h=a@x if x.shape[0]==c else a[:,:x.shape[0]]@x
    beta=np.sum(a*a,axis=-1)
    z=e2_change(res-x.T@x,d,h,beta)
    order=np.argsort(z,kind="stable")
    # Inspect the top two singles plus one coordinated flip over improving rows.
    picks=[rows[order[j:j+1]] for j in range(min(2,len(rows)))]
    multi=rows[order[z[order]<0][:6]]
    if len(multi)>1:picks.append(multi)
    for pos in picks:
        new=base.copy()
        new[pos,col]^=24
        val,nw,nx=fit_block(res,pair.feature(reconstruct_u_vectors(new/16,edges)),c)
        yield val,nw,nx,new

def table(w,words,tab,edges,n):
    r,b,_=w.shape
    u=reconstruct_u_vectors(words/16,edges).reshape(r,b,n)
    inputs,one=first_words(u,w,edges,5)
    one=nearest_builder(tab,5,7)(one,edges,5,None,np.arange(n))
    actual=np.concatenate((one,words))
    assert np.array_equal(actual&7,tab)
    assert np.all(admissible(actual,5))
    return inputs,actual,u

def bill(actual):
    n=(len(actual)-1).bit_length()
    _,cache=dfs_dims(n,35,6,0)
    return int(sum(cache+mixed_count(anf_coefficients(output_basis(bit_table(d,5))[0]),6,0)
                   for d in batch_deltas(actual,7)))

def seed_proposals(residual,x,w,words,tab,pair,edges,b,trials):
    arc=np.pi/16; n=pair.n
    gm=np.empty_like(words,dtype=float)
    for k in range(len(x)):
        rr=slice(k*b,(k+1)*b)
        _,g=group_value_gradient(words[rr]*arc,pair,edges,w[k],
                                  residual+x[k].T@x[k])
        gm[rr]=g*arc
    near=nearest_builder(np.zeros_like(tab),5,7)
    props=[]
    for start in range(0,len(tab),64):
        lower=max(start,n)-n; upper=min(start+64,len(tab))-n
        if lower>=upper:continue
        row=np.arange(lower,upper)
        u=words[row]
        for label in range(8):
            low=np.full_like(u,label); high=low+24
            dl=(low-u+16)%32-16; dh=(high-u+16)%32-16
            change=np.where(abs(dl)<=abs(dh),dl,dh)
            score=np.sum(gm[row]*change,axis=0)
            for col in np.argsort(score,kind="stable")[:12]:
                if score[col]<0:props.append((float(score[col]),start,int(col),label,lower,upper))
    distinct=set(); selected=[]
    for p in sorted(props):
        key=p[1:3]
        if key in distinct:continue
        distinct.add(key); selected.append(p)
        if len(selected)==trials:break
    return selected

def test_formula():
    rng=np.random.default_rng(9076)
    r=rng.normal(size=(13,13));r=(r+r.T)/2
    x=rng.normal(size=(4,13));a=rng.normal(size=(17,4));d=rng.normal(size=(17,13))
    vo=e2_change(r,d,a@x,np.sum(a*a,axis=1))
    v=[]
    for u,vv in zip(a,d):
        delt=np.outer(u,vv); g=(x+delt).T@(x+delt)-x.T@x
        v.append(np.square(r-g).sum()-np.square(r).sum())
    np.testing.assert_allclose(vo,v,rtol=2e-13,atol=2e-13)
    for i in range(8):
        assert (i^24)&7==i and admissible(i^24,5)
    print("Finite branch rank-two increment and hard-mask invariants: PASS.",flush=True)

def run(args):
    t,pair,edges=read_target(args.s14)
    with np.load(args.seed,allow_pickle=False) as dat:
        word0=dat["words"].copy(); w0=dat["w"].copy(); tab0=dat["templates"].copy()
        assert int(dat["mask"])==7 and int(dat["bits"])==5
    r,b,c=w0.shape; n=pair.n; word0=word0.reshape(-1,n-1)
    assert np.array_equal(tab0,tab0[(np.arange(len(tab0))//64)*64])
    d,actual,u=table(w0,word0,tab0,edges,n)
    x0=w0.transpose(0,2,1)@pair.feature(u)
    rs0=t.copy()
    for x in x0:rs0-=x.T@x
    baseline=float(evaluate_words(d,actual,edges,5)["error_2"])
    np.testing.assert_allclose(baseline,np.linalg.norm(rs0),atol=2e-10)
    printed=[]
    args.out.mkdir(exist_ok=False,parents=True)
    for mode in args.arm:
        word,w,tab,x,rs=word0.copy(),w0.copy(),tab0.copy(),x0.copy(),rs0.copy()
        e2=baseline; log=[]; traces=[]
        for sweep in range(args.sweeps):
            # All arms get the same window/column slots from the same
            # original seed. Re-ranking belongs to a later separate test.
            props=seed_proposals(rs0,x0,w0,word0,tab0,pair,edges,b,args.trials)
            if sweep%2:props=props[::-1]
            for _,start,col,label,lo,hi in props:
                nw=w.copy(); nx=x.copy(); ny=word.copy(); nt=tab.copy()
                nr=rs.copy()
                if mode in ("labels","joint"):
                    nt[start:start+64,col]=label
                for k in range(lo//b,(hi-1)//b+1):
                    offs=k*b
                    rr=slice(offs,offs+b)
                    keep=nx[k].copy()
                    nr+=keep.T@keep
                    un=ny[rr].copy()
                    rows=np.arange(max(lo-offs,0),min(hi-offs,b))
                    want=nt[n+offs+rows,col]
                    old=un[rows,col].copy()
                    a=want; z=want+24
                    da=abs((a-old+16)%32-16); dz=abs((z-old+16)%32-16)
                    un[rows,col]=np.where(da<=dz,a,z)
                    allowed=rows if mode in ("branches","joint") else np.array([],int)
                    best=max(branch_proposals(nr,un,allowed,col,pair,edges,c),key=lambda q:q[0])
                    must_move=not np.array_equal(un[rows,col]&7,word[rr][rows,col]&7)
                    if must_move or best[0]>gain(nr,keep)+1e-12:
                        _,nk,gx,bw=best
                        nw[k]=nk
                        nx[k].fill(0.); nx[k,:len(gx)]=gx
                        ny[rr]=bw
                    nr-=nx[k].T@nx[k]
                proposal=float(np.linalg.norm(nr))
                if proposal>=e2-1e-12:continue
                _,na,_=table(nw,ny,nt,edges,n)
                cost=bill(na)
                if cost>args.cap:
                    log.append(dict(sweep=sweep,start=start,col=col,label=label,
                                    e2_ha=proposal,t=cost,status="budget_reject"))
                    continue
                moved=int(np.count_nonzero(((word^ny)&24)!=0))
                word,w,tab,x,rs=ny,nw,nt,nx,nr
                e2=proposal
                log.append(dict(sweep=sweep,start=start,col=col,label=label,e2_ha=e2,t=cost,
                                branch_word_changes=moved,status="accept"))
            traces.append(e2)
            print(json.dumps(dict(arm=mode,sweep=sweep,e2_ha=e2,accepted=sum(z["status"]=="accept" for z in log))),flush=True)
        d,actual,u=table(w,word,tab,edges,n)
        exact=float(evaluate_words(d,actual,edges,5)["error_2"])
        np.testing.assert_allclose(exact,e2,atol=2e-10)
        rc=resource_rows(actual,5,w.shape,compile=True)
        assert rc[0]["angle_T_pass"]==bill(actual)<=args.cap
        dest=args.out/f"{mode}.npz"
        np.savez_compressed(dest,u=u,w=w,bits=5,words=word.reshape(r,b,n-1),tree_edges=edges,
                            actual=actual,templates=tab,mask=7)
        arm=dict(name=mode,seed_official_e2_ha=baseline,official_e2_ha=exact,resources=rc,
                 trajectory=traces,moves=log,archive_sha256=sha(dest))
        (args.out/f"{mode}.json").write_text(json.dumps(arm,indent=2)+"\n")
        printed.append(arm)
    receipt=dict(scope="FeMoCo diagnostic words only; no official score.",
                 shape=[r,b,c],fwd_dfs_cap=args.cap,trials=args.trials,sweeps=args.sweeps,
                 s14_sha256=sha(args.s14),seed_sha256=sha(args.seed),arms=printed)
    (args.out/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path,nargs="?");p.add_argument("seed",type=Path,nargs="?")
    p.add_argument("out",type=Path,nargs="?");p.add_argument("--trials",type=int,default=24)
    p.add_argument("--sweeps",type=int,default=1);p.add_argument("--cap",type=int,default=1348)
    p.add_argument("--arm",nargs="+",default=["weights","labels","branches","joint"])
    p.add_argument("--test",action="store_true")
    args=p.parse_args()
    if args.test:test_formula()
    else:run(args)
