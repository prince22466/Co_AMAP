"""Fixed FeMoCo: turn on a sparse b6 bit with exact lookup and molecular guards."""
import argparse, json
from pathlib import Path
import numpy as np
from quantized_pursuit import read_target, fit_block
from fixed_geometry_rank import cap_start
from unlock_sixth import sha, bill, orbit, slate, emit, official

def embed(d,t,pair,edges,c):
    r,b,_=d["w"].shape
    actual=np.asarray(d["actual"],dtype=np.int64)
    if int(d["bits"])==5: actual=2*actual
    elif int(d["bits"])!=6 or np.any(actual&1):
        raise ValueError("need a b5 seed or equivalent b6 seed with a closed sixth bit")
    words=actual[pair.n:].reshape(r,b,-1)
    u=orbit(words.reshape(r*b,-1),edges).reshape(r,b,-1)
    np.testing.assert_allclose(u, d["u"],rtol=0.,atol=5e-14)
    f=pair.feature(u)
    w=np.stack([cap_start(fg,wg,c) for fg,wg in zip(f,d["w"])])
    x=w.transpose(0,2,1)@f
    res=t.copy()
    for z in x: res-=z.T@z
    return actual,w,x,res

def refit(actual,w,x,res,groups,pair,edges,b):
    for k in groups:
        rr=slice(pair.n+k*b,pair.n+(k+1)*b)
        old=x[k].copy()
        res+=old.T@old
        _,nw,nx=fit_block(res,pair.feature(orbit(actual[rr],edges)),w.shape[2])
        merit=lambda z: 2*np.sum((z@res)*z)-np.square(z@z.T).sum()
        if merit(nx)>merit(old)+1e-12:
            w[k]=nw
            x[k].fill(0.)
            x[k,:len(nx)]=nx
        res-=x[k].T@x[k]

def evaluate_move(actual,w,x,res,groups,pair,edges,b):
    ow=[];ox=[]
    for k in groups:
        rr=slice(pair.n+k*b,pair.n+(k+1)*b)
        res+=x[k].T@x[k]
        _,nw,nx=fit_block(res,pair.feature(orbit(actual[rr],edges)),w.shape[2])
        npad=np.zeros_like(x[k]);npad[:len(nx)]=nx
        res-=npad.T@npad
        ow.append(nw); ox.append(npad)
    return ow, ox

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("archive",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--rounds",type=int,default=3);p.add_argument("--limit",type=int,default=20)
    p.add_argument("--edits",type=int,default=10);p.add_argument("--check",action="store_true")
    p.add_argument("--rank",type=int,choices=(11,12),default=12)
    p.add_argument("--offers-in",type=Path,help="Replay exactly these addresses from the C12 proposal stream")
    p.add_argument("--offers-out",type=Path,help="Save exact shortlisted address transactions")
    args=p.parse_args()
    saved=json.loads(args.offers_in.read_text()) if args.offers_in else None
    t,pair,edges=read_target(args.s14)
    with np.load(args.archive,allow_pickle=False) as dat:d=dict(dat)
    a,w,x,res=embed(d,t,pair,edges,args.rank); seed=a.copy()
    r,b,c=w.shape; n=pair.n
    init=float(np.linalg.norm(res)); caps=bill(a,w.shape)
    args.out.mkdir()
    # Matched frozen-word control follows exactly the same accepted-slot
    # group visits, in addition to the same full cyclic sweeps.
    wc,xc,rc=w.copy(),x.copy(),res.copy()
    steps=[]; moves=[]; slates=[]
    if saved is not None:
        assert len(saved)==args.rounds
    for i in range(args.rounds):
        order=list(range(r)) if i%2==0 else list(reversed(range(r)))
        refit(a,w,x,res,order,pair,edges,b)
        refit(seed,wc,xc,rc,order,pair,edges,b)
        if saved is None:
            shortlisted=slate(a,w,x,res,pair,edges,b,args.edits)[:args.limit]
        else:
            shortlisted=[(0.0,lo,col,np.array(rr,dtype=int)) for lo,col,rr in saved[i]]
        assert len(shortlisted)<=args.limit
        for _,lo,col,rr in shortlisted:
            assert 0<len(rr)<=args.edits and 0<=col<a.shape[1]
            assert min(rr)>=max(lo,n) and max(rr)<min(lo+64,len(a))
            assert len(set(rr))==len(rr)
        slates.append([[lo,col,rr.tolist()] for _,lo,col,rr in shortlisted])
        accept=budget_reject=non_improve=0
        current=float(np.vdot(res,res))
        for _,lo,col,rr in shortlisted:
            cand=a.copy();cand[rr,col]^=1
            g=np.unique((rr-n)//b).tolist()
            local=res.copy()
            nw,nx=evaluate_move(cand,w,x,local,g,pair,edges,b)
            baseline=res.copy()
            evaluate_move(a,w,x,baseline,g,pair,edges,b)
            loss=float(np.vdot(local,local))
            if loss>=min(current,float(np.vdot(baseline,baseline)))-1e-11:
                non_improve+=1; continue
            cards=bill(cand,w.shape)
            feasible=[d for d in cards if d["angle_width"]<=128 and d["angle_T_pass"]<=d["cap_at_lambda52"]]
            if not feasible:
                budget_reject+=1;continue
            old=current
            a,res,current=cand,local,loss
            for k,ww,xx in zip(g,nw,nx):w[k],x[k]=ww,xx
            refit(seed,wc,xc,rc,g,pair,edges,b)
            cards=sorted(feasible,key=lambda d:d["proxy_lambda52"])
            moves.append(dict(sweep=i+1,lo=lo,column=col,rows=rr.tolist(),groups=g,delta_e2_squared=loss-old,best=cards[0]))
            accept+=1
        cards=bill(a,w.shape)
        tick=dict(round=i+1,chemistry=float(np.linalg.norm(res)),matched_weight_control=float(np.linalg.norm(rc)),
                  attempted=len(shortlisted),accepted=accept,budget_reject=budget_reject,non_improve=non_improve,
                  active_bits=int(np.count_nonzero(a^seed)),resources=cards)
        steps.append(tick);print(json.dumps(tick),flush=True)
    if args.offers_out:
        args.offers_out.write_text(json.dumps(slates,indent=2)+"\n")
    assert np.array_equal(a&62,seed) and np.array_equal(a[:n],seed[:n])
    products={}
    for name,words,ww,rr in (("released",a,w,res),("weights",seed,wc,rc)):
        v,u=official(words,ww,pair,edges,b)
        np.testing.assert_allclose(v,np.linalg.norm(rr),atol=2e-10)
        cards=bill(words,ww.shape)
        winner=min((d for d in cards if d["angle_T_pass"]<=d["cap_at_lambda52"]),key=lambda x:x["proxy_lambda52"])
        vals=emit(words,winner,args.out/f"{name}-circuits",args.check)
        out=args.out/f"{name}.npz"
        np.savez_compressed(out,actual=words,words=words[n:].reshape(r,b,-1),u=u,w=ww,tree_edges=edges,bits=6,
                            mask=14,templates=words&14)
        products[name]=dict(E2_ha=v,archive_sha256=sha(out),cards=cards,best=winner,emitted=vals,exact_semantics="PASS" if args.check else "not run")
    d=dict(scope="fixed FeMoCo two-body diagnostic, not full score",seed_sha256=sha(args.archive),
           s14_sha256=sha(args.s14),shape=[r,b,c],embedded_e2_ha=init,embedded_resources=caps,
           move_config=dict(rounds=args.rounds,limit=args.limit,max_rows_per_move=args.edits),
           trace=steps,moves=moves,products=products,offers_sha256=
           sha(args.offers_in or args.offers_out) if args.offers_in or args.offers_out else None)
    (args.out/"receipt.json").write_text(json.dumps(d,indent=2)+"\n")
    print("Final: ",[(k,v["E2_ha"],v["best"]["angle_T_pass"]) for k,v in products.items()],flush=True)

if __name__=="__main__":main()
