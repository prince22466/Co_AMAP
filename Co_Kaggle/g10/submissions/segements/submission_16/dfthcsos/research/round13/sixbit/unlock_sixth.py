"""Fixed FeMoCo: turn on a sparse b6 bit with exact lookup and molecular guards."""
import argparse, hashlib, json
from functools import lru_cache
from pathlib import Path
import numpy as np
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from dfthcsos.verify import load_inputs, evaluate_words
from compact_integer import group_value_gradient
from quantized_pursuit import read_target, fit_block
from compact_lookup_frontier import score_card, dfs_dims, mixed_count
from compact_qrom import bit_table
from prefix_dfs import anf_coefficients, output_basis, build_cached_prefix
from rebase_lookup import quotient_rebase, int_words, wrap
from check_words import check
from fixed_geometry_rank import cap_start

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

@lru_cache(maxsize=384)
def charge(blob, nrows, j):
    d=np.frombuffer(blob,dtype=np.int64).reshape(nrows,j)
    l=6; nb=(nrows-1).bit_length()
    q,cache=dfs_dims(nb,6*j,l,0)
    t,_,_=quotient_rebase(bit_table(d,6),l)
    a=anf_coefficients(output_basis(t)[0])
    return int(cache+mixed_count(a,l,0)),int(q)

def bill(actual,shape,js=(7,8)):
    cards=[]
    for j in js:
        cnt=[charge(np.ascontiguousarray(d,dtype=np.int64).tobytes(),len(d),j)
             for d in batch_deltas(actual,j)]
        q=max(w for _,w in cnt)
        card=score_card(shape,6,j,sum(t for t,_ in cnt),q,"b6 quotient DFS")
        cards.append(card)
    return cards

def orbit(words,edges):
    return reconstruct_u_vectors(words/32,edges)

def embed(d,t,pair,edges):
    r,b,_=d["w"].shape
    actual=np.asarray(d["actual"],dtype=np.int64)
    if int(d["bits"])==5: actual=2*actual
    elif int(d["bits"])!=6 or np.any(actual&1):
        raise ValueError("need a b5 seed or equivalent b6 seed with a closed sixth bit")
    words=actual[pair.n:].reshape(r,b,-1)
    u=orbit(words.reshape(r*b,-1),edges).reshape(r,b,-1)
    np.testing.assert_allclose(u, d["u"],rtol=0.,atol=5e-14)
    f=pair.feature(u)
    w=np.stack([cap_start(fg,wg,12) for fg,wg in zip(f,d["w"])])
    x=w.transpose(0,2,1)@f
    res=t.copy()
    for z in x: res-=z.T@z
    return actual,w,x,res

def refit(actual,w,x,res,groups,pair,edges,b):
    for k in groups:
        rr=slice(pair.n+k*b,pair.n+(k+1)*b)
        old=x[k].copy()
        res+=old.T@old
        _,nw,nx=fit_block(res,pair.feature(orbit(actual[rr],edges)),12)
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
        _,nw,nx=fit_block(res,pair.feature(orbit(actual[rr],edges)),12)
        npad=np.zeros_like(x[k]);npad[:len(nx)]=nx
        res-=npad.T@npad
        ow.append(nw); ox.append(npad)
    return ow, ox

def slate(a,w,x,res,pair,edges,b,edits):
    unit=np.pi/32
    n=pair.n
    g=np.zeros_like(a,dtype=float)
    for k in range(len(x)):
        rr=slice(n+k*b,n+(k+1)*b)
        _,g[rr]=group_value_gradient(a[rr]*unit,pair,edges,w[k],res+x[k].T@x[k])
    # Coordinate flips on the new bit only. Even->odd is +π/32; reversing
    # a previously accepted odd bit rotates by -π/32.
    delta=np.where(a&1,-1,1)*unit
    g*=delta
    offers=[]
    for lo in range(0,len(a),64):
        rr=np.arange(max(lo,n),min(lo+64,len(a)))
        for col in range(a.shape[1]):
            cand=rr[g[rr,col]<-1e-13]
            if not len(cand):continue
            cand=cand[np.argsort(g[cand,col],kind="stable")[:edits]]
            offers.append((float(g[cand,col].sum()),lo,col,cand))
    return sorted(offers,key=lambda m:m[:3])

def emit(actual,card,out,do_check):
    out.mkdir()
    j=card["J"]
    np.savez_compressed(out/"submission.npz",angle_words=actual)
    vals=[]
    for k,d in enumerate(batch_deltas(actual,j)):
        t,ops,_=quotient_rebase(bit_table(d,6),6)
        c=wrap(build_cached_prefix(int_words(t,6),6,6,0,compress_output=True),ops)
        vals.append((int(c.operation_statistics().num_toffoli_like),int(c.num_qubits)))
        c.to_file(out/f"angle_k_{k}.kmb",format="kmb")
    assert sum(t for t,_ in vals)==card["angle_T_pass"]
    assert max(q for _,q in vals)==card["angle_width"]
    if do_check:check(out,seed=52144)
    return vals

def official(a,w,pair,edges,b):
    r=len(w); n=pair.n
    u=orbit(a[n:],edges).reshape(r,b,n)
    obj=load_inputs(dict(U=u,W=w,H2_I=w.sum(axis=1),H1_I=np.array(0.),
                          Hsym_lower=np.zeros(n*(n+1)//2)))
    return evaluate_words(obj,a,edges,6)["error_2"],u

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("archive",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--rounds",type=int,default=3);p.add_argument("--limit",type=int,default=20)
    p.add_argument("--edits",type=int,default=10);p.add_argument("--check",action="store_true")
    args=p.parse_args(); t,pair,edges=read_target(args.s14)
    with np.load(args.archive,allow_pickle=False) as dat:d=dict(dat)
    a,w,x,res=embed(d,t,pair,edges); seed=a.copy()
    r,b,c=w.shape; n=pair.n
    init=float(np.linalg.norm(res)); caps=bill(a,w.shape)
    args.out.mkdir()
    # Matched frozen-word control follows exactly the same accepted-slot
    # group visits, in addition to the same full cyclic sweeps.
    wc,xc,rc=w.copy(),x.copy(),res.copy()
    steps=[]; moves=[]
    for i in range(args.rounds):
        order=list(range(r)) if i%2==0 else list(reversed(range(r)))
        refit(a,w,x,res,order,pair,edges,b)
        refit(seed,wc,xc,rc,order,pair,edges,b)
        shortlisted=slate(a,w,x,res,pair,edges,b,args.edits)[:args.limit]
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
           trace=steps,moves=moves,products=products)
    (args.out/"receipt.json").write_text(json.dumps(d,indent=2)+"\n")
    print("Final: ",[(k,v["E2_ha"],v["best"]["angle_T_pass"]) for k,v in products.items()],flush=True)

if __name__=="__main__":main()
