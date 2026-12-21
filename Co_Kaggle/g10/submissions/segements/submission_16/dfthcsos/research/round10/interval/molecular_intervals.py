"""Fit fixed-FeMoCo low-address exceptions, screened by exact endpoint ranks."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from dfthcsos.verify import evaluate_words, load_inputs
from compact_lookup_frontier import dfs_dims, mixed_count
from banked_anf import anf_coefficients, output_basis
from compact_qrom import bit_table
from compact_integer import group_value_gradient
from quantized_pursuit import read_target, fit_block
from prefix_dfs import build_cached_prefix
from window_templates import resource_rows, L, J
from window_exceptions import rank, pack, unpack, arrays
from check_words import check

def pair_state(t,pair,u,w):
    x=w.transpose(0,2,1)@pair.feature(u)
    e=t-x.reshape(-1,x.shape[-1]).T@x.reshape(-1,x.shape[-1])
    return x,e

def gradients(e,pair,words,edges,bits,n,w,x):
    r,b,_=w.shape
    scale=1<<(bits-1)
    group=words[n:].reshape(r,b,n-1)
    g=np.zeros(words.shape)
    for k in range(r):
        _,grad=group_value_gradient(group[k]*(np.pi/scale),pair,edges,w[k],e+x[k].T@x[k])
        g[n+k*b:n+(k+1)*b]=grad*(np.pi/scale)
    return g

def proposals(table,g,n,max_run):
    """Same pool in both arms: majority of per-word downhill flip votes.

    No padded or one-body address participates. Physical angle lanes are
    grouped across adjacent J7 batches. A masked low-bit flip shifts
    each affected word by plus or minus its bit value on the chart.
    """
    cap_rows,cols=table.shape
    B=-(-cols//J); H=-(-cap_rows//64)
    g0=np.pad(g,((0,H*64-cap_rows),(0,0))).T.reshape(cols,H,64)
    t0=np.pad(table,((0,H*64-cap_rows),(0,0))).T.reshape(cols,H,64)
    result=[]
    for a in range(B):
        for end in range(a+1,min(B,a+max_run)+1):
            for lane in range(J):
                if (end-1)*J+lane>=cols:continue
                ids=np.arange(a,end)*J+lane
                for bit in range(3):
                    one=1<<bit
                    change=one*(1.-2.*((t0[ids]>>bit)&1))
                    costs=g0[ids]*change
                    votes=costs<0
                    select=votes.sum(axis=0)*2>len(ids)
                    nonzero_windows=np.flatnonzero(select.any(axis=-1))
                    for h in nonzero_windows:
                        chosen=select[h]
                        # Hamming reduction towards per-word descent votes.
                        hg=int((2*votes[:,h,chosen]-1).sum())
                        cg=float(-costs[:,h,chosen].sum())
                        p=int.from_bytes(np.packbits(chosen,bitorder="little").tobytes(),"little")
                        result.append((a,end,lane,bit,int(h),p,hg,cg))
    return result

def local_patch(e,pair,edges,n,bits,cur,w,x,a,end,lane,h,bit,p):
    """Copy only affected groups; update exact packed molecular residual."""
    scale=1<<(bits-1)
    row=np.array([i+64*h for i in range(64) if p>>i&1],dtype=np.int64)
    assert row.min()>=n and row.max()<len(cur)
    cols=np.arange(a,end)*J+lane
    arm=cur[np.ix_(row,cols)]^(1<<bit)
    b=w.shape[1]; groups=np.unique((row-n)//b)
    residual=e.copy(); changed=[]
    for k in groups:
        lo=n+k*b
        s=(row>=lo)&(row<lo+b)
        v=cur[lo:lo+b].copy()
        v[np.ix_(row[s]-lo,cols)]=arm[s]
        u=reconstruct_u_vectors(v/scale,edges)
        old=x[k]; new=w[k].T@pair.feature(u)
        # Difference of the two PSD Gram blocks, algebraically exact.
        residual+=old.T@old
        residual-=new.T@new
        changed.append((k,new))
    return residual,changed,row,cols,arm

def compressed_batch_truth_cost(batch, nrows, bits):
    d=np.asarray(batch,dtype=np.uint64).transpose(0,2,1)[None,...].copy()
    out=unpack(d,nrows,J).astype(np.int64)
    return mixed_count(anf_coefficients(output_basis(bit_table(out,bits))[0]),L,0)

def move_arm(t,pair,edges,w,bits,base,mode,cap,limit,rounds,max_run,compressed):
    n=pair.n
    r,b,_=w.shape
    cur=base.copy()
    u=reconstruct_u_vectors(cur[n:]/(1<<(bits-1)),edges).reshape(r,b,n)
    x,e=pair_state(t,pair,u,w)
    _,delta,ranks=arrays(pack(cur,bits))
    q,cache=dfs_dims((len(base)-1).bit_length(),J*bits,L,0)
    cache*=-(-cur.shape[1]//J)
    safe=cache+sum((r+1)//2 for a in ranks for x in a for r in x)
    start_safe=safe
    exact_cost=None
    start_exact=None
    if compressed:
        ec=[compressed_batch_truth_cost(d,len(cur),bits) for d in delta]
        exact_cost=start_exact=cache+sum(ec)
        assert exact_cost<=cap
    else:
        assert safe<=cap
    start_error=value=float(np.linalg.norm(e))
    steps=[]
    diagnostics=[]
    for rnd in range(rounds):
        if mode=="refit-only":break
        g=gradients(e,pair,cur,edges,bits,n,w,x)
        cand=proposals(cur,g,n,max_run)
        by=6 if mode=="hamming" else 7
        order=sorted(cand,key=lambda q:(-q[by],q[:6]))
        tested=over=0
        # Both algorithms may re-visit a coordinate in a later round;
        # within a round, overlapping candidate toggles are tried in rank
        # order and accepted only by the actual residual, never stale g.
        for a,end,lane,bit,h,p,hg,cg in order:
            endpoints=[a,end] if end<len(ranks) else [a]
            old=[ranks[i][lane][bit] for i in endpoints]
            for i in endpoints:delta[i][lane][bit][h]^=p
            new=[rank(delta[i][lane][bit]) for i in endpoints]
            assert all(abs(n0-o0)<=1 for o0,n0 in zip(old,new,strict=True))
            change=sum((n0+1)//2-(o0+1)//2 for n0,o0 in zip(new,old,strict=True))
            if compressed:
                ec_new=[compressed_batch_truth_cost(delta[i],len(cur),bits) for i in endpoints]
                ec_change=sum(q-ec[i] for i,q in zip(endpoints,ec_new,strict=True))
                within=exact_cost+ec_change<=cap
            else:
                within=safe+change<=cap
            if within:
                tested+=1
                e1,y,row,cols,v=local_patch(e,pair,edges,n,bits,cur,w,x,a,end,lane,h,bit,p)
                val=float(np.linalg.norm(e1))
                if val<value-1e-10:
                    for i,r1 in zip(endpoints,new,strict=True):ranks[i][lane][bit]=r1
                    cur[np.ix_(row,cols)]=v
                    for k,z in y:x[k]=z
                    safe+=change
                    if compressed:
                        exact_cost+=ec_change
                        for i,q in zip(endpoints,ec_new,strict=True):ec[i]=q
                    steps.append(dict(round=rnd,batch_start=a,batch_stop=end,lane=lane,
                                      bit=bit,high_window=h,mask=f"{p:016x}",rank_charge=change,
                                      hamming_gain=hg,predicted_squared_gain=cg,
                                      error_2_ha=val,upper_bound_T=safe,exact_T=exact_cost))
                    value=val;e=e1
                else:
                    for i in endpoints:delta[i][lane][bit][h]^=p
                if tested>=limit:break
            else:
                over+=1
                for i in endpoints:delta[i][lane][bit][h]^=p
        diagnostics.append(dict(round=rnd,candidates=len(cand),tested=tested,over_budget=over,accepted=sum(s["round"]==rnd for s in steps)))
        print(json.dumps({"arm":mode,**diagnostics[-1],"error_2_ha":value,"T_bound":safe}),flush=True)
    _,d,ranks2=arrays(pack(cur,bits))
    assert d==delta and ranks2==ranks
    assert safe==cache+sum((r+1)//2 for a in ranks2 for x in a for r in x)
    np.testing.assert_array_equal(cur,unpack(pack(cur,bits),*cur.shape))
    u=reconstruct_u_vectors(cur[n:]/(1<<(bits-1)),edges).reshape(r,b,n)
    ww=w.copy()
    feat=pair.feature(u)
    x2,e2=pair_state(t,pair,u,ww)
    np.testing.assert_allclose(e2,e,atol=2e-10)
    refit_losses=[]
    for _ in range(2):
        for k in range(r):
            xx=x2[k]
            e2+=xx.T@xx
            old_gain=2*np.sum((xx@e2)*xx)-np.square(xx@xx.T).sum()
            gain,v,new=fit_block(e2,feat[k],w.shape[2])
            if gain>=old_gain-1e-10:
                ww[k]=v
                x2[k].fill(0)
                x2[k,:len(new)]=new
            e2-=x2[k].T@x2[k]
        refit_losses.append(float(np.linalg.norm(e2)))
    def official(w):
        h=load_inputs(dict(U=u,W=w,H2_I=w.sum(axis=1),H1_I=np.array(0.),
                           Hsym_lower=np.zeros(n*(n+1)//2)))
        return float(evaluate_words(h,cur,edges,bits)["error_2"])
    np.testing.assert_allclose(official(w),value,atol=2e-10)
    v=official(ww)
    np.testing.assert_allclose(v,refit_losses[-1],atol=2e-10)
    res=resource_rows(cur,bits,w.shape,compile=True)[0]
    q,_=dfs_dims((len(base)-1).bit_length(),J*bits,L,0)
    assert res["angle_width"]==q and res["angle_T_pass"]<=safe
    if compressed:
        assert res["angle_T_pass"]==exact_cost<=cap
    else:
        assert safe<=cap
    out=dict(arm=mode,start_E2=start_error,start_rank_T_bound=start_safe,
             pre_refit_E2=value,post_refit_E2=v,refit_trajectory=refit_losses,
             resource=res,upper_bound_T=safe,trials=diagnostics,accepted=steps,
             cap_charge_mode="compressed" if compressed else "safe_raw",start_exact_charge=start_exact)
    return out,cur,ww

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("seed",type=Path)
    p.add_argument("out",type=Path);p.add_argument("--trials",type=int,default=48)
    p.add_argument("--rounds",type=int,default=2)
    p.add_argument("--max-run",type=int,choices=(1,2,3),default=3)
    p.add_argument("--cap",type=int,help="optional tighter gate cap for matched controls")
    p.add_argument("--mode",choices=("refit-only","hamming","chemistry"),required=True)
    p.add_argument("--check",action="store_true")
    p.add_argument("--compressed",action="store_true",help="charge actual compressed ANF mixed ranks at endpoints")
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    t,pair,edges=read_target(args.s14)
    with np.load(args.seed,allow_pickle=False) as d:
        base,w,bits=d["actual"],d["w"],int(d["bits"])
        np.testing.assert_array_equal(edges,d["tree_edges"])
    assert bits==5 and w.shape==(27,23,16)
    assert np.all((base>>4&1)==(base>>3&1))
    cap52=resource_rows(base,bits,w.shape)[0]["cap_at_lambda52"]
    cap=min(args.cap,cap52) if args.cap is not None else cap52
    rec,cur,wfit=move_arm(t,pair,edges,w,bits,base,args.mode,cap,args.trials,args.rounds,args.max_run,args.compressed)
    rec.update(seed_sha256=hashlib.sha256(args.seed.read_bytes()).hexdigest(),
               s14_sha256=hashlib.sha256(args.s14.read_bytes()).hexdigest(),
               cap_at_lambda52=cap52, search_cap=cap,shape=list(w.shape),bits=bits,
               max_trials_per_round=args.trials,rounds=args.rounds,max_run=args.max_run)
    if args.check:
        d=args.out/"lookup"
        d.mkdir()
        np.savez_compressed(d/"submission.npz",angle_words=cur)
        for i,words in enumerate(batch_deltas(cur,J)):
            circ=build_cached_prefix(words,bits,L,0,compress_output=True)
            circ.to_file(d/f"angle_k_{i}.kmb",format="kmb")
        check(d,seed=91703)
        rec["exhaustive_xor_twice_dirty_padding"]="PASS"
    (args.out/"receipt.json").write_text(json.dumps(rec,indent=2,allow_nan=False)+"\n")
    np.savez_compressed(args.out/"diagnostic.npz",actual=cur,w=wfit,tree_edges=edges,bits=bits)

if __name__=="__main__":
    main()
