"""Reinvest b5 FeMoCo preparation/lookup headroom in new molecular rays."""
import argparse, json
from functools import lru_cache
from pathlib import Path
import numpy as np
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from quantized_pursuit import read_target, quantize, fit_block
from prefix_dfs import anf_coefficients, output_basis,build_cached_prefix
from compact_qrom import bit_table
from compact_lookup_frontier import dfs_dims, mixed_count, score_card
from rebase_lookup import quotient_rebase,wrap,int_words
from check_words import check
from address_regroup import digest, N, CAP
from spectral_bank import union_floor

J=8;BITS=5

@lru_cache(maxsize=240)
def batch(blob,rows):
    delta=np.frombuffer(blob,np.int64).reshape(rows,J)
    t0=bit_table(delta,BITS); n=(rows-1).bit_length()
    best=None
    for low in (5,6):
        w,fixed=dfs_dims(n,J*BITS,low,0)
        t,_,_=quotient_rebase(t0,low)
        price=fixed+mixed_count(anf_coefficients(output_basis(t)[0]),low,0)
        v=(int(price),w,low)
        best=v if best is None else min(best,v)
    return best

def price(tab, shape):
    cards=[batch(np.ascontiguousarray(d,dtype=np.int64).tobytes(),len(tab)) for d in batch_deltas(tab,J)]
    total=sum(x[0] for x in cards); width=max(x[1] for x in cards)
    return score_card(shape,BITS,J,total,width,"exact b5 per-batch packed rank"),cards

def build_and_check(tab, shape, out):
    sc,cs=price(tab,shape)
    out.mkdir()
    np.savez_compressed(out/"submission.npz",angle_words=tab)
    for i,(delta,(n,q,low)) in enumerate(zip(batch_deltas(tab,J),cs,strict=True)):
        t,op,_=quotient_rebase(bit_table(delta,BITS),low)
        c=wrap(build_cached_prefix(int_words(t,BITS),BITS,low,0,compress_output=True),op)
        assert c.operation_statistics().num_toffoli_like==n and c.num_qubits==q
        c.to_file(out/f"angle_k_{i}.kmb",format="kmb")
    check(out,seed=52144)
    return dict(result=sc,checks=81920,lookup_exact="PASS",batches=cs)

def opts(pair,edges,base,dense,res,F):
    # All rows remain in their exact original physical group, except
    # positions explicitly picked as newly refined directions.
    signs=np.where(np.sum(base*dense,axis=1)<0,-1.,1.)
    paths=[]
    span=np.linalg.svd(F,full_matrices=False)[-1]
    for lam in (.40,.80,1.):
        q=(1-lam)*base+lam*dense*signs[:,None]
        q/=np.linalg.norm(q,axis=1,keepdims=True)
        words,u=quantize(q,edges,BITS)
        ff=pair.feature(u)
        perp=ff-(ff@span.T)@span
        v=np.sum((perp@res)*perp,axis=1)/np.maximum(np.sum(perp*perp,axis=1),1.e-10)
        keep=np.argsort(-v)[:5]
        for j in keep:
            if np.linalg.norm(u[j]-base[j])>1.e-10:
                paths.append((lam,int(j),words[j],u[j]))
    return paths

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("base",type=Path);p.add_argument("teacher",type=Path)
    p.add_argument("out",type=Path);p.add_argument("--steps",type=int,default=2)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    t,pair,edges=read_target(a.s14)
    d=dict(np.load(a.base,allow_pickle=False));z=dict(np.load(a.teacher,allow_pickle=False))
    edges=d["tree_edges"];np.testing.assert_array_equal(edges,z["tree_edges"])
    assert int(d["bits"])==BITS
    R,B,C=d["w"].shape;n=len(t)
    record={}
    for mode in ("fixed","exchange"):
        arr=d["actual"].copy();u=d["u"].copy();w=d["w"].copy();F=pair.feature(u)
        X=w.transpose(0,2,1)@F
        xx=X.reshape(-1,n); e=t-xx.T@xx; tr=[float(np.linalg.norm(e))]
        acc=[]
        for step in range(a.steps):
            for g in range(R) if step%2==0 else reversed(range(R)):
                e+=X[g].T@X[g]
                val,wt,x=fit_block(e,F[g],C)
                if mode=="exchange":
                    options=[]
                    for prop in opts(pair,edges,u[g],z["u"][g],e,F[g]):
                        lam,j,word,vec=prop
                        ff=F[g].copy();ff[j]=pair.feature(vec)
                        v0,q0,x0=fit_block(e,ff,C)
                        if v0>val+1.e-10:options.append((v0,q0,x0,prop,ff))
                    for v0,q0,x0,(lam,j,word,vec),ff in sorted(options,key=lambda e:-e[0])[:5]:
                        tmp=arr.copy();tmp[N+g*B+j]=word
                        q,_=price(tmp,w.shape)
                        if q["proxy_lambda52"]>CAP:continue
                        acc.append(dict(sweep=step,g=int(g),slot=j,alpha=lam,E2_drop_sq=v0-val,
                                        T_per_pass=q["angle_T_pass"]))
                        val,wt,x=v0,q0,x0;F[g]=ff;arr=tmp;u[g,j]=vec
                        break
                w[g]=wt;X[g].fill(0.);X[g,:len(x)]=x
                e-=X[g].T@X[g]
            tr.append(float(np.linalg.norm(e)))
            print(mode,step,tr[-1],len(acc),flush=True)
        uu=reconstruct_u_vectors(arr[N:]/16,edges).reshape(u.shape)
        np.testing.assert_allclose(uu,u,rtol=0.,atol=2.e-13)
        xx=(w.transpose(0,2,1)@pair.feature(uu)).reshape(-1,n)
        actual=float(np.linalg.norm(t-xx.T@xx))
        assert abs(actual-tr[-1])<2.e-8
        px,cs=price(arr,w.shape)
        dest=a.out/f"{mode}.npz"
        np.savez_compressed(dest,u=u,w=w,bits=BITS,tree_edges=edges,actual=arr,words=arr[N:].reshape(R,B,-1))
        record[mode]=dict(E2_Ha=actual,trace=tr,addresses_touched=len(acc),accepted=acc,
            price=px,fixed_span_floor_Ha=union_floor(t,pair.feature(u)),archive_sha256=digest(dest))
    if record["exchange"]["E2_Ha"]<record["fixed"]["E2_Ha"] and record["exchange"]["price"]["proxy_lambda52"]<=CAP:
        payload=np.load(a.out/"exchange.npz",allow_pickle=False)
        record["exchange"]["verified_lookup"]=build_and_check(payload["actual"],payload["w"].shape,a.out/"lookup")
    (a.out/"receipt.json").write_text(json.dumps(dict(base_sha256=digest(a.base),
        teacher_sha256=digest(a.teacher),target_sha256=digest(a.s14),scope=__doc__,
        stages=record),indent=2)+"\n")

if __name__=="__main__":
    main()
