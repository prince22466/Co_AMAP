"""Early unequal angular precision for original FeMoCo, with unchanged b6 layout."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from quantized_pursuit import read_target, make_starts, fit_block, quantize
from compact_lookup_frontier import case, mixed_count, dfs_dims, score_card
from banked_anf import anf_coefficients, output_basis
from compact_qrom import bit_table
from prefix_dfs import build_cached_prefix

BITS=6

def packed_grid_mask(cost, size, batch=7):
    """Choose same-size low-sensitivity columns with coherent batch deltas."""
    n=len(cost)
    penalty=float(max(np.sort(cost)[size-1],1e-14))
    total={0:(0.,())}
    for l in range(batch):
        ids=list(range(l,n,batch))
        # For a live word whose other endpoint is padding, only one
        # physical coarse column is needed. Otherwise both must be coarse.
        paths={(0,0):(0.,())}
        for j,k in enumerate(ids):
            cand={}
            for (count,last),(value,pick) in paths.items():
                for on in (0,1):
                    if count+on>size: continue
                    savings=on*(last+(j==0)+(j==len(ids)-1 and k+batch<(1+(n-1)//batch)*batch))
                    score=value+on*cost[k]-penalty*savings
                    key=(count+on,on); item=(score,pick+((k,) if on else ()))
                    if key not in cand or item<cand[key]: cand[key]=item
            paths=cand
        update={}
        for count1,(val1,a) in total.items():
            for (count2,_),(val2,b) in paths.items():
                k=count1+count2
                if k>size: continue
                item=(val1+val2,a+b)
                if k not in update or item<update[k]: update[k]=item
        total=update
    return np.sort(total[size][1])

def calibrated_cols(pilot, count, stride, mode):
    with np.load(pilot,allow_pickle=False) as d:
        e,w,word=d['tree_edges'],d['w'],d['words']
    flat=word.reshape(-1,len(e)); v=np.zeros((len(flat),len(e)+1));v[:,0]=1
    # Squared perturbation of u u^T for each angle is 2 ||du||^2.
    # Weight by the corresponding physical coefficient row magnitude.
    importance=[];weight=np.square(w).sum(axis=-1).reshape(-1)
    for k,(p,c) in enumerate(e):
        a,b=v[:,p].copy(),v[:,c].copy()
        shift=(np.rint(flat[:,k]/stride)*stride-flat[:,k])*np.pi/32
        importance.append(float(np.dot(weight,(a*a+b*b)*shift*shift)))
        th=flat[:,k]*np.pi/32
        v[:,p]=a*np.cos(th)-b*np.sin(th);v[:,c]=a*np.sin(th)+b*np.cos(th)
    if mode=='control': idx=[]
    elif mode=='sensitivity': idx=np.argsort(importance,kind='stable')[:count]
    elif mode=='paired': idx=packed_grid_mask(importance,count)
    else: idx=np.sort(np.random.default_rng(1285).choice(len(e),count,replace=False))
    return np.asarray(idx,dtype=int),importance

def clip(words,edges,idx,stride):
    words=words.copy()
    words[:,idx]=(np.rint(words[:,idx]/stride).astype(np.int64)*stride)%(1<<BITS)
    return words,reconstruct_u_vectors(words/(1<<(BITS-1)),edges)

def pursue(t,p,e,shape,idx,stride,sweeps,seed):
    r,b,c=shape;rng=np.random.default_rng(seed); residual=t.copy(); rec=[];groups=[]
    for sweep in range(1+sweeps):
        for g in range(r):
            if g<len(groups):
                old=groups[g]
                residual+=old[4].T@old[4]
            else: old=None
            proposals=list(make_starts(residual,p,b,rng,6,True))
            if old is not None:
                proposals.append(("prior_dictionary",old[2]))
            chosen=None
            gain=-1.
            for name,new in proposals:
                word,u=quantize(new,e,BITS)
                word,u=clip(word,e,idx,stride)
                h,w,x=fit_block(residual,p.feature(u),c)
                if h>gain: gain=h; chosen=(name,word,u,w,x)
            if old is not None:
                h,w,x=fit_block(residual,p.feature(old[2]),c)
                if h>gain:
                    chosen=("unchanged_words",old[1],old[2],w,x)
            if old is None: groups.append(chosen)
            else: groups[g]=chosen
            residual-=chosen[4].T@chosen[4]
            rec.append({"sweep":sweep,"group":g,"mode":chosen[0],"E2":float(np.linalg.norm(residual))})
        print(json.dumps(rec[-1]),flush=True)
    words=np.stack([g[1] for g in groups]);u=np.stack([g[2] for g in groups]);w=np.stack([g[3] for g in groups])
    np.testing.assert_equal(words[...,idx]%stride,0)
    return words,u,w,rec

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--source",type=Path,required=True);a.add_argument("--pilot",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    a.add_argument("--mode",choices=("control","sensitivity","random","paired"),required=True);a.add_argument("--columns",type=int,default=18);a.add_argument("--stride",type=int,default=4);a.add_argument("--sweeps",type=int,default=1);a.add_argument("--seed",type=int,default=839)
    x=a.parse_args(); x.out.mkdir(exist_ok=False,parents=True)
    t,p,e=read_target(x.source)
    idx,importance=calibrated_cols(x.pilot,x.columns,x.stride,x.mode)
    words,u,w,rec=pursue(t,p,e,(24,25,18),idx,x.stride,x.sweeps,x.seed)
    archive=x.out/"diagnostic_seed.npz"
    np.savez_compressed(archive,words=words,u=u,w=w,bits=BITS,tree_edges=e)
    shape,bits,_,actual,_,m=case(archive)
    np.testing.assert_allclose(m["error_2"],rec[-1]["E2"],rtol=0,atol=2e-10)
    np.testing.assert_equal(actual[76:,idx]%x.stride,0)
    j=7;l=6;k=0;n=(len(actual)-1).bit_length()
    width,fix=dfs_dims(n,j*bits,l,k)
    tcount=0
    for b in batch_deltas(actual,j):
        tab=anf_coefficients(output_basis(bit_table(b,bits))[0])
        predicted=fix+mixed_count(tab,l,k)
        circ=build_cached_prefix(b,bits,l,k,compress_output=True)
        assert circ.operation_statistics().num_toffoli_like==predicted and circ.num_qubits==width
        tcount+=predicted
    d={"scope":"R24 FeMoCo word-only chemistry and exact emitted diagnostic lookup counts. Not a full score.",
       "mode":x.mode,"shape":shape,"bits":bits,"stride":x.stride,"seed":x.seed,"sweeps":x.sweeps,
       "coarse_columns":idx.tolist(),"orbital_coverage":int(np.count_nonzero(np.any(np.abs(u)>1e-14,axis=(0,1)))),"pilot_importance":importance,"trajectory":rec,"metrics":m,
       "pilot_sha256":hashlib.sha256(x.pilot.read_bytes()).hexdigest(),"archive_sha256":hashlib.sha256(archive.read_bytes()).hexdigest(),
       "lookup":score_card(shape,bits,j,tcount,width,"emitter-checked ANF DFS",low_split=l,prefix_bits=k)}
    (x.out/"receipt.json").write_text(json.dumps(d,indent=2,allow_nan=False)+"\n")
    print(x.mode,m["error_2"],tcount,flush=True)

if __name__=="__main__":
    main()
