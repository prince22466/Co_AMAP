"""Fixed FeMoCo: fit compact dictionaries already satisfying per-window word constraints."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from dfthcsos.verify import evaluate_words,passes_accuracy
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from quantized_pursuit import read_target,make_starts,quantize,fit_block
from compact_integer import group_value_gradient
from angle_gauge import gauge_words
from compact_cofit import admissible,first_words
from shannon_lookup import build as build_shannon
from prefix_dfs import build_cached_prefix

J,L,K=7,6,2

def importance(words,e,bits):
    """Amplitude available to perturb during each ordered Givens step."""
    u=np.zeros((len(words),len(e)+1));u[:,0]=1.
    z=np.empty(words.shape,float)
    a=np.pi*words/(1<<(bits-1))
    for k,(p,c) in enumerate(e):
        v,w=u[:,p].copy(),u[:,c].copy()
        z[:,k]=v*v+w*w
        u[:,p]=v*np.cos(a[:,k])-w*np.sin(a[:,k])
        u[:,c]=v*np.sin(a[:,k])+w*np.cos(a[:,k])
    return z

def windows(words,weights,nlanes):
    """Choose labels once from a seed for importance; from-fit starts empty."""
    stride=(1<<(len(words)-1).bit_length())>>K
    locks=[]
    for base in range(0,len(words),stride):
        stop=min(base+stride,len(words))
        x,s=words[base:stop],weights[base:stop]
        candidates=[]
        for i in range(words.shape[1]-J):
            j=i+J
            par=(x[:,i]^x[:,j])&1
            q=np.minimum(s[:,i],s[:,j])
            taps=np.arange(stop-base)>>L
            a=np.bincount(taps,weights=q*par,minlength=stride>>L)
            b=np.bincount(taps,weights=q*(1-par),minlength=stride>>L)
            label=b<a
            if (stop-base)%(1<<L): label[taps[-1]]=False
            risk=float(q[par!=label[taps]].sum())
            candidates.append((risk,i,j,label))
        used=set(); count=0
        for risk,i,j,label in sorted(candidates,key=lambda x:(x[0],x[1])):
            if i in used or j in used:continue
            if count>=nlanes:break
            used|={i,j};count+=1
            locks.append((base,stop,i,j,label.tolist()))
    return locks

def select_rows(rows,lo,hi):
    return np.flatnonzero((lo<=rows)&(rows<hi))

def project(words,e,bits,locks,rows):
    """Repair parity for every proposed orbital before exact PSD acceptance."""
    out=words.copy(); cost=importance(words,e,bits)
    for lo,hi,i,j,label in locks:
        a=select_rows(rows,lo,hi)
        if not len(a):continue
        want=np.asarray(label)[(rows[a]-lo)>>L]
        a=a[((out[a,i]^out[a,j])&1)!=want]
        if not len(a):continue
        jj=np.where(cost[a,i]<=cost[a,j],i,j)
        q=out[a,jj]
        # Both directions can be admissible. Prefer the smaller signed angle.
        m=1<<bits
        plus=(q+1)%m;minus=(q-1)%m
        choose=admissible(plus,bits)&(~admissible(minus,bits) | (np.minimum(plus,m-plus)<=np.minimum(minus,m-minus)))
        out[a,jj]=np.where(choose,plus,minus)
    assert admissible(out,bits).all()
    return out

def validate(words,locks):
    for lo,hi,i,j,label in locks:
        np.testing.assert_array_equal((words[lo:hi,i]^words[lo:hi,j])&1,
            np.asarray(label)[np.arange(hi-lo)>>L])

def fit(t,pair,e,bits,shape,locks,greedy_sweeps,native_sweeps,seed):
    r,b,c=shape; n=pair.n
    m=1<<bits; unit=np.pi/(m//2)
    res=t.copy(); rng=np.random.default_rng(seed); groups=[]
    trace=[]
    for sweep in range(greedy_sweeps+native_sweeps):
        for k in range(r):
            address=n+k*b+np.arange(b)
            old=groups[k] if k<len(groups) else None
            if old is not None:res+=old[4].T@old[4]
            if sweep<greedy_sweeps:
                candidates=[]
                for name, vec in make_starts(res,pair,b,rng,6,diagcross=True):
                    word=quantize(vec,e,bits)[0]
                    word=gauge_words(word,e,bits)[0]
                    candidates.append((name,project(word,e,bits,locks,address)))
            else:
                word=old[1]; _,grad=group_value_gradient(word*unit,pair,e,old[3],res)
                a=np.arange(b);i=np.argmax(np.abs(grad),axis=1)
                one=np.zeros_like(word);one[a,i]=-np.sign(grad[a,i]).astype(np.int64)
                scale=max(1e-30,np.max(np.abs(grad)))
                moves=[one]+[np.rint(-grad*f/scale).astype(np.int64) for f in (1,2,4,8)]
                candidates=[("native_"+str(i),project(np.where(admissible((word+move)%m,bits),
                              (word+move)%m,word),e,bits,locks,address)) for i,move in enumerate(moves)]
            if old is not None:candidates.append(("incumbent",old[1]))
            best=None
            for name,word in candidates:
                if not admissible(word,bits).all():raise ValueError("outside gauge")
                u=reconstruct_u_vectors(word/(m//2),e)
                gain,w,x=fit_block(res,pair.feature(u),c)
                if best is None or gain>best[0]:best=(gain,word,u,w,x,name)
            if old is None:groups.append(best)
            else:groups[k]=best
            res-=best[4].T@best[4]
        err=float(np.linalg.norm(res))
        assert not trace or err<=trace[-1]+1e-9
        trace.append(err);print(json.dumps({"sweep":sweep+1,"e2_ha":err}),flush=True)
    words=np.stack([g[1] for g in groups]);u=np.stack([g[2] for g in groups]);w=np.stack([g[3] for g in groups])
    x=np.concatenate([g[4] for g in groups])
    np.testing.assert_allclose(trace[-1],np.linalg.norm(t-x.T@x),atol=2e-10)
    return words,u,w,trace

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("s14",type=Path);a.add_argument("early_seed",type=Path);a.add_argument("out",type=Path)
    a.add_argument("--lanes",type=int,default=16)
    a.add_argument("--greedy",type=int,default=2)
    a.add_argument("--native",type=int,default=2)
    p=a.parse_args();p.out.mkdir()
    t,pair,edges=read_target(p.s14);n=pair.n
    with np.load(p.early_seed,allow_pickle=False) as d:
        raw,u,w,bits=d["words"],d["u"],d["w"],int(d["bits"])
    assert bits==6 and w.shape==(24,25,18)
    twob=gauge_words(raw.reshape(-1,n-1),edges,bits)[0]
    _,first=first_words(u,w,edges,bits)
    allw=np.concatenate((first,twob))
    lock=windows(allw,importance(allw,edges,bits),p.lanes)
    words,u,w,trace=fit(t,pair,edges,bits,w.shape,lock,p.greedy,p.native,839)
    d,first=first_words(u,w,edges,bits)
    first=project(first,edges,bits,lock,np.arange(n))
    actual=np.concatenate((first,words.reshape(-1,n-1)))
    validate(actual,lock)
    met=evaluate_words(d,actual,edges,bits)
    np.testing.assert_allclose(met["error_2"],trace[-1],atol=2e-10)
    measure={}
    for mode in ("shannon_window","anf_dfs"):
        cs=[(build_shannon(b,bits,K,L) if mode=="shannon_window" else
            build_cached_prefix(b,bits,L,0,compress_output=True)) for b in batch_deltas(actual,J)]
        measure[mode]={"forward_T":sum(int(c.operation_statistics().num_toffoli_like) for c in cs),
                      "peak_ANGLE_Q":max(c.num_qubits for c in cs)}
    dst=p.out/"diagnostic.npz"
    np.savez_compressed(dst,u=u,w=w,bits=bits,words=words,tree_edges=edges,actual=actual)
    result={"scope":"Fixed FeMoCo word-only chemistry and exact emitted lookup counts; not full circuit verification.",
       "shape":list(w.shape),"bits":bits,"window_prefix_bits":K,"batch":J,"low_split":L,
       "lanes_per_live_window":p.lanes,"locks":lock,"trajectory":trace,
       "official_E2_ha":met["error_2"],"official_word_pass":bool(passes_accuracy(met)),
       "resources":measure,"early_seed_sha256":hashlib.sha256(p.early_seed.read_bytes()).hexdigest(),
       "diagnostic_sha256":hashlib.sha256(dst.read_bytes()).hexdigest()}
    print(json.dumps(result),flush=True)
    (p.out/"receipt.json").write_text(json.dumps(result,indent=2)+"\n")

if __name__=="__main__":main()
