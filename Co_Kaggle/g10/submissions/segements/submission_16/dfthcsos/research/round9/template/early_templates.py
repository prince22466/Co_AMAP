"""Fixed FeMoCo: test restricted rank window families before PSD pursuit."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import early_windows as baseline
import window_templates as seed_templates
from dfthcsos.verify import evaluate_words
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from quantized_pursuit import read_target, fit_block
from compact_cofit import admissible, first_words
from compact_lookup_frontier import case

def fit_xor_templates(data, live, rank):
    """Learn a GF(2) XOR span for a lane; test every span vector/complement."""
    n,w=data.shape
    templates=np.unique(data[live.all(axis=1)],axis=0)
    templates=np.unique(templates ^ templates[:,:1],axis=0)
    templates=templates[templates.any(axis=1)]
    span=np.zeros((1,w),dtype=bool)
    def distance(patterns):
        errors=np.count_nonzero((data[:,None,:]^patterns[None,:,:]) & live[:,None,:],axis=-1)
        size=live.sum(axis=1)[:,None]
        return np.minimum(errors,size-errors), errors*2>size
    for _ in range(rank):
        if not len(templates):break
        current,_=distance(span)
        new=(templates[:,None,:]^span[None,:,:]).reshape(-1,w)
        joint,_=distance(new)
        costs=joint.reshape(n,len(templates),len(span)).min(axis=-1)
        improvement=(np.maximum(0,current.min(axis=-1)[:,None]-costs)).sum(axis=0)
        pick=int(improvement.argmax())
        if improvement[pick]==0:break
        p=templates[pick]
        span=np.concatenate((span,span^p))
        templates=np.delete(templates,pick,axis=0)
    costs,comp=distance(span)
    dest=costs.argmin(axis=1)
    return (span[dest]^comp[np.arange(n),dest,None])&live

def constraint_table(words,bits,lock_bits,rank):
    n,c=words.shape; W=64; H=(n+W-1)//W
    out=np.zeros_like(words)
    for lane in range(7):
        cols=np.arange(lane,c,7)
        length=len(cols)
        original=np.pad(words[:,cols].T,((0,0),(0,H*W-n))).reshape(length*H,W)
        live=np.broadcast_to(np.arange(H*W)<n,(length,H*W)).reshape(length*H,W)
        for bit in lock_bits:
            tab=fit_xor_templates((original>>bit&1).astype(bool),live,rank)
            ret=tab.reshape(length,H*W)[:,:n].T
            out[:,cols]|=ret.astype(np.int64)<<bit
            if bit==bits-2:
                out[:,cols]|=ret.astype(np.int64)<<(bits-1)
    return out

def nearest_builder(table, bits, locked):
    """Preserve hard planes; pick nearest circular allowed word across all free bits."""
    allowed=np.flatnonzero(admissible(np.arange(1<<bits),bits))
    q=np.arange(1<<bits)
    delta=abs(q[:,None]-allowed[None,:])
    distance=np.minimum(delta,(1<<bits)-delta)
    compat=(allowed[None,:]&locked)==q[:,None]
    tmp=np.where(compat[:,None,:],distance[None,:,:],1<<bits)
    best=allowed[tmp.argmin(axis=2)]
    def project(words,edges,bits_arg,locks,rows):
        want=table[rows]
        out=best[want,words]
        assert np.all((out&locked)==want)
        return out
    return project

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def late_controls(seed,g,project,edges,bits,n,t,pair,shape,seed_met):
    """Late projection with archived coefficients, then cyclic PSD block refit."""
    with np.load(seed,allow_pickle=False) as dat:
        wu=dat["w"]; gu=dat["u"]
    projected=project(g,edges,bits,[],np.arange(len(g)))
    do0,_=first_words(gu,wu,edges,bits)
    pre=float(evaluate_words(do0,projected,edges,bits)["error_2"])
    vs=reconstruct_u_vectors(projected[n:]/(1<<(bits-1)),edges).reshape(gu.shape)
    feats=pair.feature(vs)
    xs=wu.transpose(0,2,1)@feats
    rf=t.copy()
    for x in xs:rf-=x.T@x
    np.testing.assert_allclose(np.linalg.norm(rf),pre,atol=2e-10)
    path=[pre]
    for _ in range(2):
        for k,f in enumerate(feats):
            rf+=xs[k].T@xs[k]
            _,_,x=fit_block(rf,f,shape[-1])
            xs[k].fill(0)
            xs[k,:len(x)]=x
            rf-=x.T@x
        val=float(np.linalg.norm(rf))
        assert val<=path[-1]+1e-8
        path.append(val)
    return dict(seed_e2=float(seed_met["error_2"]),frozen_coefficient_e2=pre,
                cyclic_psd_refit_e2=path[1:])
    
def run(s14, seed, out, mask, rank, greedy, native, rngseed, compile_circuits=True):
    out.mkdir(parents=True,exist_ok=False)
    shape,bits,_,g,_,seed_met=case(seed)
    t,pair,edges=read_target(s14)
    n=pair.n
    lock_bits=tuple(i for i in range(bits-1) if mask>>i&1)
    if bits-2 in lock_bits:mask|=1<<(bits-1)
    table=constraint_table(g,bits,lock_bits,rank)
    old=baseline.project
    baseline.project=project=nearest_builder(table,bits,mask)
    try:words,u,w,trace=baseline.fit(t,pair,edges,bits,shape,[],greedy,native,rngseed)
    finally:baseline.project=old
    d,first=first_words(u,w,edges,bits)
    actual=np.concatenate((project(first,edges,bits,[],np.arange(n)),words.reshape(-1,n-1)))
    met=evaluate_words(d,actual,edges,bits)
    np.testing.assert_allclose(met["error_2"],trace[-1],atol=2e-10)
    r=seed_templates.resource_rows(actual,bits,shape,compile=compile_circuits)
    path=out/"diagnostic.npz"
    np.savez_compressed(path,u=u,w=w,bits=bits,words=words,tree_edges=edges,actual=actual,
                        templates=table,mask=mask)
    post=late_controls(seed,g,project,edges,bits,n,t,pair,shape,seed_met)
    report=dict(scope="fixed FeMoCo diagnostics; no full score",shape=list(shape),bits=bits,
                lock_bits=list(lock_bits),template_xor_rank=rank,greedy_sweeps=greedy,native_sweeps=native,
                rngseed=rngseed,trajectory=trace,official_e2_ha=met["error_2"],word_gate=.020,
                exact_resource=r,late_controls=post,source_sha256=sha(s14),seed_sha256=sha(seed),
                diagnostic_sha256=sha(path))
    (out/"receipt.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report),flush=True)

def selftest():
    rng=np.random.default_rng(42)
    a,b=rng.integers(0,2,(2,64),dtype=bool)
    observation=np.stack([a,b,a^b,~(a^b),~b,~a])
    assert np.array_equal(fit_xor_templates(observation,np.ones_like(observation),2),observation)
    x=np.arange(16)[None,:]
    vals=np.arange(16)[None,:]&3
    y=nearest_builder(vals,4,3)(x,None,4,None,np.array([0]))
    assert np.all(y&3==vals)
    print("XOR span recovers synthetic complementary family; exact low constraints tested.")
if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("s14",type=Path,nargs="?");a.add_argument("seed",type=Path,nargs="?")
    a.add_argument("out",type=Path,nargs="?");a.add_argument("--mask",type=int,default=3)
    a.add_argument("--rank",type=int,default=1);a.add_argument("--greedy",type=int,default=2)
    a.add_argument("--native",type=int,default=2);a.add_argument("--rngseed",type=int,default=839)
    a.add_argument("--selftest",action="store_true")
    x=a.parse_args()
    if x.selftest:selftest()
    else:run(x.s14,x.seed,x.out,x.mask,x.rank,x.greedy,x.native,x.rngseed)
