"""Lossless projective-sign completion for fixed FeMoCo b6 ANGLE lookups."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from dead_branch_completion import dead_mask
from native_completion import Model, pack
from unlock_sixth import bill, emit, official
from quantized_pursuit import read_target


def sign_slots(words, edges, bits):
    """Eligible edge input carries exactly all amplitude before splitting."""
    n=words.shape[0]
    live=np.zeros((n,len(edges)+1),dtype=bool)
    live[:,0]=True
    count=np.ones(n,dtype=np.int64)
    slots=np.zeros_like(words,dtype=bool)
    visited={0}
    half=1<<(bits-1)
    for k,(p,c) in enumerate(edges):
        assert p in visited and c not in visited
        before=live[:,p].copy()
        slots[:,k]=before&(count==1)
        res=words[:,k]%half
        lp=before&(res!=half//2)
        lc=before&(res!=0)
        live[:,p]=lp
        live[:,c]=lc
        count+=lp.astype(np.int64)+lc.astype(np.int64)-before.astype(np.int64)
        visited.add(c)
    return slots


def verify_projective(a,b,edges,n):
    np.testing.assert_array_equal(a[:n],b[:n])
    u=reconstruct_u_vectors(a/32,edges)
    v=reconstruct_u_vectors(b/32,edges)
    s=np.where(np.sum(u*v,axis=1)<0,-1.,1.)
    np.testing.assert_allclose(u,v*s[:,None],rtol=0,atol=3e-15)
    return s,float(np.max(abs(u-v*s[:,None])))


def selftest():
    e=np.array([[0,1],[0,2],[1,3],[2,4],[0,5],[1,6],[0,7]])
    rng=np.random.default_rng(128920)
    a=rng.choice(np.array([0,8,16,24,32,40,48,56]),(130,len(e)))
    m=sign_slots(a,e,6)
    b=a^(32*(m&(rng.random(a.shape)>.58)))
    s,delta=verify_projective(a,b,e,0)
    assert np.any(s<0) and delta<3e-15
    counts=(abs(reconstruct_u_vectors(a/32,e))>1.e-10).sum(axis=1)
    assert np.any(m.sum(axis=1)>1) and np.any(counts>1)
    np.testing.assert_array_equal(m,sign_slots(b,e,6))
    print("PASS exact projective gauge via multiple active one-parent phases.",flush=True)


def make(a, dead, slots, j):
    m=Model(a,dead,j)
    ss=np.pad(slots,((0,0),(0,m.k*j-a.shape[1]))).reshape(m.n,m.k,j)
    active=np.zeros((m.n,m.k,j,6),dtype=bool)
    active[...,5]=ss
    m.f |= pack(active.reshape(m.n,m.k,6*j))
    return m


def optimize(a,dead,slots,j,out_rounds,limit,mode):
    if mode=="dormant": slots=np.zeros_like(slots)
    arms=dict(native=a.copy())
    if mode=="projective":
        arms["phase-clear"]=a.copy(); arms["phase-clear"][slots]&=31
        arms["phase-set"]=a.copy(); arms["phase-set"][slots]|=32
    opts=[]
    for name,start in arms.items():
        m=make(start,dead,slots,j)
        opts.append((sum(m.fees),name,m))
    nscore,name,m=min(opts,key=lambda x:(x[0],x[1]))
    trace=[]; visits=[]
    walk=[(k,i) for k in range(m.k) for i in range(j*6)]
    for rnd in range(out_rounds):
        ok=linear=0
        for k,ix in (walk if rnd%2==0 else walk[::-1]):
            changed,lin=m.step(k,ix,limit)
            ok+=changed;linear+=lin
        status=dict(sweep=rnd+1,accepted=ok,linear_opportunities=linear,mixed=int(sum(m.fees)))
        trace.append(status); print(mode,status,flush=True)
        if ok==0:break
    final=m.words()
    changed=a^final
    assert np.all((changed==0)|dead|((changed==32)&slots))
    return final,dict(trace=trace,initializers={z:int(f) for f,z,_ in opts},start=name,
        active_sign_word_changes=int(np.count_nonzero((changed!=0)&~dead)),
        dormant_word_changes=int(np.count_nonzero((changed!=0)&dead)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path,nargs="?");p.add_argument("s14",type=Path,nargs="?")
    p.add_argument("out",type=Path,nargs="?");p.add_argument("--rounds",type=int,default=5)
    p.add_argument("--offers",type=int,default=4);p.add_argument("--j",type=int,default=8)
    p.add_argument("--selftest",action="store_true"); p.add_argument("--check",action="store_true")
    x=p.parse_args()
    if x.selftest:selftest();return
    x.out.mkdir()
    with np.load(x.archive,allow_pickle=False) as dat:d=dict(dat)
    a=d["actual"];edges=d["tree_edges"];w=d["w"]
    assert int(d["bits"])==6
    n=len(edges)+1
    _,pair,edges0=read_target(x.s14)
    np.testing.assert_array_equal(edges,edges0)
    dead=dead_mask(a,edges,6)
    slots=sign_slots(a,edges,6)
    dead[:n]=False;slots[:n]=False
    card=bill(a,w.shape,(x.j,))[0]
    e0,_=official(a,w,pair,edges,w.shape[1])
    arms={}
    sig=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    for mode in ("dormant","projective"):
        final,stats=optimize(a,dead,slots,x.j,x.rounds,x.offers,mode)
        sign,delta=verify_projective(a,final,edges,n)
        new_e,u=official(final,w,pair,edges,w.shape[1])
        np.testing.assert_allclose(new_e,e0,rtol=0,atol=2e-13)
        r=bill(final,w.shape,(x.j,))[0]
        if mode=="projective":
            batches=emit(final,r,x.out/"exact",x.check)
            path=x.out/"diagnostic.npz"
            np.savez_compressed(path,**{**d,"u":u,"actual":final,"words":final[n:].reshape(d["words"].shape)})
            stats.update(dirty_lookup="PASS" if x.check else "not run",output_sha256=sig(path),observed_batches=batches)
        stats.update(E2_Ha=new_e,card=r,sign_reversed_rows=int(np.count_nonzero(sign<0)),
                     max_phase_aligned_amplitude_error=delta)
        arms[mode]=stats
        print(mode,r["angle_T_pass"],new_e,int(np.count_nonzero(sign<0)),flush=True)
    (x.out/"receipt.json").write_text(json.dumps(dict(input_sha256=sig(x.archive),source_sha256=sig(x.s14),
        scope="Fixed FeMoCo b6 E2 and exact lookup only, not a full submission score",
        shape=list(w.shape),base_E2_Ha=e0,base_card=card,live_sign_slots=int(slots.sum()),
        dormant_slots=int(dead.sum()),body_locked=n,arms=arms),indent=2)+"\n")

if __name__=="__main__":main()
