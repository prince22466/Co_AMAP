"""Lossless Givens intermediate-sign gauge for fixed FeMoCo b6 lookup."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from dead_branch_completion import dead_mask
from native_completion import Model, low_rank_completions, linear_completion, pack
from quantized_pursuit import read_target
from unlock_sixth import bill, emit, official


def adjacencies(edges):
    last={}
    for j,(p,c) in enumerate(edges):
        assert c not in last and (p in last or (j==0 and p==0))
        if p in last:
            i, axis=last[p]
            yield i,j,axis
        last[p]=(j,"cos")
        last[c]=(j,"sin")


def gauge(a,i,j,axis,sel):
    old=a[sel,i].copy()
    a[sel,i] = ((32 if axis=="cos" else 0)-old)%64
    a[sel,j] ^= 32


def pack_mask(a):
    mask=np.zeros((len(a)+63)//64*64,dtype=np.uint8)
    mask[:len(a)]=a
    return np.packbits(mask,bitorder="little").copy().view("<u8")


def unpack_mask(a,n):
    return np.unpackbits(np.asarray(a,dtype="<u8").view("u1"),bitorder="little")[:n].astype(bool)


def candidates(t,m,i,j,axis,n,dead,phase,limit):
    N=len(t)
    transform=((32 if axis=="cos" else 0)-t[:,i])%64
    diff=t[:,i]^transform
    live=(diff!=0)&~dead[:,j]
    live[:n]=False
    simple=live & (diff==32)
    result=[]
    added=set()
    def add(mask,kind):
        if not np.any(mask):
            return
        z=pack_mask(mask)
        k=z.tobytes()
        if k not in added:
            result.append((z,kind));added.add(k)
    add(live,"all-active")
    add(simple,"all-simple")
    if phase>=1:
        # Offer entire windows and coherent sign masks within them.
        for h in range((N+63)//64):
            win=(np.arange(N)//64)==h
            add(live&win,"window")
            add(simple&win,"window-simple")
    # Propose exact rank-decreasing addresses targeted separately at the two
    # angle words. Both gauge flips will still be costed together.
    f=pack_mask(live); s=pack_mask(simple)
    for a,mask in ((i,s),(j,f)):
        b,col=divmod(a,m.j)
        col=col*6+5
        for k in (b,b+1):
            if k>=m.k: continue
            d=m.delta(k)
            if i//m.j+1==j//m.j and i%m.j==j%m.j and k==j//m.j:
                continue  # both top planes toggle: this delta cancels for simple moves
            opts=low_rank_completions(d,col,mask,limit)
            lin=linear_completion(d,col,mask)
            if lin is not None and any(lin): opts=[lin]+opts
            for z in opts:
                add(unpack_mask(z,N),"rank-completion" if a==j else "rank-completion-simple")
    return result, diff


def probe(m,a,i,j,axis,mask,diff):
    b1,z1=divmod(i,m.j)
    b2,z2=divmod(j,m.j)
    z1*=6;z2=z2*6+5
    sel=unpack_mask(mask,len(a))
    change=[]
    for q in range(6):
        f=pack_mask(sel & (((diff>>q)&1)!=0))
        if f.any(): change.append((b1,z1+q,f))
    change.append((b2,z2,mask))
    ks=sorted({k for b,_,_ in change for k in (b,b+1) if k<m.k})
    for b,col,v in change: m.x[b,col]^=v
    scores=[m.fee(k) for k in ks]
    gain=sum(m.fees[k] for k in ks)-sum(scores)
    for b,col,v in change: m.x[b,col]^=v
    return gain,ks,change,scores


def selftest():
    e=np.array([[0,1],[0,2],[1,3],[2,4],[0,5],[1,6],[0,7]])
    rng=np.random.default_rng(128920)
    a=rng.integers(0,64,(130,len(e)))
    m=Model(a,np.zeros_like(a,dtype=bool),3)
    for i,j,axis in adjacencies(e):
        sel=rng.random(len(a))>.58;mask=pack_mask(sel)
        trial=a.copy();gauge(trial,i,j,axis,sel)
        np.testing.assert_allclose(reconstruct_u_vectors(a/32,e),reconstruct_u_vectors(trial/32,e),rtol=0,atol=2e-15)
        diff=a[:,i]^(((32 if axis=="cos" else 0)-a[:,i])%64)
        gain,ks,changes,scores=probe(m,a,i,j,axis,mask,diff)
        old=m.words()
        for b,col,v in changes: m.x[b,col]^=v
        np.testing.assert_array_equal(m.words(),trial)
        assert sum(m.fees)-sum(m.fee(k) for k in range(m.k))==gain
        for b,col,v in changes: m.x[b,col]^=v
        np.testing.assert_array_equal(m.words(),old)
    print("PASS intermediate sign identities, packed moves, and batch fee updates.",flush=True)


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
    a=d["actual"].copy(); orig=a.copy();edges=d["tree_edges"];w=d["w"]
    assert int(d["bits"])==6
    n=len(edges)+1
    _,pair,edges0=read_target(x.s14)
    np.testing.assert_array_equal(edges,edges0)
    dead=dead_mask(a,edges,6)
    m=Model(a,dead,x.j)
    eqs=list(adjacencies(edges))
    live=[(i,j,axis) for i,j,axis in eqs if np.any(~dead[n:,j])]
    card=bill(a,w.shape,(x.j,))[0]
    overhead=card["angle_T_pass"]-sum(m.fees)
    trace=[]; visits=[]
    for rnd in range(x.rounds):
        found=offers=0
        for i,j,axis in (live if rnd%2==0 else live[::-1]):
            props,diff=candidates(a,m,i,j,axis,n,dead,rnd,x.offers)
            offers+=len(props)
            best=None
            for mask,kind in props:
                gains=probe(m,a,i,j,axis,mask,diff)
                if gains[0]>0 and (best is None or gains[0]>best[0][0]):
                    best=(gains,mask,kind)
            if best is None:continue
            (gain,ks,change,fees),mask,kind=best
            sel=unpack_mask(mask,len(a)); assert not sel[:n].any()
            for b,col,v in change:m.x[b,col]^=v
            for k,fee in zip(ks,fees,strict=True):m.fees[k]=fee
            gauge(a,i,j,axis,sel)
            np.testing.assert_array_equal(a,m.words())
            found+=1
            visits.append(dict(sweep=rnd+1,source=i,destination=j,axis=axis,kind=kind,
                rows=int(np.count_nonzero(sel)),Toffoli_gain=int(gain)))
        result=dict(sweep=rnd+1,offers=offers,accepted=found,angle_T_pass=int(sum(m.fees)+overhead))
        print(result,flush=True)
        trace.append(result)
        if found==0 and rnd>0:break
    old_u=reconstruct_u_vectors(orig/32,edges)
    new_u=reconstruct_u_vectors(a/32,edges)
    np.testing.assert_array_equal(a[:n],orig[:n])
    np.testing.assert_array_equal(dead,dead_mask(a,edges,6))
    np.testing.assert_allclose(old_u,new_u,rtol=0,atol=3e-15)
    e0,_=official(orig,w,pair,edges,w.shape[1]);e1,u=official(a,w,pair,edges,w.shape[1])
    np.testing.assert_allclose(e0,e1,rtol=0,atol=1e-12)
    final=bill(a,w.shape,(x.j,))[0]
    assert final["angle_T_pass"]==sum(m.fees)+overhead
    stats=emit(a,final,x.out/"exact",x.check)
    out=x.out/"diagnostic.npz"
    np.savez_compressed(out,**{**d,"actual":a,"u":u,"words":a[n:].reshape(d["words"].shape)})
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    d=dict(input_sha256=sha(x.archive),output_sha256=sha(out),source_sha256=sha(x.s14),scope="Fixed FeMoCo diagnostic, not official score",
           shape=list(w.shape),one_body_and_weights_unchanged=True,source_E2_Ha=e0,result_E2_Ha=e1,
           max_decoded_amplitude_delta=float(np.max(abs(old_u-new_u))),
           changed_angle_words=int(np.count_nonzero(a^orig)),source_card=card,result_card=final,
           trace=trace,accepted=visits,fully_observed_batch_counts=stats,dirty_lookup="PASS" if x.check else "not run")
    (x.out/"receipt.json").write_text(json.dumps(d,indent=2)+"\n")
    print("Final exact",e0,e1,card["angle_T_pass"],final["angle_T_pass"],flush=True)

if __name__=="__main__":main()
