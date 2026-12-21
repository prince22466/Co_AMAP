"""Lossless within-group address swaps for the fixed FeMoCo R22 dispatch."""
import argparse
import json
from pathlib import Path
import numpy as np
from quantized_pursuit import read_target
from unlock_sixth import bill, emit, official, sha

POP=np.array([v.bit_count() for v in range(64)])

def quotient_votes(a):
    rows=len(a)
    pad=(64-rows%64)%64
    v=np.pad(a,((0,pad),(0,0))).reshape(-1,64,a.shape[1])
    q=v^v[:,:1]
    out=[]
    for low in range(64):
        ff=q[:,low].reshape(-1)
        out.append(np.bincount(np.tile(np.arange(a.shape[1]),len(v))*64+ff,
                               minlength=a.shape[1]*64).reshape(-1,64))
    return np.einsum("lwv,uv->lwu",np.asarray(out),POP[np.arange(64)[:,None]^np.arange(64)])


def suggestions(a,first,r,b):
    v=quotient_votes(a)
    ans=[]
    for g in range(r):
        start=first+g*b
        ix=np.arange(start,start+b)
        ix=ix[ix%64!=0]  # low-zero edits affect all votes and are not scored by this proxy
        ref=a[ix//64*64]
        lhs=v[ix[:,None]%64,np.arange(a.shape[1]),a[ix]^ref].sum(axis=1)
        costs=v[ix[:,None,None]%64,np.arange(a.shape[1]),a[ix][None,:,:]^ref[:,None,:]].sum(axis=-1)
        delta=lhs[:,None]+lhs[None,:]-costs-costs.T
        for i,j in zip(*np.triu_indices(len(ix),1)):
            if delta[i,j]>0:ans.append((int(delta[i,j]),int(ix[i]),int(ix[j])))
    return sorted(ans,reverse=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for x in ("s14","seed","out"):p.add_argument(x,type=Path)
    p.add_argument("--rounds",type=int,default=5)
    p.add_argument("--offers",type=int,default=54)
    a=p.parse_args()
    t,pair,edges=read_target(a.s14)
    with np.load(a.seed,allow_pickle=False) as d: data=dict(d)
    source=data["actual"].copy(); arr=source.copy(); w0=data["w"].copy(); w=w0.copy()
    r,b,c=w.shape; n=pair.n
    assert int(data["bits"])==6
    evaluate=lambda v:bill(v,w.shape,js=(8,))[0]
    start=evaluate(arr); card=start
    touches=np.arange(r*b).reshape(r,b)
    rng=np.random.default_rng(22172)
    trace=[]
    banned=set()
    for _ in range(a.rounds):
        guided=[v[1:] for v in suggestions(arr,n,r,b) if v[1:] not in banned][:a.offers]
        random=[]
        for _ in range(12):
            g=int(rng.integers(r))
            i,j=sorted(rng.choice(b,2,replace=False))
            random.append((n+g*b+int(i),n+g*b+int(j)))
        best=None
        for i,j in (guided+random):
            if (i,j) in banned:continue
            u=arr.copy();u[[i,j]]=u[[j,i]]
            d=evaluate(u)
            if d["angle_T_pass"]<(card if best is None else best[0])["angle_T_pass"]:
                best=(d,i,j,u)
            banned.add((i,j))
        if best is None:break
        card,i,j,arr=best
        g=(i-n)//b; ii,jj=(i-n)%b,(j-n)%b
        assert g==(j-n)//b
        w[g,[ii,jj]]=w[g,[jj,ii]]
        touches[g,[ii,jj]]=touches[g,[jj,ii]]
        banned.clear()
        trace.append(dict(group=g,slots=[ii,jj],angle_T_pass=card["angle_T_pass"]))
        print(trace[-1],flush=True)
    prior,u0=official(source,w0,pair,edges,b); final,u=official(arr,w,pair,edges,b)
    np.testing.assert_array_equal(source[:n],arr[:n])
    np.testing.assert_allclose(u.reshape(-1,n),u0.reshape(-1,n)[touches.ravel()],rtol=0.,atol=2e-14)
    # This permutation changes both values and corresponding W entries; the
    # mathematical molecular sum is unchanged, order may affect float roundoff.
    np.testing.assert_allclose(final,prior,rtol=0.,atol=2e-10)
    a.out.mkdir(parents=True,exist_ok=True)
    stats=emit(arr,card,a.out/"exact",True) if trace else None
    archive=a.out/"candidate.npz"
    np.savez_compressed(archive,**{**data,"actual":arr,"w":w,"u":u,"words":arr[n:].reshape(r,b,-1)})
    rec=dict(seed_sha256=sha(a.seed),s14_sha256=sha(a.s14),archive_sha256=sha(archive),
             E2_before_Ha=prior,E2_after_Ha=final,before=start,after=card,
             guided_offer_limit=a.offers,round_limit=a.rounds,trace=trace,emitted_stats=stats)
    (a.out/"receipt.json").write_text(json.dumps(rec,indent=2)+"\n")
    print(rec,flush=True)

if __name__=="__main__":
    main()
