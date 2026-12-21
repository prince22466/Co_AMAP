"""Fresh compact FeMoCo from exact b6 low-address charts and high-window offsets."""
import argparse, json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, qr
from quantized_pursuit import read_target, quantize
from unlock_sixth import bill, orbit, official, emit, sha
from spectral_frames import chart_fit
from group_witness import witness


def pool_from_modes(target,pair,k):
    val,z=eigh(target,subset_by_index=(len(target)-k,len(target)-1),check_finite=False)
    val,z=val[::-1],z[:,::-1]
    m=pair.unpack(z.T)
    lam,v=np.linalg.eigh(m)
    inds=np.argsort(np.abs(lam),axis=1)[:,-4:][:,::-1]
    u=v[np.arange(k)[:,None],:,inds]
    assert u.shape==(k,4,pair.n)
    # Normalize physical gauge deterministically: major component nonnegative.
    s=u[np.arange(k)[:,None],np.arange(4)[None,:],np.argmax(np.abs(u),axis=-1)]
    u*=np.sign(s)[:,:,None]
    return val,z,u


def template_words(u,edges,banks):
    # Interleave the leading packed modes and their first or second atom.
    order=np.transpose(u,(1,0,2)).reshape(-1,u.shape[-1])
    q,_=quantize(order,edges,6)
    return np.stack([q[(np.arange(64) + 32*j)%len(q)] for j in range(banks)])


def apply_words(one,template,offsets,length):
    addr=np.arange(len(one),length)
    hi,lo=np.divmod(addr,64)
    words=template[hi%len(template),lo] ^ offsets[hi]
    return np.concatenate([one,words])


def high_pool(u,edges):
    q,_=quantize(u.reshape(-1,u.shape[-1]),edges,6)
    # Three exact address offsets per data-derived atom. The first is a full
    # native word, the others keep/attenuate only its small splitting angles.
    folded=(q+32)%64-32
    attenuated=np.rint(folded/2).astype(np.int64)%64
    quarter=np.rint(folded/4).astype(np.int64)%64
    return np.unique(np.concatenate([np.zeros_like(q[:1]),q,attenuated,quarter]),axis=0)


def projections(pair,edges,low,offs,z):
    # Orthonormal QR of the candidate's quadratic features. Thin pivotless QR
    # could retain padded directions for exact duplicates; SVD after projecting
    # the small Gram gives the numerical support instead.
    scores=[]
    shell=low[None,:,:] ^ offs[:,None,:]
    nf=len(low)
    for i in range(0,len(offs),16):
        w=shell[i:i+16]
        f=pair.feature(orbit(w.reshape(-1,w.shape[-1]), edges)).reshape(len(w),nf,-1)
        gram=f@np.swapaxes(f,1,2)
        l,v=np.linalg.eigh(gram)
        keep=l>np.maximum(l[:,-1:]*1e-10,1e-13)
        mask=np.zeros_like(l);np.divide(1.,l,out=mask,where=keep)
        proj=np.swapaxes(v,1,2)@(f@z)
        scores.append((mask[:,:,None]*proj**2).sum(axis=1))
    return np.vstack(scores)


def choose(one,template,pool,length,edges,pair,val,z,method,seed):
    hcount=(length+63)//64
    offsets=np.zeros((hcount,len(edges)),dtype=np.int64)
    ids=np.full(hcount,-1,dtype=np.int64)
    cache={}
    coverage=np.zeros_like(val)
    rows=[]
    rng=np.random.default_rng(seed)
    locked=set()
    for high in range(len(one)//64,hcount):
        lo=max(0,len(one)-high*64);hi=min(64,length-high*64)
        bank=high%len(template)
        key=(bank,lo,hi)
        if key not in cache:
            cache[key]=projections(pair,edges,template[bank,lo:hi],pool,z)
        project=cache[key]
        weight=np.maximum(val,1e-8)**0.65/(1+coverage)**1.5
        gain=project@weight
        gain[list(locked)]=-np.inf
        index=(int(np.argmax(gain)) if method=="guided" else
               int(rng.choice(np.flatnonzero(np.isfinite(gain)))))
        offsets[high]=pool[index]
        coverage+=project[index]
        ids[high]=index
        locked.add(index)
        rows.append(dict(high=high,bank=bank,live=hi-lo,pool_id=index,gain=float(gain[index])))
    return offsets,ids,rows


def verify_separability(actual,one,template,offs):
    assert np.array_equal(actual[:len(one)],one)
    for hi in range((len(actual)+63)//64):
        lo=max(len(one),64*hi)
        end=min(len(actual),64*(hi+1))
        if lo>=end: continue
        physical=actual[lo:end] ^ template[hi%len(template),lo-64*hi:end-64*hi]
        np.testing.assert_array_equal(physical,np.broadcast_to(offs[hi],physical.shape))


def screen(t,f,ss):
    # Single group-blind lower bound is an independent early screen; we
    # compute the stronger group-cone screen on guider candidates.
    q=qr(f.reshape(-1,f.shape[-1]).T,mode="economic",pivoting=True,check_finite=False)[0]
    h=q.T@t@q
    a=float(np.sqrt(max(0.,np.vdot(t,t)-np.vdot(h,h))))
    if ss:
        w=witness(t,f,ss)
        return a,w["best"]["psd_floor_Ha"],w["best"]["sweep"]
    return a,None,None


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("onebody",type=Path);p.add_argument("output",type=Path)
    p.add_argument("--banks",type=int,nargs="+",default=[1,2,4])
    p.add_argument("--shape",type=int,nargs=3,default=[20,31,15])
    p.add_argument("--samples",type=int,default=128)
    p.add_argument("--modes",type=int,default=64)
    p.add_argument("--seed",type=int,default=715248)
    p.add_argument("--sweeps",type=int,default=5)
    p.add_argument("--witness",type=int,default=8)
    p.add_argument("--emit",action="store_true")
    a=p.parse_args()
    t,pair,edges=read_target(a.s14)
    a.output.mkdir(parents=True,exist_ok=True)
    with np.load(a.onebody,allow_pickle=False) as d:
        assert int(d["bits"])==6 and np.array_equal(d["tree_edges"],edges)
        one=d["actual"][:pair.n]
    r,b,c=a.shape
    length=len(one)+r*b
    val,z,u=pool_from_modes(t,pair,a.modes)
    raw=high_pool(u,edges)
    rng=np.random.default_rng(a.seed)
    pool=raw[np.r_[0,np.sort(rng.choice(np.arange(1,len(raw)),size=min(a.samples-1,len(raw)-1),replace=False))]]
    bases=template_words(u,edges,max(a.banks))
    receipts=dict(s14_sha256=sha(a.s14),onebody_archive_sha256=sha(a.onebody),shape=a.shape,
                  samples=len(pool),raw_samples=len(raw),modes=a.modes,seed=a.seed,sweeps=a.sweeps,
                  witness_sweeps=a.witness,trials=[])
    for banks in a.banks:
      for method in ("guided","random"):
        name=f"{method}-bank{banks}"
        template=bases[:banks]
        offs,ids,choices=choose(one,template,pool,length,edges,pair,val,z,method,a.seed+10)
        actual=apply_words(one,template,offs,length)
        verify_separability(actual,one,template,offs)
        cards=bill(actual,(r,b,c))
        decoded=orbit(actual[pair.n:],edges).reshape(r,b,pair.n)
        f=pair.feature(decoded)
        floor, cone, sw=screen(t,f,a.witness if method=="guided" else 0)
        coeff,trace,x=chart_fit(t,f,c,a.sweeps)
        e,u0=official(actual,coeff,pair,edges,b)
        np.testing.assert_allclose(e,trace[-1],atol=2e-8,rtol=0.)
        np.testing.assert_allclose(u0,decoded,atol=2e-14,rtol=0.)
        assert max(floor,cone or 0.)<=e+2e-8
        nameout=a.output/f"{name}.npz"
        np.savez_compressed(nameout,bits=6,actual=actual,u=u0,w=coeff,tree_edges=edges,
                            words=actual[pair.n:].reshape(r,b,-1),template=template,high_offset=offs)
        opt=min(cards,key=lambda x:x["proxy_lambda52"])
        circuit=(emit(actual,opt,a.output/f"{name}-exact",True) if a.emit and
                 method=="guided" and opt["required_lambda_max"]>=52 else None)
        row=dict(tag=name,official_word_E2_Ha=e,matched_sweep_E2_Ha=trace,
                 group_blind_bound_Ha=floor,group_PSD_bound_Ha=cone,best_witness_sweep=sw,
                 archive_sha256=sha(nameout),resources=cards,assembled_rank=int(np.linalg.matrix_rank(x,tol=1e-8)),
                 distinct_words=len(np.unique(actual[pair.n:],axis=0)),choices=choices,
                 emitted_exact_batches=circuit)
        receipts["trials"].append(row)
        (a.output/"receipt.json").write_text(json.dumps(receipts,indent=2)+"\n")
        print(name,e,floor,cone,[(k["J"],k["angle_T_pass"],k["proxy_lambda52"]) for k in cards],
              row["assembled_rank"],flush=True)

if __name__=="__main__":
    main()
