"""Inject missing global FeMoCo pair-space directions across all orbital groups."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, norm
from quantized_pursuit import read_target, quantize
from teacher_union import global_projection_floor, costs, word_e2
from shared_chart import refit

SHA="2818e9d594265cc896253beb915e19b6785c1fbbc11e756ef4f8b2ebfef10b0d"


def candidate_rotations(base,t,pair,axes,edges,bits):
    # All proposals use the same coefficient budget. Include original
    # directions and bounded turns so projection cannot force a wholesale
    # change unrelated to the retained physical group.
    out=[]
    for jt,vec in enumerate(base):
        a=axes@vec; sign=np.where(a<0.,-1.,1.)
        geo=axes*sign[:,None]
        dot=np.abs(a).clip(0,1)
        perp=geo-dot[:,None]*vec
        nn=np.linalg.norm(perp,axis=1)
        perp/=np.maximum(nn,1.e-16)[:,None]
        angles=np.arccos(dot)
        for z in (.12,.28,.52,1.):
            th=z*angles
            out.append(np.cos(th)[:,None]*vec+np.sin(th)[:,None]*perp)
    cand=np.vstack((base,*out))
    word,dec=quantize(cand,edges,bits)
    return word,dec,pair.feature(dec)


def score_pick(cands,v,basis):
    # Exact incremental squared Frobenius capture of a left sketch
    # when adding its normalized orthogonal ray.
    orth=cands-(cands@basis.T)@basis
    s=np.linalg.norm(orth,axis=1)
    benefit=np.sum((orth@v)**2,axis=1)/np.maximum(s**2,1.e-22)
    benefit[s<1.e-10]=-np.inf
    return orth,s,benefit


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("seed",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--steps",type=int,default=5);p.add_argument("--slots",type=int,default=2)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    assert hashlib.sha256(a.seed.read_bytes()).hexdigest()==SHA
    t,pair,_=read_target(a.s14)
    d=dict(np.load(a.seed,allow_pickle=False));u,w,bits=d["u"],d["w"],int(d["bits"])
    edges=d["tree_edges"];n=pair.n
    r,b,c=w.shape;f=pair.feature(u)
    x=w.transpose(0,2,1)@f;xg=x.reshape(-1,len(t))
    miss=t-xg.T@xg
    # Fit-sensitivity chooses removable rows, identically in all arms.
    ix=np.argsort(np.linalg.norm(w,axis=-1),axis=1)[:,:a.slots]
    mask=np.ones((r,b),bool);mask[np.arange(r)[:,None],ix]=False
    keep=f[mask]
    q=np.linalg.qr(keep.T,mode="reduced")[0]
    ev,v=eigh(t,subset_by_index=(len(t)-100,len(t)-1),check_finite=False)
    _,sig,dirs=np.linalg.svd((q@(q.T@v)-v)*ev,full_matrices=False)
    # SVD above returns directions in selected spectral coordinates.
    y=(v-q@(q.T@v))*ev
    residual_modes=(y@dirs.T[:,:20])/sig[:20]
    gp=[]
    for g in range(r):
        loc=(x[g]@miss).T
        local=loc-q@(q.T@loc)
        d0,v0=eigh(local.T@local,subset_by_index=(c-4,c-1),check_finite=False)
        feature_dirs=np.column_stack(((local@v0)/np.sqrt(np.maximum(d0,1.e-24)),residual_modes[:,:12]))
        bank=[]
        for vec in feature_dirs.T:
            vals,axes=eigh(pair.unpack(vec),check_finite=False)
            keep3=np.argsort(np.abs(vals))[-2:]
            bank.extend(axes[:,keep3].T)
        gp.append(np.asarray(bank))
    result={}
    for mode in ("frozen","global","mixed"):
        basis=q.T.copy()
        uu=u.copy();ww=d["actual"][n:].reshape(r,b,n-1).copy()
        gains=[]
        for g in range(r):
            if mode=="frozen":
                continue
            targetsk=v*ev
            if mode=="mixed":
                targetsk=np.column_stack((targetsk,(x[g]@miss).T*4.))
            cand,dec,fbank=candidate_rotations(u[g,ix[g]],t,pair,gp[g],edges,bits)
            for k,slot in enumerate(ix[g]):
                z,mag,merit=score_pick(fbank,targetsk,basis)
                if k:
                    merit[previous]=-np.inf
                previous=int(np.argmax(merit))
                assert np.isfinite(merit[previous])
                basis=np.vstack((basis,z[previous]/mag[previous]))
                ww[g,slot]=cand[previous];uu[g,slot]=dec[previous]
                gains.append(float(merit[previous]))
        wi,trace=refit(t,pair,uu,w,a.steps)
        aw=np.concatenate((d["actual"][:n],ww.reshape(-1,n-1)))
        e2=word_e2(wi,uu,aw,edges,bits)
        lo=global_projection_floor(t,pair.feature(uu))
        assert abs(e2-trace[-1])<2.e-8
        price=costs(aw,w.shape,bits)[0]
        archive=a.out/(mode+".npz")
        np.savez_compressed(archive,u=uu,w=wi,tree_edges=edges,bits=bits,actual=aw,words=ww)
        result[mode]=dict(E2_exact_Ha=e2,trace=trace,shape=list(w.shape),
            global_projection_floor_Ha=lo,resources=[price],gains=gains,
            words_changed=int(np.sum(np.any(ww!=d["actual"][n:].reshape(r,b,n-1),axis=-1))),
            archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest())
        print(mode,result[mode],flush=True)
    (a.out/"receipt.json").write_text(json.dumps(dict(seed_sha256=SHA,
        s14_sha256=hashlib.sha256(a.s14.read_bytes()).hexdigest(),arms=result),indent=2)+"\n")

if __name__=="__main__":
    main()
