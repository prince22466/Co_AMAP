"""Reallocate FeMoCo group capacity by splitting the most deficient teachers."""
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

def select(B,F,teacher):
    """Greedy packed QR pivot for capturing this teacher channel bundle."""
    bank=F.copy(); keep=[]; basis=[]
    for _ in range(B):
        sq=np.sum(bank**2,axis=1)
        val=np.sum((bank@teacher.T)**2,axis=1)/np.maximum(sq,1.e-24)
        val[sq<1.e-12]=-np.inf
        pick=int(np.argmax(val))
        assert np.isfinite(val[pick])
        q=bank[pick]/np.sqrt(sq[pick])
        if basis:
            u=np.asarray(basis);q-=u.T@(u@q);q/=norm(q)
        bank-=np.outer(bank@q,q)
        basis.append(q);keep.append(pick)
    return np.asarray(keep)


def design(t,pair,u,w,tree,bits,split,mode,width=56,add=3):
    R,B,C=w.shape
    f=pair.feature(u); pp=w.transpose(0,2,1)@f
    xx=pp.reshape(-1,len(t)); residual=t-xx.T@xx
    candidates=[]
    for g,p0 in enumerate(pp):
        _,s,V=np.linalg.svd(p0,full_matrices=False)
        split_g=g in split
        if split_g:
            # SVD separates the teacher PSD block exactly. Assignment by parity
            # shares the weak and dominant directions between halves.
            halves=(np.arange(0,C,2),np.arange(1,C,2))
            teachers=[V[part]*s[part,None] for part in halves]
        else:
            teachers=[p0]
        for teacher in teachers:
            if split_g:
                directions=[]
                if mode=="adaptive":
                    # Correlated cross-area miss. Project the teacher residual
                    # action through its physical channels, then find new rays.
                    rr=teacher@residual
                else:
                    rr=teacher
                _,ss,v0=np.linalg.svd(rr,full_matrices=False)
                for vec in v0[:min(8,len(v0))]:
                    a,b=eigh(pair.unpack(vec),check_finite=False)
                    for k in np.argsort(np.abs(a))[-add:]:
                        directions.append(b[:,k])
                pool=np.vstack((u[g],directions))
                # In each half, at least a few innovative directions clamped
                # by exact teacher QR pivots may enter; no identity padding.
            else:
                pool=u[g]
            word,dec=quantize(pool,tree,bits)
            F=pair.feature(dec)
            if mode=="adaptive" and split_g:
                wanted=np.concatenate((teacher,.12*rr),axis=0)
            else:
                wanted=teacher
            ix=np.sort(select(width,F,wanted))
            picked=F[ix]; coeff=np.linalg.lstsq(picked.T,teacher.T,rcond=2.e-10)[0]
            pad=np.zeros((width,C));pad[:,:coeff.shape[1]]=coeff
            candidates.append((word[ix],dec[ix],pad,int(g),int(np.sum(ix>=B))))
    words,uv,wv,origin,novel=zip(*candidates)
    return np.asarray(words),np.asarray(uv),np.asarray(wv),origin,novel


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("seed",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--steps",type=int,default=5)
    a=p.parse_args();a.out.mkdir(exist_ok=False,parents=True)
    assert hashlib.sha256(a.seed.read_bytes()).hexdigest()==SHA
    t,pair,edges=read_target(a.s14)
    d=dict(np.load(a.seed,allow_pickle=False));u,w,bits=d["u"],d["w"],int(d["bits"])
    edges=d["tree_edges"]; n=pair.n
    x=w.transpose(0,2,1)@pair.feature(u)
    xx=x.reshape(-1,len(t)); residual=t-xx.T@xx
    strength=[]
    for p0 in x:
        _,s,v=np.linalg.svd(p0,full_matrices=False)
        strength.append(float(norm((v[:12]@residual))))
    top=np.argsort(strength)[-2:].tolist()
    ordered=np.random.default_rng(20261221).choice(len(u),2,replace=False).tolist()
    result={}
    for label,groups,mode in [("adaptive",top,"adaptive"),("spectral",top,"spectral"),("seeded",ordered,"adaptive")]:
        words,uv,wv,origin,novel=design(t,pair,u,w,edges,bits,groups,mode)
        wc,trace=refit(t,pair,uv,wv,a.steps)
        aw=np.concatenate((d["actual"][:n],words.reshape(-1,n-1)))
        e2=word_e2(wc,uv,aw,edges,bits)
        assert abs(e2-trace[-1])<2.e-8
        lo=global_projection_floor(t,pair.feature(uv))
        resources=costs(aw,wc.shape,bits)[0]
        archive=a.out/(label+".npz")
        np.savez_compressed(archive,u=uv,w=wc,tree_edges=edges,bits=bits,actual=aw,words=words)
        result[label]=dict(E2_exact_Ha=e2,trace=trace,shape=list(wc.shape),split=groups,mode=mode,
            origin=origin,novel=novel,rank_blind_floor_Ha=lo,resources=[resources],
            archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest())
        print(label,result[label],flush=True)
    (a.out/"receipt.json").write_text(json.dumps(dict(seed_sha256=SHA,
        s14_sha256=hashlib.sha256(a.s14.read_bytes()).hexdigest(),arms=result),indent=2)+"\n")

if __name__=="__main__":
    main()
