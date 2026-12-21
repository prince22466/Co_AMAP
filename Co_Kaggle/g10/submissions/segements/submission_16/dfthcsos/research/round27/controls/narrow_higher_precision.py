"""Reshape the FeMoCo medium seed into a low-Q b8 narrow-group stack."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, norm
from quantized_pursuit import read_target, quantize
from teacher_union import global_projection_floor, costs, word_e2
from shared_chart import refit

SHA="e708f2a3943502ae26e557e5cde82174653ed8ceae86187babe0354a6ca7ba87"

def localize(w,steps=14):
    a=w / np.maximum(np.linalg.norm(w,axis=0),.02)[None,:]
    # The criterion is measured in normalized weight coordinates; the
    # found orthogonal transform acts on the original physical channel.
    Q=np.eye(a.shape[1])
    for _ in range(steps):
        z=a@Q
        colfoot=np.sum(z*z,axis=0)/len(z)
        x,y,v=np.linalg.svd(a.T@(z**3-z*colfoot),full_matrices=False)
        new=x@v
        Q=new
    np.testing.assert_allclose(Q.T@Q,np.eye(Q.shape[1]),atol=2.e-12)
    return Q

def grouped(c,cap=4):
    affinity=np.abs(c).T@np.abs(c)
    norms=np.maximum(np.linalg.norm(c,axis=0),1e-14)
    affinity/=np.outer(norms,norms)
    avail=list(np.argsort(-norms))
    out=[]
    while avail:
        z=[avail.pop(0)]
        while len(z)<cap:
            k=int(np.argmax(affinity[np.ix_(z,avail)].sum(axis=0)))
            z.append(avail.pop(k))
        out.append(z)
    return out

def select(F,T,width):
    bank=F.copy();selected=[];basis=[]
    for _ in range(width):
        norm2=np.sum(bank**2,axis=1)
        gain=np.sum((bank@T.T)**2,axis=1)/np.maximum(norm2,1.e-24)
        gain[norm2<1.e-12]=-np.inf
        idx=int(np.argmax(gain))
        assert np.isfinite(gain[idx])
        q=bank[idx]/np.sqrt(norm2[idx])
        if basis:
            p=np.asarray(basis);q-=p.T@(p@q);q/=norm(q)
        selected.append(idx);basis.append(q);bank-=np.outer(bank@q,q)
    return np.sort(selected)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("archive",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--steps",type=int,default=3);p.add_argument("--B",type=int,default=14)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    assert hashlib.sha256(a.archive.read_bytes()).hexdigest()==SHA
    t,pair,_=read_target(a.s14)
    d=dict(np.load(a.archive,allow_pickle=False));u,w,bits=d["u"],d["w"],int(d["bits"])
    edges=d["tree_edges"];n=pair.n
    r,b,c=w.shape;nd=len(t)
    f=pair.feature(u);old=w.transpose(0,2,1)@f
    ev,V=np.linalg.eigh(old@old.transpose(0,2,1))
    take=V[:,:,-16:]
    base_w=w@take
    channels=base_w.transpose(0,2,1)@f
    z=channels.reshape(r*16,-1)
    trunc=float(norm(t-z.T@z))
    nw=8; B=a.B
    one=d["actual"][:n]<<(nw-bits)
    results={}
    for mode in ("plain","localized","localized-plus"):
        rows=[];co=[];word=[];alloc=[]
        for g in range(r):
            cw=base_w[g]
            if mode!="plain":
                dQ=localize(cw)
                cw=cw@dQ
            xs=cw.T@f[g]
            np.testing.assert_allclose(xs.T@xs,channels[g].T@channels[g],rtol=0.,atol=1.e-12)
            lists=grouped(cw) if mode!="plain" else np.arange(16).reshape(4,4).tolist()
            for group in lists:
                us=u[g]
                target=xs[group]
                if mode=="localized-plus":
                    extra=[]
                    for v in target:
                        vals,e=eigh(pair.unpack(v),check_finite=False)
                        extra.extend(e[:,np.argsort(np.abs(vals))[-4:]].T)
                    us=np.vstack((us,extra))
                aw,uv=quantize(us,edges,nw)
                ff=pair.feature(uv)
                select_ids=select(ff,target,B)
                fitted=np.linalg.lstsq(ff[select_ids].T,target.T,rcond=2.e-11)[0]
                rows.append(uv[select_ids]);co.append(fitted);word.append(aw[select_ids])
                alloc.append(int(np.sum(select_ids>=b)))
        ur=np.asarray(rows);wr=np.asarray(co);words=np.asarray(word)
        fitted,trace=refit(t,pair,ur,wr,a.steps)
        aw=np.concatenate((one,words.reshape(-1,n-1)))
        se=word_e2(fitted,ur,aw,edges,nw);assert abs(se-trace[-1])<2.e-8
        lo=global_projection_floor(t,pair.feature(ur))
        cards=costs(aw,fitted.shape,nw)
        px=cards[0]
        dest=a.out/f"{mode}.npz"
        np.savez_compressed(dest,u=ur,w=fitted,tree_edges=edges,bits=nw,actual=aw,words=words)
        results[mode]=dict(E2_exact_Ha=se,trace=trace,shape=list(fitted.shape),new_physical_ray_counts=alloc,
            global_projection_floor_Ha=lo,resources=[px],archive_sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
        (a.out/"receipt.json").write_text(json.dumps(dict(seed_sha256=SHA,
            target_sha256=hashlib.sha256(a.s14.read_bytes()).hexdigest(),arms=results,
            old_group_spectral_rank_16_E2_Ha=trunc),indent=2)+"\n")
        print(mode,se,lo,np.sum(alloc),px,flush=True)

if __name__=="__main__":
    main()
