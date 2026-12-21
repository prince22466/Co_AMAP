"""One learned FeMoCo ray per retained group, measured against equal capacity."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, qr, svd, norm
from quantized_pursuit import read_target, quantize, fit_block
from teacher_union import global_projection_floor, word_e2
from union_retract import merit

def propose(pair,q,res,teacher):
    # Leading modes of interaction between this retained orbital span and
    # what the molecular tensor asks it to explain outside that local span.
    z=res@q
    z-=q@(q.T@z)
    A,s,B=svd(z,full_matrices=False,check_finite=False)
    pool=[]
    for p in (A[:,:6].T,np.asarray(teacher)[:4]):
        for v in p:
            ev,u=eigh(pair.unpack(v),check_finite=False)
            pool.extend(u[:,np.argsort(np.abs(ev))[-4:]].T)
    return np.asarray(pool)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("seed",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--seed-sha",required=True);p.add_argument("--rounds",type=int,default=3)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    assert digest(a.seed)==a.seed_sha
    t,pair,_=read_target(a.s14)
    d=dict(np.load(a.seed,allow_pickle=False));u0,w0,bits=d["u"],d["w"],int(d["bits"])
    edges=d["tree_edges"];n=pair.n
    r,b,c=w0.shape;nn=len(t)
    f0=pair.feature(u0)
    x0=w0.transpose(0,2,1)@f0;X=x0.reshape(-1,nn)
    E0=t-X.T@X
    words0=d["actual"][n:].reshape(r,b,n-1)
    results={}
    for mode in ("clone","trained"):
        u=np.concatenate((u0,u0[:,:1]),axis=1)
        w=np.pad(w0,((0,0),(0,1),(0,0)))
        words=np.concatenate((words0,words0[:,:1]),axis=1)
        f=pair.feature(u);x=x0.copy();e=E0.copy()
        changed=0;cand_n=0
        order=np.argsort([-norm(v@E0) for v in x0]).tolist()
        tr=[float(norm(e))]
        for g in order:
            e+=x[g].T@x[g]
            q=qr(f0[g].T,mode="economic",check_finite=False)[0]
            options=[(words[g,-1],u[g,-1],f[g,-1])]
            if mode=="trained":
                ray=propose(pair,q,E0,x[g])
                aw,uv=quantize(ray,edges,bits)
                ff=pair.feature(uv)
                delta=ff-(ff@q)@q.T
                rs=np.maximum(np.sum(delta**2,axis=1),1.e-24)
                zz=delta@e
                pr=2*np.sum((zz@q)**2,axis=1)/rs+(np.sum(zz*delta,axis=1)/rs).clip(0)**2
                for m in np.argsort(pr)[-8:]:
                    options.append((aw[m],uv[m],ff[m]))
            best=merit(x[g],e); win=0;update=None
            for i,(aw,uv,ff) in enumerate(options):
                ft=f[g].copy();ft[-1]=ff
                val,wt,xt=fit_block(e,ft,c)
                cand_n+=1
                if val>best+1.e-12:
                    win=i;best=val;update=(wt,xt,ft)
            if update is not None:
                wt,xt,ft=update
                a0,u1,_=options[win];words[g,-1]=a0;u[g,-1]=u1;f[g]=ft
                w[g]=wt;x[g].fill(0.);x[g,:len(xt)]=xt
                changed+=int(win!=0)
            e-=x[g].T@x[g]
        tr.append(float(norm(e)))
        for k in range(a.rounds):
            for g in (order if k%2==0 else order[::-1]):
                e+=x[g].T@x[g]
                val,wt,xt=fit_block(e,f[g],c)
                if val>merit(x[g],e)+1.e-12:
                    w[g]=wt;x[g].fill(0.);x[g,:len(xt)]=xt
                e-=x[g].T@x[g]
            tr.append(float(norm(e)));print(mode,k,tr[-1],changed,flush=True)
        tab=np.concatenate((d["actual"][:n],words.reshape(-1,n-1)))
        se=word_e2(w,u,tab,edges,bits)
        assert abs(se-tr[-1])<2.e-8
        lo=global_projection_floor(t,f)
        dst=a.out/f"{mode}.npz"
        np.savez_compressed(dst,u=u,w=w,tree_edges=edges,bits=bits,actual=tab,words=words)
        results[mode]=dict(E2_exact_Ha=se,trace=tr,distinct_new_rays=changed,tests=cand_n,
            shape=list(w.shape),global_projection_floor_Ha=lo,archive_sha256=digest(dst))
        (a.out/"receipt.json").write_text(json.dumps(dict(seed_sha256=a.seed_sha,
            s14_sha256=digest(a.s14),scope="Exact word chemistry, same-shape padded control; pricing is separate.",
            arms=results),indent=2)+"\n")
        print(mode,"final",results[mode],flush=True)

if __name__=="__main__":
    main()
