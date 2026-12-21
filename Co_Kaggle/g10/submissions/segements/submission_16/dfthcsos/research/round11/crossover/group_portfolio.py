"""Matched compact FeMoCo group crossover with a same-label donor portfolio."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from dfthcsos.verify import evaluate_words
from compact_cofit import first_words
from quantized_pursuit import read_target, fit_block
from early_templates import nearest_builder
from window_templates import resource_rows

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def run(t,pair,edges,data,pool,sweeps):
    words=data["words"].copy(); w=data["w"].copy()
    bits=int(data["bits"]); mask=int(data["mask"]); tab=data["templates"]
    r,b,c=w.shape; n=pair.n
    def vectors(z):
        return reconstruct_u_vectors(z/(1<<(bits-1)),edges)
    u=vectors(words.reshape(-1,n-1)).reshape(r,b,n)
    f=pair.feature(u)
    z=w.transpose(0,2,1)@f
    res=t.copy()
    for a in z:res-=a.T@a
    trace=[float(np.linalg.norm(res))]; accepted=[]
    pre=[(z,vectors(z.reshape(-1,n-1)).reshape(r,b,n)) for z in pool]
    frozen=[(z,v,pair.feature(v)) for z,v in pre]
    for s in range(sweeps):
        cnt=np.zeros(len(pool)+1,dtype=int)
        for g in range(r):
            res+=z[g].T@z[g]
            bestn=0; bestv=u[g]; bestword=words[g]
            best,bw,bx=fit_block(res,f[g],c)
            for i,(cand,v,cf) in enumerate(frozen):
                score,ww,xx=fit_block(res,cf[g],c)
                if score>best+1e-12:
                    best, bw,bx,bestv,bestword,bestn=score,ww,xx,v[g],cand[g],i+1
            w[g],u[g],words[g]=bw,bestv,bestword
            f[g]=pair.feature(u[g]); z[g].fill(0); z[g,:len(bx)]=bx
            res-=bx.T@bx
            cnt[bestn]+=1
        new=float(np.linalg.norm(res)); assert new<=trace[-1]+1e-9; trace.append(new)
        accepted.append(cnt.tolist())
    d,first=first_words(u,w,edges,bits)
    project=nearest_builder(tab,bits,mask)
    actual=np.concatenate((project(first,edges,bits,[],np.arange(n)),words.reshape(-1,n-1)))
    np.testing.assert_array_equal(actual&mask,tab)
    e2=evaluate_words(d,actual,edges,bits)["error_2"]
    np.testing.assert_allclose(e2,trace[-1],atol=2e-10)
    bill=resource_rows(actual,bits,w.shape,compile=True)
    return dict(E2_ha=e2,trajectory=trace,selections=accepted,resources=bill),dict(
        u=u,w=w,bits=bits,tree_edges=edges,words=words,actual=actual,templates=tab,mask=mask)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("seed",type=Path);p.add_argument("out",type=Path)
    p.add_argument("donors",type=Path,nargs="+");p.add_argument("--sweeps",type=int,default=3)
    a=p.parse_args();a.out.mkdir()
    t,pair,edges=read_target(a.s14)
    with np.load(a.seed,allow_pickle=False) as dat: seed=dict(dat)
    pool=[]
    for path in a.donors:
        with np.load(path,allow_pickle=False) as d:
            for k in ("bits","mask","tree_edges","templates"):np.testing.assert_equal(d[k],seed[k])
            np.testing.assert_equal(d["words"].shape,seed["words"].shape)
            pool.append(d["words"].copy())
    receipt=dict(seed_sha256=digest(a.seed),s14_sha256=digest(a.s14),donors=[digest(z) for z in a.donors],arms={})
    for name,pal in [("weights",[]),("nearest_only",pool[:1]),("all_donors",pool)]:
        row,archive=run(t,pair,edges,seed,pal,a.sweeps)
        dest=a.out/f"{name}.npz"; np.savez_compressed(dest,**archive)
        row["archive_sha256"]=digest(dest)
        receipt["arms"][name]=row
        (a.out/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
        print(name,row["E2_ha"],row["selections"],row["resources"][0]["angle_T_pass"],flush=True)
