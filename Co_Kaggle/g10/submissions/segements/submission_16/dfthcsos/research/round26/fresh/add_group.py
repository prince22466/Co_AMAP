"""Cross 2048 addresses without sacrificing existing adapted FeMoCo orbitals."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh,norm
from quantized_pursuit import read_target,fit_block
from teacher_union import global_projection_floor, costs, word_e2
from spectral_bank import choose_rows
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from donor_reallocation import refit

PIN="592f96846c3eb8d1e8a2ae7c8eec126e6289cf3361dfb54f5fe459e70157a291"
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def extra_block(res,pair,tree,bits,b,c):
    dim=len(res)
    ev,vec=eigh(res,subset_by_index=(dim-12,dim-1),check_finite=False)
    assert ev.min()>0.
    m=pair.unpack(vec.T)
    words,capture=choose_rows(m,np.sqrt(ev),vec,tree,pair,b,bits)
    u=reconstruct_u_vectors(words/(1<<(bits-1)),tree)
    _,w,x=fit_block(res,pair.feature(u),c)
    return u,w,words,x,float(capture),ev.tolist()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("seed",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--steps",type=int,default=5);p.add_argument("--extra",type=int,default=2)
    p.add_argument("--seed-sha",default=PIN);p.add_argument("--only-final",action="store_true")
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    assert sha(a.seed)==a.seed_sha
    t,pair,edges=read_target(a.s14)
    d=dict(np.load(a.seed,allow_pickle=False));u,w,bits=d["u"],d["w"],int(d["bits"])
    edges=d["tree_edges"];n=pair.n
    r,b,c=w.shape
    ow=d["actual"][n:].reshape(r,b,n-1)
    x=w.transpose(0,2,1)@pair.feature(u);a0=x.reshape(-1,len(t))
    e=t-a0.T@a0
    z=u.copy();ww=w.copy();ws=ow.copy()
    result={}; ext=[]
    for j in range(a.extra+1):
        if j:
            u0,w0,words,x0,capture,lambdas=extra_block(e,pair,edges,bits,b,c)
            z=np.concatenate((z,u0[None,:]))
            ww=np.concatenate((ww,w0[None,:]))
            ws=np.concatenate((ws,words[None,:]))
            e=e-x0.T@x0
            ext.append(dict(pre_refit_residual_Ha=float(norm(e)),spectral_capture=capture,positive_mode_values=lambdas))
        if a.only_final and j not in (0,a.extra):continue
        fit,trace=refit(t,pair,z,ww.copy(),a.steps)
        aw=np.concatenate((d["actual"][:n],ws.reshape(-1,n-1)))
        se=word_e2(fit,z,aw,edges,bits)
        lo=global_projection_floor(t,pair.feature(z))
        assert abs(se-trace[-1])<2e-8
        path=a.out/(f"R{r+j}.npz")
        np.savez_compressed(path,u=z,w=fit,bits=bits,tree_edges=edges,actual=aw,words=ws)
        rec=dict(E2_exact_Ha=se,trace=trace,shape=list(fit.shape),fitted_union_floor_Ha=lo,archive_sha256=sha(path))
        result[path.stem]=rec
        print(j,rec,flush=True)
    (a.out/"receipt.json").write_text(json.dumps(dict(seed_sha256=a.seed_sha,source_sha256=sha(a.s14),
        extension=ext,matched_refits=a.steps,arms=result),indent=2)+"\n")

if __name__=="__main__":
    main()
