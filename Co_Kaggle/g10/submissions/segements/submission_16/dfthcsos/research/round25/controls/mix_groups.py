"""Controlled whole-group competition between independently fitted FeMoCo charts."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import norm
from quantized_pursuit import read_target, fit_block
from union_retract import merit
from teacher_union import global_projection_floor, costs, word_e2

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("out",type=Path);p.add_argument("seeds",type=Path,nargs="+")
    p.add_argument("--steps",type=int,default=5)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    t,pair,_=read_target(a.s14)
    ds=[dict(np.load(k,allow_pickle=False)) for k in a.seeds]
    primary=ds[0]; r,b,c=primary["w"].shape;bits=int(primary["bits"]);n=pair.n
    edge=primary["tree_edges"]
    for d in ds:
        assert d["w"].shape==primary["w"].shape and int(d["bits"])==bits
        np.testing.assert_array_equal(edge,d["tree_edges"])
    features=np.asarray([pair.feature(d["u"]) for d in ds])
    result={}
    for mode in ("fixed","mix"):
        fit=primary["w"].copy();selected=np.zeros(r,dtype=int)
        x=fit.transpose(0,2,1)@features[0]
        allx=x.reshape(-1,len(t)); e=t-allx.T@allx
        trace=[float(norm(e))]; moves=[]
        for step in range(a.steps):
            order=range(r) if step%2==0 else reversed(range(r))
            for g in order:
                old=int(selected[g]); e+=x[g].T@x[g]
                best=merit(x[g],e); win=old; pos=None
                for k in (range(len(ds)) if mode=="mix" else (old,)):
                    val,w,z=fit_block(e,features[k,g],c)
                    if val>best+1.e-12:
                        best,win,pos=val,k,(w,z)
                if pos is not None:
                    w,z=pos
                    selected[g]=win;fit[g]=w;x[g].fill(0.);x[g,:len(z)]=z
                if win!=old:moves.append(dict(sweep=step,g=g,src=old,dst=win))
                e-=x[g].T@x[g]
            trace.append(float(norm(e)))
        u=np.asarray([ds[k]["u"][g] for g,k in enumerate(selected)])
        words=np.asarray([ds[k]["actual"][n:].reshape(r,b,n-1)[g] for g,k in enumerate(selected)])
        aw=np.concatenate((primary["actual"][:n],words.reshape(-1,n-1)))
        se=word_e2(fit,u,aw,edge,bits)
        assert abs(se-trace[-1])<2.e-8
        lo=global_projection_floor(t,pair.feature(u))
        px=costs(aw,fit.shape,bits)[0]
        dest=a.out/f"{mode}.npz"
        np.savez_compressed(dest,u=u,w=fit,tree_edges=edge,bits=bits,actual=aw,words=words)
        result[mode]=dict(E2_exact_Ha=se,trace=trace,shape=list(fit.shape),
            global_projection_floor_Ha=lo,resources=[px],moves=moves,selection=selected.tolist(),
            archive_sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
        print(mode,se,lo,trace,selected.tolist(),px,flush=True)
    (a.out/"receipt.json").write_text(json.dumps(dict(seed_sha256=[
        hashlib.sha256(k.read_bytes()).hexdigest() for k in a.seeds],
        s14_sha256=hashlib.sha256(a.s14.read_bytes()).hexdigest(),arms=result),indent=2)+"\n")

if __name__=="__main__":
    main()
