"""Cache a FeMoCo chemistry witness for rejection of new decoded group spans."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigvalsh, norm, qr

def sym(a):
    return (a+a.T)/2

def bases(features):
    return [qr(f.T,mode="economic",check_finite=False)[0] for f in features]

def build(t, features, sweeps):
    old=bases(features)
    u=qr(np.column_stack(old),mode="economic",check_finite=False)[0]
    v=[u.T@p for p in old]
    h=sym(u.T@t@u)
    targets=[sym(z.T@h@z) for z in v]
    gram=[[z.T@w for w in v] for z in v]
    a=[np.zeros_like(p) for p in targets]
    for sweep in range(sweeps):
        model=sum((z@b)@z.T for z,b in zip(v,a))
        res=sym(h-model)
        rem=[sym(z.T@res@z) for z in v]
        for j in (range(len(v)) if sweep%2==0 else reversed(range(len(v)))):
            delta=sym(rem[j])
            a[j]+=delta
            for k in range(len(v)):
                cross=gram[k][j]
                rem[k]-=(cross@delta)@cross.T
    model=sum((z@b)@z.T for z,b in zip(v,a))
    res=sym(h-model)
    scale=max(1.,norm(t),norm(model))
    ep=max(0.,max(float(eigvalsh(sym(z.T@res@z),check_finite=False)[-1]) for z in v))+1.e-9*scale
    x=sym(model)+ep*np.eye(len(h))
    dot=float(np.vdot(t,t)-np.vdot(x,h))
    norm_w=float(np.sqrt(max(0.,np.vdot(t,t)-np.vdot(h,h)+np.vdot(h-x,h-x))))
    return u,x,dot,norm_w,ep


def cut(t, witness, features, gate=.02):
    u,x,dot,norm_w,ep=witness
    ps=bases(features)
    basis_miss=max(norm(f.T-p@(p.T@f.T))/max(norm(f),1.e-100) for p,f in zip(ps,features))
    assert basis_miss<1.e-10
    leakage=[]
    for p in ps:
        z=u.T@p
        # The old shift acts on the old union only. Apply it through z, not I;
        # candidate vectors outside that union are evaluated on the target.
        compression=sym(p.T@(t@p)-z.T@(x@z))
        leakage.append(float(eigvalsh(compression,check_finite=False)[-1]))
    max_leak=max(0.,max(leakage))
    slack=1.e-8*max(1.,norm(t),norm(x),norm_w)
    tr=max(0.,float(np.trace(t)))+np.sqrt(len(t))*gate
    threshold=(dot-gate*norm_w-slack)/tr
    return dict(max_positive_compression_Ha=max_leak,group_leakages_Ha=leakage,
                required_to_escape_Ha=threshold,guard_Ha=slack,
                rejected=bool(max_leak+slack < threshold),basis_error=basis_miss)


def main():
    from quantized_pursuit import read_target
    from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("base",type=Path);p.add_argument("out",type=Path)
    p.add_argument("alternatives",type=Path,nargs="+");p.add_argument("--sweeps",type=int,default=48)
    b=p.parse_args()
    t,pair,edges=read_target(b.s14)
    def read(path):
        with np.load(path,allow_pickle=False) as d:
            r,s,c=d["w"].shape
            np.testing.assert_array_equal(edges,d["tree_edges"])
            u=reconstruct_u_vectors(d["actual"][pair.n:]/(1<<(int(d["bits"])-1)),edges)
            return pair.feature(u.reshape(r,s,-1))
    w=build(t,read(b.base),b.sweeps)
    digest=lambda file:hashlib.sha256(file.read_bytes()).hexdigest()
    result=dict(s14_sha256=digest(b.s14),witness_sha256=digest(b.base),sweeps=b.sweeps,
                dot=float(w[2]),norm=float(w[3]),shift=float(w[4]),gate=.020,alternatives=[])
    for p in (b.base,*b.alternatives):
        a=cut(t,w,read(p))
        a.update(archive=p.parent.name,sha256=digest(p))
        result["alternatives"].append(a)
        print(a,flush=True)
    b.out.write_text(json.dumps(result,indent=2)+"\n")

if __name__=="__main__":
    main()
