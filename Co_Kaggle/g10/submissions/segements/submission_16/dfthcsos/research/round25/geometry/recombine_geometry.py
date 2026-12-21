"""Recombine complete FeMoCo group charts from independent exact-word geometries."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh,norm
from quantized_pursuit import read_target
from teacher_union import global_projection_floor, costs, word_e2
from coupled_retract import x_from,gram,group_obj,fit_local,pairing

def compress(u,pair):
    f=pair.feature(u)
    l,s,v=np.linalg.svd(f,full_matrices=False)
    keep=s>max(s[0]*2.e-10,1.e-14)
    return l[:,keep]/s[keep],v[keep]

def block(res,left_v,c):
    left,v=left_v
    vh=v@res; h=vh@v.T
    z,q=eigh(.5*(h+h.T),check_finite=False)
    ids=np.flatnonzero(z>0.)[-c:]
    zz=q[:,ids]*np.sqrt(z[ids])
    x=np.zeros((c,v.shape[1]));w=np.zeros((len(left),c))
    x[:len(ids)]=zz.T@v
    w[:,:len(ids)]=left@zz
    return -float(np.vdot(z[ids],z[ids])),w,x

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("out",type=Path)
    p.add_argument("start",type=Path);p.add_argument("donors",type=Path,nargs="+")
    p.add_argument("--steps",type=int,default=2);p.add_argument("--sweeps",type=int,default=3)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    t,pair,_=read_target(a.s14)
    ps=[a.start,*a.donors]
    d=[dict(np.load(x,allow_pickle=False)) for x in ps]
    s=d[0];n=pair.n;e=s["tree_edges"];bits=int(s["bits"])
    w=s["w"].copy();u=s["u"].copy();r,b,c=w.shape;tab=s["actual"]
    assert all(v["w"].shape==w.shape and int(v["bits"])==bits and
               np.array_equal(v["tree_edges"],e) for v in d)
    f=[z["actual"][n:].reshape(r,b,-1) for z in d]
    reg=[[compress(z,pair) for z in y["u"]] for y in d]
    baseline=word_e2(w,u,tab,e,bits); x=x_from(u,w,pair); residual=t-gram(x)
    order=[g for q in pairing(x,residual) for g in q]
    words=f[0].copy(); origin=np.zeros(r,dtype=int); trace=[]
    ux=u.copy();wx=w.copy()
    for k in range(a.steps):
        for g in order if k%2==0 else order[::-1]:
            residual+=x[g].T@x[g]
            old=group_obj(x[g],residual)
            vals=[block(residual,z[g],c) for z in reg]
            j=int(np.argmin([r[0] for r in vals]))
            loss,ww,xx=vals[j]
            if loss<old-1.e-12:
                w[g],x[g]=ww,xx
                u[g]=d[j]["u"][g];words[g]=f[j][g];origin[g]=j
            residual-=x[g].T@x[g]
            trace.append(dict(step=k,group=int(g),accepted_cohort=int(origin[g]),
                         argmin=j,E2_Ha=float(norm(residual)),fit_scores=[v[0] for v in vals]))
            print(trace[-1],flush=True)
        _,wx,_=fit_local(ux,wx,t,pair,1)
    ctrl=[];act=[]
    for _ in range(a.sweeps):
        _,w,z=fit_local(u,w,t,pair,1)
        _,wx,z0=fit_local(ux,wx,t,pair,1)
        ctrl.append(float(norm(t-gram(z0))))
        act.append(float(norm(t-gram(z))))
    actual=np.concatenate([tab[:n],words.reshape(-1,len(e))])
    err=word_e2(w,u,actual,e,bits)
    check=word_e2(wx,ux,tab,e,bits)
    np.testing.assert_allclose([err,check],[act[-1],ctrl[-1]],atol=2.e-8,rtol=0.)
    lo=global_projection_floor(t,pair.feature(u));ct=costs(actual,w.shape,bits)[:8]
    out=a.out/"mix.npz";np.savez_compressed(out,u=u,w=w,actual=actual,
                                              bits=np.array(bits),tree_edges=e,words=words)
    hf=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    result=dict(source_shas=[hf(p) for p in ps],s14_sha256=hf(a.s14),
                scope=__doc__,initial_E2_Ha=baseline,steps=a.steps,sweeps=a.sweeps,arms={})
    result["arms"]["mix"]=dict(E2_Ha=err,trace=trace,cohorts=origin.tolist(),refits=act,control=ctrl,
                      output_sha256=hf(out),bounds={"union_Ha":lo},compiler=ct)
    (a.out/"receipt.json").write_text(json.dumps(result,indent=2)+"\n")
    print("Final exact words E2",err,"vs matched fixed",check,"union floor",lo,
           "cohort frequency",np.bincount(origin),ct[0],flush=True)

if __name__=="__main__":
    main()
