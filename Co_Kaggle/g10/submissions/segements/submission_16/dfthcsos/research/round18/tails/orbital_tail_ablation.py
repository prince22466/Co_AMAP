"""Fixed FeMoCo: continuous hard-support ablation, matched refits, no score claim."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from quantized_pursuit import read_target
from fixed_geometry_rank import fit

def truncated(u,k):
    idx=np.argsort(-np.abs(u),axis=-1,kind='stable')[...,:k]
    v=np.zeros_like(u)
    np.put_along_axis(v,idx,np.take_along_axis(u,idx,axis=-1),axis=-1)
    n=np.linalg.norm(v,axis=-1,keepdims=True)
    return v/n,np.maximum(0.,1.-n[...,0]**2)

def run(t,pair,u,w,ks,sweeps):
    r,b,c=w.shape
    out=[]
    for k in ks:
        v,discard=truncated(u,k)
        f=pair.feature(v)
        x=(w.transpose(0,2,1)@f).reshape(r*c,-1)
        initial=float(np.linalg.norm(t-x.T@x))
        score=float(np.sqrt(np.sum((w.transpose(0,2,1)@f)**2)))
        _,trace=fit(t,pair,v,w,c,sweeps)
        out.append(dict(K=k,initial_E2_ha=initial,refit_E2_ha=trace[-1],
            mean_discarded_amplitude_sq=float(discard.mean()),
            discarded_amplitude_sq_percentiles=np.percentile(discard,[0,50,90,100]).tolist(),
            carried_factor_frobenius=score,refit_trace_ha=trace))
        print(k,initial,trace[-1],float(discard.mean()),flush=True)
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('s14',type=Path);p.add_argument('archive',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--sweeps',type=int,default=3);a=p.parse_args()
    t,pair,edges=read_target(a.s14)
    with np.load(a.archive,allow_pickle=False) as d:
        w=d['w']
        u=reconstruct_u_vectors(d['actual'][pair.n:]/(1<<(int(d['bits'])-1)),edges).reshape(*w.shape[:2],pair.n)
        np.testing.assert_allclose(u,d['u'],atol=5e-14,rtol=0.)
    out=dict(archive_sha256=hashlib.sha256(a.archive.read_bytes()).hexdigest(),
        s14_sha256=hashlib.sha256(a.s14.read_bytes()).hexdigest(),shape=list(w.shape),
        sweeps=a.sweeps,rows=run(t,pair,u,w,[2,3,4,8,16,pair.n],a.sweeps))
    a.out.write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':main()
