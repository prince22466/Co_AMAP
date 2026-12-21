"""Diagnostic FeMoCo warm transfer: select new B20 dictionaries from the passing fit."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.linalg import qr
from quantized_pursuit import quantize, read_target
from dfthcsos.verify import load_inputs
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors


def run(seed, output, bits=8, groups=16, width=20, sweeps=12, pool=2):
    target, pair, edges = read_target(seed)
    spec = load_inputs(seed)
    with np.load(seed,allow_pickle=False) as data:
        raw = data['angle_words']
    r,b,c = spec.w.shape
    if groups > r or width > b or not 1 <= pool <= r:
        raise ValueError("Invalid group geometry")
    u = reconstruct_u_vectors(raw/1024, edges)[pair.n:].reshape(r,b,pair.n)
    factors = pair.feature(u)
    # This coefficient Gram includes the native offset rotation directions,
    # because a full rotation of channels does not change coefficient leverage.
    leverage = np.linalg.norm(spec.w,axis=2)
    all_columns = []
    for group in range(r):
        center = spec.w[group].T @ factors[group]
        # Basis-row ordering is arbitrary across groups. Score peers by the
        # whole projected channel energy, not by corresponding row indices.
        proj = (factors.reshape(r*b,-1) @ center.T).reshape(r,b,c)
        affinity = np.square(proj).sum(axis=(1,2))
        peers = [group]+[j for j in np.argsort(-affinity) if j!=group][:pool-1]
        weighted = np.concatenate([factors[j]*np.maximum(leverage[j],1e-12)[:,None] for j in peers])
        _,_,perm = qr(weighted.T,pivoting=True,mode="economic",check_finite=False)
        all_columns.append(np.concatenate([u[j] for j in peers])[perm[:width]])
    words, orb = quantize(np.concatenate(all_columns),edges,bits)
    chart = pair.feature(orb.reshape(r,width,pair.n))
    left,s,v = np.linalg.svd(chart,full_matrices=False)
    keep=s>s[:,:1]*1e-10
    v[~keep]=0
    q=v.reshape(r*width,-1)
    target_local=(q@target).reshape(r,width,-1)@v.swapaxes(1,2)
    cross=(q@q.T).reshape(r,width,r,width).transpose(0,2,1,3).copy()
    ct=cross.swapaxes(2,3)
    target_norm=float(np.square(target).sum())
    output.mkdir(parents=True,exist_ok=False)
    report=[]
    for arm in ("original_strength","residual_greedy","random32"):
        gram=np.zeros_like(target_local)
        res=target_local.copy()
        picked=[]
        z=np.zeros_like(target_local)
        order=(np.argsort(-np.linalg.norm(spec.w.swapaxes(1,2)@factors,axis=(1,2))).tolist()
               if arm=="original_strength" else np.random.default_rng(32).permutation(r).tolist())
        def adjust(j,F):
            new=F@F.T
            res[:]+=cross[:,j]@(gram[j]-new)@ct[:,j]
            gram[j]=new
            z[j]=F
        for _ in range(groups):
            if arm=="residual_greedy":
                eigen=np.linalg.eigvalsh(res)
                gain=(np.maximum(eigen,0)**2).sum(axis=1)
                gain[picked]=-np.inf
                j=int(gain.argmax())
            else:
                j=order[len(picked)]
            picked.append(j)
            E,U=np.linalg.eigh(res[j])
            adjust(j,U*np.sqrt(np.maximum(E,0)))
        history=[]
        for _ in range(sweeps):
            for j in picked:
                E,U=np.linalg.eigh(res[j]+gram[j])
                adjust(j,U*np.sqrt(np.maximum(E,0)))
            history.append(float(np.sqrt(max(0,target_norm-np.sum(gram*(target_local+res))))))
        idx=np.asarray(picked)
        w=left[idx]@np.divide(z[idx],s[idx,:,None],out=np.zeros_like(z[idx]),where=keep[idx,:,None])
        rebuild = np.einsum("gbp,gbc->gcp",chart[idx],w,optimize=True).reshape(groups*width,-1)
        direct=float(np.linalg.norm(target-rebuild.T@rebuild))
        np.testing.assert_allclose(direct,history[-1],atol=2e-10,rtol=0.)
        np.savez_compressed(output/f"{arm}.npz",u=orb.reshape(r,width,pair.n)[idx],w=w,bits=bits,
                            words=words.reshape(r,width,-1)[idx],tree_edges=edges)
        report.append({"method":arm,"pool":pool,"selection":picked,"e2_ha":direct,"trajectory":history})
        print(json.dumps(report[-1]),flush=True)
    (output/"packed.json").write_text(json.dumps(report,indent=2)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--pool",type=int,default=2)
    a=p.parse_args()
    run(a.seed,a.output,pool=a.pool)
