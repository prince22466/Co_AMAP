"""Refit exact FeMoCo b6 words and independently check the official word kernel."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from fixed_geometry_rank import fit
from quantized_pursuit import read_target
from unlock_sixth import bill,official,emit

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('s14',type=Path);p.add_argument('archive',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--sweeps',type=int,default=5);a=p.parse_args()
    t,pair,edges=read_target(a.s14)
    with np.load(a.archive,allow_pickle=False) as dat:d=dict(dat)
    assert int(d['bits'])==6
    u=reconstruct_u_vectors(d['actual'][pair.n:]/32,edges).reshape(*d['w'].shape[:2],pair.n)
    w,trace=fit(t,pair,u,d['w'],d['w'].shape[2],a.sweeps)
    e2,decoded=official(d['actual'],w,pair,edges,d['w'].shape[1])
    np.testing.assert_allclose(e2,trace[-1],rtol=0.,atol=2e-8)
    np.testing.assert_allclose(u,decoded,rtol=0.,atol=1e-14)
    x=(w.transpose(0,2,1)@pair.feature(u)).reshape(-1,t.shape[0])
    sv=np.linalg.svd(x,compute_uv=False)
    cards=bill(d['actual'],w.shape)
    card=min(cards,key=lambda v:v['proxy_lambda52'])
    a.out.mkdir(parents=True,exist_ok=True)
    stats=emit(d['actual'],card,a.out/'exact',True)
    pth=a.out/'diagnostic.npz'
    np.savez_compressed(pth,**{**d,'w':w,'u':u})
    sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    info=dict(input_sha256=sha(a.archive),output_sha256=sha(pth),s14_sha256=sha(a.s14),
        sweeps=a.sweeps,trace_ha=trace,word_E2_ha=e2,assembled_gram_ranks={str(tol):int((sv>sv[0]*tol).sum()) for tol in (1e-6,1e-8,1e-10,1e-12)},
        resources=cards,exact_resource_J=card['J'],emitted_stats=stats)
    (a.out/'receipt.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info)

if __name__=='__main__':main()
