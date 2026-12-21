"""Combine independent, disjoint FeMoCo R21 word extensions without changing the original prefix."""
import argparse
import json
from pathlib import Path
import numpy as np
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from quantized_pursuit import read_target
from teacher_union import global_projection_floor, word_e2
from residual_append import SHA, BITS, prior, recv, train, sha

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('s14',type=Path);p.add_argument('seed',type=Path);p.add_argument('out',type=Path)
    p.add_argument('archives',type=Path,nargs='+')
    p.add_argument('--steps',type=int,default=4)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    assert sha(a.seed)==SHA
    t,pair,_=read_target(a.s14)
    d=dict(np.load(a.seed,allow_pickle=False));edges=d['tree_edges'];assert int(d['bits'])==BITS
    R,B,C=d['w'].shape
    u,w,words=prior(d,1,edges)
    ctrl=train(t,pair,u.copy(),w.copy(),a.steps)[2]
    selected=np.zeros(len(words),bool)
    original_len=len(d['actual'])
    inputs=[]
    for src in a.archives:
        dat=dict(np.load(src,allow_pickle=False))
        nw=dat['actual']
        assert len(nw)==len(words) and int(dat['bits'])==BITS
        np.testing.assert_array_equal(dat['tree_edges'],edges)
        np.testing.assert_array_equal(nw[:original_len],words[:original_len])
        changed=np.flatnonzero(np.any(nw[original_len:]!=0,axis=1))+original_len
        assert not np.any(selected[changed]), 'The experiments must use disjoint appended addresses'
        selected[changed]=True
        words[changed]=nw[changed]
        inputs.append(dict(sha256=sha(src),appended_addresses=changed.tolist()))
    u[R]=reconstruct_u_vectors(words[original_len:]/16,edges)
    X=w.transpose(0,2,1)@pair.feature(u)
    xx=X.reshape(-1,len(t)); e=t-xx.T@xx
    _,w[R],_=recv(e,pair.feature(u[R]),C)
    w,_,trace=train(t,pair,u,w,a.steps)
    got=word_e2(w,u,words,edges,BITS)
    assert abs(got-trace[-1])<2.e-8
    floor=global_projection_floor(t,pair.feature(u))
    path=a.out/'merged.npz'
    np.savez_compressed(path,u=u,w=w,bits=np.array(BITS),tree_edges=edges,actual=words,
                        words=words[pair.n:].reshape(len(w),B,-1))
    rec=dict(seed_sha256=SHA,s14_sha256=sha(a.s14),candidate_sha256=sha(path),scope=__doc__,
             E2_Ha=got,span_floor_Ha=floor,inputs=inputs,trace=trace,shape_control=ctrl)
    (a.out/'receipt.json').write_text(json.dumps(rec,indent=2)+'\n')
    print(json.dumps(rec),flush=True)

if __name__=='__main__':main()
