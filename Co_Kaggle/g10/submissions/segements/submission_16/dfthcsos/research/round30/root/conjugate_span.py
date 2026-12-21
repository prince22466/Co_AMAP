"""Shared orbital-basis retraction of exact FeMoCo b7 groups."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from scipy.linalg import expm
from quantized_pursuit import PairBasis, quantize, read_target
from coupled_retract import fit_local, gram, x_from
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from teacher_union import word_e2

def value(t,u,w,p,deriv=False):
    x=x_from(u,w,p)
    res=gram(x)-t
    loss=float(np.vdot(res,res))
    if not deriv:return loss
    xr=(4*x.reshape(-1,x.shape[-1])@res).reshape(x.shape)
    df=p.unpack(w@xr)
    du=2*(df@u[...,None])[...,0]
    g=u.reshape(-1,p.n).T@du.reshape(-1,p.n)
    return loss,(g-g.T)/2.

def run(t,u,w,p,steps):
    v=u.copy()
    Q=np.eye(p.n)
    hist=[]
    maxstep=.09
    for i in range(steps):
        loss,g=value(t,v,w,p,True)
        gn=np.linalg.norm(g)
        if gn<1e-14:break
        g=g/gn
        for j in range(19):
            q=expm(-maxstep*g)
            z=v@q
            cand=value(t,z,w,p)
            if cand<loss-0.1*maxstep*gn:
                Q=Q@q;v=z;maxstep=min(maxstep*1.35,.20)
                hist.append((float(np.sqrt(cand)),float(gn),int(j),float(np.linalg.norm(Q-np.eye(p.n)))))
                break
            maxstep*=.5
        else: break
    np.testing.assert_allclose(Q.T@Q,np.eye(p.n),atol=2e-13,rtol=0.)
    return Q,hist

def test():
    rng=np.random.default_rng(31192)
    p=PairBasis(7)
    u=rng.normal(size=(3,5,7));u/=np.linalg.norm(u,axis=2,keepdims=True)
    w=rng.normal(size=(3,5,3))*.17
    S=rng.normal(size=(12,28))*.20
    t=S.T@S
    f,g=value(t,u,w,p,True)
    h=rng.normal(size=(7,7));h=(h-h.T)/2.;h/=np.linalg.norm(h)
    e=1e-5
    finite=(value(t,u@expm(e*h),w,p)-value(t,u@expm(-e*h),w,p))/(2*e)
    np.testing.assert_allclose(finite,np.vdot(g,h),rtol=2.e-8,atol=1.e-9)
    q,hist=run(t,u,w,p,6)
    assert hist[-1][0]<np.sqrt(f) and np.linalg.norm(q-np.eye(p.n))>1.e-3
    a=x_from(u,w,p).reshape(-1,len(t))
    aq=x_from(u@q,w,p).reshape(-1,len(t))
    np.testing.assert_allclose(a@a.T,aq@aq.T,rtol=0.,atol=2.e-15)

def round_from(q,table,u,tree,bits,clip):
    R,B,N=u.shape;n=N;k=1<<(bits-1)
    target=(u@q).reshape(-1,n)
    out,uu=quantize(target,tree,bits)
    keep=np.sum(target*uu,axis=1)**2-np.sum(target*u.reshape(-1,n),axis=1)**2>clip
    out[~keep]=table[~keep]
    uu[~keep]=u.reshape(-1,n)[~keep]
    return out,uu.reshape(R,B,N),int(keep.sum())

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('archive',type=Path)
    p.add_argument('out',type=Path);p.add_argument('--steps',type=int,default=10)
    a=p.parse_args()
    test()
    a.out.mkdir(parents=True,exist_ok=False)
    t,pair,_=read_target(a.source)
    d=dict(np.load(a.archive,allow_pickle=False));u=d['u'];w=d['w']
    r,b,c=w.shape;bits=int(d['bits']);tree=d['tree_edges'];n=pair.n
    old=d['actual'][n:].copy()
    check=reconstruct_u_vectors(old/(1<<(bits-1)),tree).reshape(r,b,n)
    np.testing.assert_allclose(u,check,rtol=0.,atol=5.e-14)
    seed=float(np.sqrt(value(t,u,w,pair)))
    Q,hist=run(t,u,w,pair,a.steps)
    # Orthogonal polar interpolation from identity to learned transform.
    from scipy.linalg import polar
    arm=[]
    for a0 in (.20,.35,.55,.75,1.,1.25,1.55):
        q=polar(np.eye(n)+a0*(Q-np.eye(n)))[0]
        cp=float(np.sqrt(value(t,u@q,w,pair)))
        for threshold in (0.,.00005,.00020,.0008):
            words,uu,k=round_from(q,old,u,tree,bits,threshold)
            if not k: continue
            exact=float(np.sqrt(value(t,uu,w,pair)))
            arm.append((exact,a0,threshold,k,cp,words,uu))
    arm.sort(key=lambda z:z[0])
    tried=[dict(E2_Ha=val,mix=alpha,min_overlap_improvement=cut,rows_changed=k,
                continuous_E2_Ha=unround) for val,alpha,cut,k,unround,*_ in arm]
    fits={}
    for tag,(words,uu) in [('frozen',(old,u))]+[(f'rot{i}',(z[-2],z[-1])) for i,z in enumerate(arm[:3])]:
        tr=[]
        c0=w
        for i in range(2):
            _,c0,x=fit_local(uu,c0,t,pair,1)
            tr.append(float(np.linalg.norm(t-gram(x))))
        tab=np.concatenate((d['actual'][:n],words))
        actual=word_e2(c0,uu,tab,tree,bits)
        np.testing.assert_allclose(actual,tr[-1],rtol=0.,atol=3.e-9)
        dest=a.out/f'{tag}.npz'
        np.savez_compressed(dest,u=uu,w=c0,bits=bits,tree_edges=tree,actual=tab,words=words.reshape(r,b,-1))
        fits[tag]=dict(E2_Ha=actual,trace_Ha=tr,output_sha256=sha256(dest.read_bytes()).hexdigest(),
                       signed_word_changes=int(np.count_nonzero(old!=words)))
        print(tag,fits[tag],flush=True)
    best=min(fits,key=lambda k:fits[k]['E2_Ha'])
    rec=dict(scope='Unchanged FeMoCo packed target and exact word checks: not official score.',
             archive_sha256=sha256(a.archive.read_bytes()).hexdigest(),source_sha256=sha256(a.source.read_bytes()).hexdigest(),
             known_answer_test='gauge commutator derivative and continuous isometry PASS',
             shape=[r,b,c],seed_E2_Ha=seed,continuous=hist,rounded_offers=tried,arms=fits,best=best)
    (a.out/'receipt.json').write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main()
