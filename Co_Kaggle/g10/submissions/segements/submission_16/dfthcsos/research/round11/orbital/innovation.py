"""Fixed FeMoCo: Frobenius-marginal proposal ranking and incumbent-deflated proposal spectra."""
import argparse
from pathlib import Path
import numpy as np
import address_reseed as base

def marginal_bank(u, y, b, n, diverse, anchors=(), cross=True):
    """Greedily maximize PSD sketch's squared norm in the proposed orthogonal span."""
    work=y.copy()
    norm=np.ones(len(u))
    coef=np.zeros((len(u),b))
    selected=np.full(b,-1,dtype=int)
    available=np.ones(len(u),dtype=bool)
    z=np.zeros((b,y.shape[1]))
    anchored=sorted(anchors)
    for k in range(b):
        good=available & (norm>1e-9)
        v=work/np.sqrt(np.maximum(norm,1e-9))[:,None]
        energy=np.square(v).sum(axis=1)
        if cross:
            energy=energy**2+2*np.square(v@z[:k].T).sum(axis=1)
        score=np.where(good,energy,-np.inf)
        if k<len(anchored):
            j=anchored[k]; pick=(j+1)*n-1
        elif good.any():
            pick=int(np.argmax(score)); j=pick//n
        else:
            break
        selected[j]=pick
        available[j*n:(j+1)*n]=False
        if norm[pick]<=1e-9:continue
        z[k]=v[pick]
        gram=np.square(u@u[pick])-coef[:,:k]@coef[pick,:k]
        coef[:,k]=gram/np.sqrt(norm[pick])
        work-=coef[:,k,None]*z[k]
        norm-=coef[:,k]**2
    return np.where(selected>=0,selected,(np.arange(b)+1)*n-1)

def make_proposal(old, residual, pair, edges, bits, project, ids, modes, per_mode, seed, anchors, current, mix, cross):
    geom=residual if mix==0 else residual-mix*(current.T@current)
    a, y_basis=base.spectral_bank(geom,pair,modes,per_mode,seed)
    old_u=base.reconstruct_u_vectors(old/(1<<(bits-1)),edges)
    bank=base.gauge_words(base.quantize(np.concatenate((a,old_u)),edges,bits)[0],edges,bits)[0]
    b,length=old.shape
    mini=np.concatenate((np.broadcast_to(bank,(b,*bank.shape)),old[:,None,:]),axis=1)
    n=mini.shape[1]
    flat=project(mini.reshape(-1,length),edges,bits,[],np.repeat(ids,n))
    u=base.reconstruct_u_vectors(flat/(1<<(bits-1)),edges)
    y=pair.feature(u)@y_basis
    picks=marginal_bank(u,y,b,n,True,anchors,cross) if cross else base.choose_bank(u,y,b,n,True,anchors)
    return flat[picks],u[picks],y[picks],len(u)

# The reference solver passes its *group-removed* residual but not the
# incumbent reconstructed block. Override the proposal hook and obtain
# the identical latest incumbent block via its unchanged fit_block hook.
def install(mix,cross):
    fit_block=base.fit_block
    store={}
    def fit(*args,**kwargs):
        ans=fit_block(*args,**kwargs)
        store["latest_fit_block"]=ans[2]
        return ans
    def propose(old,residual,pair,edges,bits,project,ids,diverse,modes,per_mode,seed,anchors=()):
        # This is the immediately preceding best same-words PSD fit.
        return make_proposal(old,residual,pair,edges,bits,project,ids,modes,per_mode,seed,anchors,store["latest_fit_block"],mix,cross)
    base.fit_block=fit
    base.make_candidate=propose

def test():
    # Compare one entire trace with explicit packed-vector orthogonalization.
    from quantized_pursuit import PairBasis
    rng=np.random.default_rng(8149)
    b,n=4,10
    p=PairBasis(6)
    u=rng.normal(size=(b*n,p.n))
    u/=np.linalg.norm(u,axis=1)[:,None]
    f=p.feature(u); Y=rng.normal(size=(f.shape[1],5))
    y=f@Y
    should=[None]*b
    available=np.ones(len(u),dtype=bool)
    q=np.empty((f.shape[1],0))
    K=Y@Y.T
    for _ in range(b):
        rem=f-(f@q)@q.T
        v=rem/np.linalg.norm(rem,axis=1).clip(1e-8)[:,None]
        values=2*np.square(v@K@q).sum(axis=1)+np.einsum("ui,ij,uj->u",v,K,v)**2
        k=int(np.argmax(np.where(available,values,-np.inf)))
        j=k//n
        available[j*n:(j+1)*n]=False
        should[j]=k
        q=np.column_stack((q,v[k]))
    np.testing.assert_array_equal(marginal_bank(u,y,b,n,True),should)
    print("PASS: positive-sketch squared marginal matches explicit packed PSD oracle")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path);p.add_argument("--archive",type=Path);p.add_argument("--out",type=Path)
    p.add_argument("--sweeps",type=int,default=3);p.add_argument("--keep",type=int,default=0)
    p.add_argument("--modes",type=int,default=6);p.add_argument("--atoms",type=int,default=10)
    p.add_argument("--seed",type=int,default=41036)
    p.add_argument("--mix",type=float,default=0.)
    p.add_argument("--cross",action="store_true");p.add_argument("--test",action="store_true")
    args=p.parse_args()
    if args.test:
        test()
    else:
        t,pair,edges=base.read_target(args.source)
        with np.load(args.archive,allow_pickle=False) as dat:
            stored={k:dat[k] for k in dat.files}
        np.testing.assert_array_equal(edges,stored["tree_edges"])
        if args.mix or args.cross:install(args.mix,args.cross)
        base.solve(args,t,pair,edges,stored,"diverse")
