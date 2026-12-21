"""Fixed FeMoCo four-index hypergraph patches and rank-one bridge charts."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from quantized_pursuit import read_target, quantize
from spectral_frames import chart_fit
from unlock_sixth import bill, official, sha
from decoded_support import exact_support, floors


def edges_from_h(h, pair, limit):
    v=np.square(h).ravel()
    sel=np.argpartition(v,-limit)[-limit:]
    rr,cc=np.unravel_index(sel,h.shape)
    ix=np.sort(np.stack([pair.i[rr],pair.j[rr],pair.i[cc],pair.j[cc]]),axis=0)
    distinct=np.vstack([np.ones(ix.shape[1],dtype=bool),ix[1:]!=ix[:-1]])
    return ix, distinct, v[sel]


def grow_patches(h,pair,r,k,limit,seed,random=False):
    ix,distinct,v=edges_from_h(h,pair,limit)
    arity=distinct.sum(axis=0)
    live=v.copy()
    rng=np.random.default_rng(seed)
    result=[]
    mass=[]
    for _ in range(r):
        got=np.zeros(pair.n,dtype=bool)
        count=np.zeros(ix.shape[1],dtype=np.int8)
        if random:
            got[rng.choice(pair.n,k,replace=False)]=True
            count=(got[ix]*distinct).sum(axis=0)
        else:
            for _ in range(k):
                # Optimistic soft-completion credit for an edge with no or
                # only some indices in the patch. Exact completion removes
                # its mass from subsequent patches.
                val=live*np.power(.22,np.maximum(arity-count-1,0))
                scores=np.zeros(pair.n)
                for q,m in zip(ix,distinct):
                    scores+=np.bincount(q[m],val[m],minlength=pair.n)
                scores[got]=-1
                j=int(np.argmax(scores))
                got[j]=True
                count+=np.any(ix==j,axis=0)
        sel=count==arity
        mass.append(float(live[sel].sum()))
        live[sel]=0.
        result.append(np.flatnonzero(got))
    return np.stack(result),mass,float(v.sum())


def bridge_rows(target, pair, support, nrows, tilt, rotate_cap=None):
    k=len(support)
    ii,jj=np.tril_indices(k)
    label=np.flatnonzero(np.isin(pair.i,support)&np.isin(pair.j,support))
    H=target[np.ix_(label,label)]
    Q=np.eye(k)
    if tilt:
        # A rank-two angle (not a general dense per-row fit) on the support.
        # The source matrix is a contraction of the actual local coupled
        # target against all diagonal packed coordinates.
        diag=np.flatnonzero(ii==jj)
        scale=np.sqrt(np.maximum(np.diag(H)[diag],1e-14))
        signed=H[:,diag]@scale
        mix=np.zeros((k,k))
        mix[ii,jj]=signed/np.where(ii==jj,1.,np.sqrt(2.))
        mix[jj,ii]=mix[ii,jj]
        if rotate_cap is not None:
            ix=np.argsort(np.sum((mix-np.diag(np.diag(mix)))**2,axis=1))[-rotate_cap:]
            val,vec=np.linalg.eigh(mix[np.ix_(ix,ix)])
            u,v=np.zeros(k),np.zeros(k)
            u[ix],v[ix]=vec[:,np.argmax(val)],vec[:,np.argmin(val)]
        else:
            val,vec=np.linalg.eigh(mix)
            u,v=vec[:,np.argmax(val)],vec[:,np.argmin(val)]
        ang=tilt
        Q+=(np.cos(ang)-1)*(np.outer(u,u)+np.outer(v,v))+np.sin(ang)*(np.outer(v,u)-np.outer(u,v))
        np.testing.assert_allclose(Q@Q.T,np.eye(k),atol=2e-14)
    i,j=np.tril_indices(k,-1)
    candidates=np.vstack([(Q[i]+Q[j])/np.sqrt(2),(Q[i]-Q[j])/np.sqrt(2)])
    pack=lambda a:a[:,ii]*a[:,jj]*np.where(ii==jj,1.,np.sqrt(2.))
    base=np.array(Q,copy=True)
    Q0=np.linalg.qr(pack(base).T,mode='reduced')[0]
    values=pack(candidates)
    for _ in range(nrows-k):
        Z=values-(values@Q0)@Q0.T
        n2=np.square(Z).sum(axis=1)
        V=Z/np.sqrt(np.maximum(n2,1e-14))[:,None]
        HV=V@H
        gains=2*np.square(HV@Q0).sum(axis=1)+np.square(np.maximum(np.einsum("ni,ni->n",HV,V),0))
        gains[n2<1e-12]=-np.inf
        pick=int(np.argmax(gains)); assert np.isfinite(gains[pick])
        Q0=np.column_stack([Q0,V[pick]])
        base=np.vstack([base,candidates[pick]])
    full=np.zeros((nrows,pair.n))
    full[:,support]=base
    return full


def main():
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument("s14",type=Path);q.add_argument("seed",type=Path);q.add_argument("out",type=Path)
    q.add_argument("--patch",type=int,default=12);q.add_argument("--steps",type=int,default=3)
    q.add_argument("--limit",type=int,default=38000)
    q.add_argument("--designs",nargs="+",default=["coordinate","tilted","random"])
    a=q.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    t,pair,tree=read_target(a.s14)
    with np.load(a.seed,allow_pickle=False) as d:
        r,b,c=d["w"].shape;n=pair.n
        one=d["actual"][:n]
        np.testing.assert_array_equal(d["tree_edges"],tree)
        assert int(d["bits"])==6
        sx=(d["w"].transpose(0,2,1)@pair.feature(d["u"])).reshape(r*c,-1)
    res=t-sx.T@sx
    guided,gm,gt=grow_patches(t,pair,r,a.patch,a.limit,893)
    rpatch,rm,rt=grow_patches(t,pair,r,a.patch,a.limit,893,True)
    residual,rsm,rst=grow_patches(res,pair,r,a.patch,a.limit,893)
    configs={"coordinate":(guided,gm,gt,0.,None),
             "tilted":(guided,gm,gt,.31,None),
             "rot4":(guided,gm,gt,.31,4),
             "rot6":(guided,gm,gt,.31,6),
             "random":(rpatch,rm,rt,.31,None),
             "residual":(residual,rsm,rst,.31,None),
             "residual-coordinate":(residual,rsm,rst,0.,None),
             "residual-rot4":(residual,rsm,rst,.31,4)}
    record=dict(target_sha256=sha(a.s14),seed_sha256=sha(a.seed),shape=[r,b,c],
                patch=a.patch,limit=a.limit,matched_sweeps=a.steps,arms={})
    for nm in a.designs:
        patches,mass,total,tilt,rotate_cap=configs[nm]
        U=np.stack([bridge_rows(t,pair,s,b,tilt,rotate_cap) for s in patches])
        enc,_=quantize(U.reshape(r*b,n),tree,6)
        words=np.concatenate([one,enc])
        decoded=reconstruct_u_vectors(enc/32,tree).reshape(r,b,n)
        org=exact_support(enc,tree,6).reshape(r,b,n)
        supp=floors(t,pair.i,pair.j,org)
        cards=bill(words,(r,b,c),js=(7,8))
        _,float_trace,_=chart_fit(t,pair.feature(U),c,a.steps)
        w,trace,x=chart_fit(t,pair.feature(decoded),c,a.steps)
        e,u=official(words,w,pair,tree,b)
        np.testing.assert_allclose(u,decoded,rtol=0.,atol=5e-14)
        np.testing.assert_allclose(e,trace[-1],rtol=0.,atol=3e-9)
        dst=a.out/(nm+'.npz')
        np.savez_compressed(dst,bits=6,actual=words,words=enc.reshape(r,b,-1),u=u,w=w,tree_edges=tree)
        rr=dict(patches=patches.tolist(),high_energy_target_mass_covered_fraction=float(sum(mass)/total),
                high_energy_target_mass_by_group=mass,tilt=tilt,rotate_cap=rotate_cap,continuous_trace_Ha=float_trace,
                official_word_E2_Ha=e,word_trace_Ha=trace,rank=int(np.linalg.matrix_rank(x,tol=1e-8)),
                resources=cards,support=supp,archive_sha256=sha(dst))
        record["arms"][nm]=rr
        (a.out/"receipt.json").write_text(json.dumps(record,indent=2)+"\n")
        print(nm, e, float_trace[-1], supp["group_exact_support_floor_Ha"], rr["rank"],[(z["J"],z["angle_T_pass"],z["proxy_lambda52"]) for z in cards],flush=True)

if __name__=="__main__":
    main()
