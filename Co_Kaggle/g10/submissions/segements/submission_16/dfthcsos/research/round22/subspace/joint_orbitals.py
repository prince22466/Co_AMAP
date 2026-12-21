"""Joint FeMoCo eigenmatrix dictionaries via residual rank-one pursuit.

This only fits the fixed organizer molecular Gram. Resource scenario and
unchanged molecular word-kernel E2 are separate from any official score.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, solve
from scipy.optimize import linear_sum_assignment
from spectral_frames import density_spectrum, optimize_clusters, frame, chart_fit
from quantized_pursuit import read_target, quantize
from unlock_sixth import bill, official


def weighted_residual(pair, u, y):
    f = pair.feature(u)
    g = (u @ u.T)**2
    reg = 1e-12
    a = solve(g+reg*np.eye(len(u)), f @ y.T, assume_a='pos', check_finite=False).T
    return y-a@f, a


def gradient(pair, u, y):
    res, a = weighted_residual(pair,u,y)
    gpack = -2*a.T@res
    g = 2*np.einsum('bij,bj->bi',pair.unpack(gpack),u)
    val = float(np.vdot(res,res)+1e-12*np.vdot(a,a))
    return val, g - np.sum(g*u,axis=1,keepdims=True)*u


def optimize(pair,u,y,sweeps):
    out=u.copy()
    trace=[]
    ss=.1
    for _ in range(sweeps):
        val, g = gradient(pair,out,y)
        norm = np.linalg.norm(g,axis=1).max()
        trace.append(val)
        if norm<1e-12:break
        while ss>1e-7:
            u1=out-(ss/norm)*g
            u1/=np.linalg.norm(u1,axis=1,keepdims=True)
            rv,av=weighted_residual(pair,u1,y)
            score=float(np.vdot(rv,rv)+1e-12*np.vdot(av,av))
            if score < val:break
            ss*=.5
        if ss<1e-7:break
        assert score<=val
        out=u1
        ss=min(.16,ss*1.35)
    trace.append(gradient(pair,out,y)[0])
    return out,trace


def eigenatoms(mats, count=2):
    if not len(mats): return np.empty((0,mats.shape[-1]))
    ev, v = np.linalg.eigh(mats)
    inds=np.argsort(np.abs(ev),axis=1)[:,-count:]
    return np.take_along_axis(v,inds[:,None,:],axis=2).transpose(0,2,1).reshape(-1,mats.shape[-1])


def pursue(pair,y,b,nmix=4,support=None):
    # Transform the weighted left channel covariance rather than throwing
    # away its mixed modes. Residual y contains signed eigenmatrix entries.
    atoms=[]
    rows=np.empty((0,y.shape[1]))
    res=y.copy()
    for _ in range(b):
        top=np.argsort(np.linalg.norm(res,axis=1))[-min(4,len(res)):]
        _, v=eigh(res@res.T,check_finite=False)
        mixed=v[:,-min(nmix,len(v)):].T@res
        offer=eigenatoms(pair.unpack(np.vstack((res[top],mixed))))
        if support is not None and support < pair.n:
            keep = np.argsort(np.abs(offer),axis=1)[:,-support:]
            narrow = np.zeros_like(offer)
            np.put_along_axis(narrow,keep,np.take_along_axis(offer,keep,axis=1),axis=1)
            offer=narrow/np.linalg.norm(narrow,axis=1,keepdims=True)
        f=pair.feature(offer)
        r=f-(f@rows.T)@rows
        n2=np.sum(r*r,axis=1)
        gain=np.where(n2>1e-12,np.sum((r@res.T)**2,axis=1)/np.maximum(n2,1e-12),-np.inf)
        idx=int(np.argmax(gain))
        if not np.isfinite(gain[idx]):raise ValueError("dictionary could not add independent direction")
        q=r[idx]/np.sqrt(n2[idx])
        rows=np.vstack((rows,q))
        res-=(res@q)[:,None]*q
        atoms.append(offer[idx])
    return np.stack(atoms)


def reassign(pair,u,rows,g):
    # Score cross-group mode assignments by actual current packed-feature
    # coverage, not by density similarity. The new groups all have g slots.
    merit=[]
    for f in pair.feature(u):
        _,s,v=np.linalg.svd(f,full_matrices=False)
        q=v[s>max(1e-14,s[0]*2e-10)]
        merit.append(np.sum((rows@q.T)**2,axis=1))
    merit=np.stack(merit,axis=1)
    ids,slots=linear_sum_assignment(-np.repeat(merit,g,axis=1))
    if not np.array_equal(ids,np.arange(len(rows))): raise ValueError('incomplete assignment')
    labels=slots//g
    return np.stack([np.flatnonzero(labels==i) for i in range(len(u))])


def subspace_floor(t, f):
    # Thin QR retains all columns, intentionally granting extras if rank
    # deficient. This is a safe and occasionally loose span relaxation.
    u=np.linalg.qr(f.reshape(-1,t.shape[0]).T,mode='reduced')[0]
    h=u.T@(t@u)
    return float(np.sqrt(max(0.,np.vdot(t,t)-np.vdot(h,h))))


def main():
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument('s14',type=Path);q.add_argument('control',type=Path);q.add_argument('out',type=Path)
    q.add_argument('--groups',type=int,default=20);q.add_argument('--bases',type=int,default=31)
    q.add_argument('--channels',type=int,default=15);q.add_argument('--sweeps',type=int,default=3)
    q.add_argument('--gd',type=int,default=8)
    q.add_argument('--modes',nargs='+',default=['density','pursuit','vp'])
    q.add_argument('--skip-witness',action='store_true'); a=q.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    t,pair,edges=read_target(a.s14)
    with np.load(a.control,allow_pickle=False) as d:
        assert int(d['bits'])==6
        np.testing.assert_array_equal(edges,d['tree_edges'])
        one=d['actual'][:pair.n]
    vals,mats,dens,tail=density_spectrum(t,a.groups,a.channels,pair)
    sel=optimize_clusters(dens,(a.groups,a.channels),vals)
    s=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
    yy=mats[:,pair.i,pair.j]*pair.d * vals[:,None]
    info=dict(shape=[a.groups,a.bases,a.channels],source_sha256=s(a.s14),control_sha256=s(a.control),
              unstructured_rank_tail_Ha=tail,groups=sel.tolist(),matched_sweeps=a.sweeps,arms=[])
    cached=None
    for mode in a.modes:
        vp=[]; local=sel
        if mode=='density':
            assert a.bases==31
            u=np.stack([frame(mats,vals,dens,g) for g in sel])
        elif mode in ('pursuit','vp'):
            if cached is None:
                cached=np.stack([pursue(pair,yy[g],a.bases) for g in sel])
            u=cached
            if mode=='vp':
                pairs=[optimize(pair,u0,yy[g],a.gd) for u0,g in zip(u,sel,strict=True)]
                u=np.stack([z[0] for z in pairs])
                vp=[z[1] for z in pairs]
        elif mode=='realign':
            if cached is None:
                cached=np.stack([pursue(pair,yy[g],a.bases) for g in sel])
            local=reassign(pair,cached,yy,a.channels)
            first=np.stack([pursue(pair,yy[g],a.bases) for g in local])
            pairs=[optimize(pair,u0,yy[g],a.gd) for u0,g in zip(first,local,strict=True)]
            u=np.stack([z[0] for z in pairs]);vp=[z[1] for z in pairs]
        elif mode.startswith('sparse'):
            support=int(mode.removeprefix('sparse'))
            u=np.stack([pursue(pair,yy[g],a.bases,support=support) for g in sel])
        else:
            raise ValueError(mode)
        f=pair.feature(u)
        cf=subspace_floor(t,f)
        _,ct,xc=chart_fit(t,f,a.channels,a.sweeps)
        print(mode,'continuous',ct[-1], 'floor',cf,flush=True)
        words,uq=quantize(u.reshape(-1,pair.n),edges,6)
        uq=uq.reshape(u.shape)
        table=np.concatenate((one,words))
        z=pair.feature(uq)
        bf=subspace_floor(t,z)
        w,bt,xq=chart_fit(t,z,a.channels,a.sweeps)
        e,ucheck=official(table,w,pair,edges,a.bases)
        np.testing.assert_allclose(e,bt[-1],atol=2e-8,rtol=0.)
        np.testing.assert_allclose(ucheck,uq,atol=5e-14,rtol=0.)
        dst=a.out/(mode+'.npz')
        np.savez_compressed(dst,bits=6,actual=table,u=uq,w=w,tree_edges=edges,
                            words=words.reshape(a.groups,a.bases,-1))
        cards=bill(table,w.shape)
        wtn=None
        if not a.skip_witness:
            from group_witness import witness
            ws=witness(t,z,4)
            wtn=dict(group_aware_floor_Ha=ws['combined_floor_Ha'],best=ws['best'])
        card=min(cards,key=lambda x:x['proxy_lambda52'])
        info['arms'].append(dict(mode=mode,continuous_trace_Ha=ct,continuous_span_floor_Ha=cf,
            official_word_E2_Ha=e,word_trace_Ha=bt,word_span_floor_Ha=bf,
            group_witness=wtn,archive_sha256=s(dst),resources=cards,assignment=local.tolist() if mode=='realign' else None,
            assembled_rank_continuous=int(np.linalg.matrix_rank(xc,tol=1e-8)),
            assembled_rank_b6=int(np.linalg.matrix_rank(xq,tol=1e-8)),
            assignment_weighted_residual_Ha2=float(sum(gradient(pair,u0,yy[g])[0] for u0,g in zip(u,local,strict=True))),
            variable_projection_traces_Ha2=vp))
        (a.out/'receipt.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
        print(mode,'E2',e,'span floor',bf,'group floor',wtn and wtn['group_aware_floor_Ha'],
              'J',card['J'],'T',card['angle_T_pass'],'proxy',card['proxy_lambda52'],flush=True)
if __name__=='__main__':
    main()
