"""Dense shared-cluster polarization frames for fixed FeMoCo; no verifier changes."""
import argparse, json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment
from quantized_pursuit import read_target, quantize, fit_block
from unlock_sixth import bill, emit, official, sha

def optimize_clusters(density, caps, mode_lambda, rounds=6):
    """Balanced density-affinity clusters; exactly fixed size/capacity."""
    r, n = caps
    nz=np.linalg.norm(density,axis=1)
    if np.any(nz<=0):
        raise ValueError("zero channel density")
    f=density/nz[:,None]
    seeds=[0]
    mind=1-f@f[0]
    for _ in range(1,r):
        mind[seeds]=-np.inf
        pick=int(np.argmax(mind*np.sqrt(mode_lambda/mode_lambda[0])**0.25))
        seeds.append(pick)
        mind=np.minimum(mind,1-f@f[pick])
    centers=f[seeds].copy()
    old=None; weights=(mode_lambda/mode_lambda[0])**0.25
    for _ in range(rounds):
        merit=f@centers.T
        _,slots=linear_sum_assignment(-np.repeat(merit * weights[:,None],n,axis=1))
        labels=slots//n
        if old is not None and np.array_equal(old,labels): break
        for g in range(r):
            new=(weights[labels==g,None]*f[labels==g]).sum(axis=0)
            centers[g]=new/np.linalg.norm(new)
        old=labels
    out=np.stack([np.flatnonzero(labels==g) for g in range(r)])
    return out[np.argsort(out.min(axis=1),kind="stable")]

def polarization(v):
    diag=v.T
    i,j=np.tril_indices(v.shape[1],-1)
    return np.concatenate([diag,(diag[i]+diag[j])/np.sqrt(2.)])

def frame(mats, values, density, sel, p=7):
    n=len(mats[0])
    weights=values[sel] ** 0.65
    d=(weights @ density[sel]).reshape(n,n)
    _,v=eigh(d,check_finite=False)
    v=v[:,-p:][:,::-1]; u=polarization(v)
    # Companion rows polarize a strong in-frame direction against a new
    # eigenvector of the discarded subspace to allow off-frame coupling.
    for j in range(3):
        q,s=v[:,j], v[:,p-1] if j==0 else v[:,j+1]
        m=mats[sel[j]]
        z=m@q; z-=v@(v.T@z)
        if np.linalg.norm(z)<=1e-10:
            z=m@s; z-=v@(v.T@z)
        if np.linalg.norm(z)<=1e-10:
            vec=np.eye(n)[np.argmax(1-np.sum(v*v,axis=1))]; z=vec-v@(v.T@vec)
        z/=np.linalg.norm(z)
        u=np.vstack((u,(q+z)/np.sqrt(2)))
    return u

def chart_fit(t,f,cap,sweeps):
    r,b,n=f.shape
    d=[];v=[]
    for y in f:
        l,s,q=np.linalg.svd(y,full_matrices=False)
        good=s>max(s[0]*2e-10,1e-14)
        q=q[good]
        d.append(l[:,good]/s[good]);v.append(q)
    sizes=np.cumsum([0]+[len(q) for q in v])
    sl=[slice(a,b) for a,b in zip(sizes[:-1],sizes[1:])]
    q=np.concatenate(v,axis=0)
    add=q@q.T; base=q@t@q.T
    z=np.zeros((r*cap,len(q)))
    tsq=float(np.vdot(t,t))
    trace=[]; w=np.zeros((r,b,cap))
    for k in range(sweeps):
        order=range(r) if k%2==0 else reversed(range(r))
        for g in order:
            rs=slice(g*cap,(g+1)*cap)
            sg=sl[g]
            z[rs]=0.
            zx=z@add[:,sg]
            val,vec=eigh(base[sg,sg]-zx.T@zx,check_finite=False)
            keep=np.flatnonzero(val>1e-13)[-cap:]
            y=(vec[:,keep]*np.sqrt(val[keep])).T
            z[rs,sg][:len(y)]=y
            w[g].fill(0.); w[g,:,:len(y)]=d[g]@y.T
        x=z@q
        loss=tsq-2*np.sum((z@base)*z)+np.square(x@x.T).sum()
        trace.append(float(np.linalg.norm(t-x.T@x) if loss<1.e-10*tsq else np.sqrt(loss)))
    assert np.all(np.diff(trace)<1e-7)
    zz=w.transpose(0,2,1)@f
    np.testing.assert_allclose(zz.reshape(x.shape),x,atol=2e-10)
    np.testing.assert_allclose(trace[-1],np.linalg.norm(t-x.T@x),rtol=0.,atol=1.e-9)
    return w, trace, x

def density_spectrum(t,r,c,pair):
    val,vec=eigh(t,subset_by_index=(len(t)-r*c,len(t)-1),check_finite=False,driver="evr")
    val,vec=val[::-1],vec[:,::-1]
    if val[-1]<=0: raise ValueError("not enough positive target channels")
    mats=pair.unpack(vec.T)
    density=(mats@mats).reshape(len(mats),-1)
    residual=np.sqrt(max(0,float(np.vdot(t,t))-np.square(val).sum()))
    return val,mats,density,residual

def result(t,pair,edges,one,u,labels,inp,nm,sweeps,c,out,check=False):
    r,b,_=u.shape
    q,ud=quantize(u.reshape(r*b,-1),edges,6)
    ud=ud.reshape(u.shape)
    uc=pair.feature(u)
    w0,cont_trace,x0=chart_fit(t,uc,c,sweeps)
    w,trace,x=chart_fit(t,pair.feature(ud),c,sweeps)
    a=np.concatenate((one,q))
    e2,uu=official(a,w,pair,edges,b)
    np.testing.assert_allclose(ud,uu,atol=5e-14,rtol=0.)
    np.testing.assert_allclose(trace[-1],e2,atol=1.e-8)
    dst=out/(nm+'.npz')
    np.savez_compressed(dst,bits=6,actual=a,words=q.reshape(r,b,-1),tree_edges=edges,w=w,u=ud)
    cards=bill(a,(r,b,c))
    win=min(cards,key=lambda x:x['proxy_lambda52'])
    tbl=emit(a,win,out/(nm+'-exact'),check) if check else None
    data=dict(scope="fixed FeMoCo E2 only, no full verifier score",shape=[r,b,c],archive_sha256=sha(dst),
       fixed_one_body_from_sha256=sha(inp),matched_sweeps=sweeps,assignments=labels.tolist(),
       continuous_trace_ha=cont_trace,exact_b6_trace_ha=trace,official_word_E2_ha=e2,
       mean_orbital_angle_quantization_error=float(np.mean(np.arccos(np.clip(np.abs(np.sum(u*ud,axis=-1)),0,1.)))),
       mean_nonzero_orbital_support_continuous=float(np.mean(np.sum(np.abs(u)>1.e-10,axis=-1))),
       mean_nonzero_orbital_support_b6=float(np.mean(np.sum(np.abs(ud)>1.e-10,axis=-1))),
       continuous_assembled_rank=int(np.linalg.matrix_rank(x0,tol=1.e-8)),
       b6_assembled_rank=int(np.linalg.matrix_rank(x,tol=1.e-8)),
       resources=cards,best_resource_scenario=win,emitted_batches=tbl,exact_lookup="PASS" if check else "not run")
    (out/(nm+'.json')).write_text(json.dumps(data,indent=2)+'\n')
    print(nm,cont_trace,trace,win['angle_T_pass'],win['proxy_lambda52'],flush=True)
    return data

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path);p.add_argument('--incumbent',type=Path);p.add_argument('--out',type=Path)
    p.add_argument('--groups',type=int,default=20);p.add_argument('--channels',type=int,default=15)
    p.add_argument('--sweeps',type=int,default=4);p.add_argument('--check',action='store_true')
    a=p.parse_args()
    t,pair,edges=read_target(a.source)
    with np.load(a.incumbent,allow_pickle=False) as d:
        one=d['actual'][:pair.n]
        assert int(d['bits'])==6
        np.testing.assert_array_equal(edges,d['tree_edges'])
    a.out.mkdir(parents=True,exist_ok=True)
    r,c=a.groups,a.channels
    vals,mats,dens,tail=density_spectrum(t,r,c,pair)
    print("unstructured positive rank tail",tail,flush=True)
    info=dict(baseline_sha256=sha(a.source),unstructured_positive_rank=r*c,unstructured_tail_ha=tail)
    (a.out/'spectrum.json').write_text(json.dumps(info,indent=2)+'\n')
    settings=[('bands',np.arange(r*c).reshape(r,c)),('affinity',optimize_clusters(dens,(r,c),vals))]
    for nm,labels in settings:
        u=np.stack([frame(mats,vals,dens,sel) for sel in labels])
        result(t,pair,edges,one,u,labels,a.incumbent,nm,a.sweeps,c,a.out,a.check)

if __name__=='__main__': main()
