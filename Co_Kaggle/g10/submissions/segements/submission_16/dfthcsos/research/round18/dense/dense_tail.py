"""Fixed FeMoCo b6: residual-gradient tails beyond canonically sparse orbitals."""
import argparse, json
from pathlib import Path
import numpy as np
from dead_branch_completion import dead_mask
from quantized_pursuit import read_target, fit_block, quantize
from unlock_sixth import bill, emit, official, orbit, sha

def row_gains(df,s,a,res):
    """Fixed-weight merit of each independent single-row replacement."""
    nd=np.einsum('ij,ij->i',df,df)
    ns=np.einsum('ij,ij->i',s,s)
    dot=np.einsum('ij,ij->i',df,s)
    r=df@res
    drift=2*ns*nd+2*dot**2+4*a*dot*nd+a*a*nd*nd
    return 4*np.einsum('ij,ij->i',r,s)+2*a*np.einsum('ij,ij->i',r,df)-drift

def build_proposals(old, u, f, wb, z, res, pair, edges, arm):
    # For F=pack(uu^T), d/du <h,F> = 2 unpack(h)u.
    # G is the residual projected onto the fitted channel coefficient.
    s=wb@z
    h=s@res
    g=np.einsum('ijk,ik->ij',pair.unpack(h),u)
    g[np.abs(u)>1e-10]=0.        # Only add genuinely new physical tails.
    order=np.argsort(-np.abs(g),axis=1,kind='stable')
    vec=[]
    owner=np.arange(len(u))
    for k in ((4,7) if arm=='dense' else (1,2)):
        axis=order[:,:k]
        tail=np.zeros_like(u)
        tail[owner[:,None],axis]=g[owner[:,None],axis]
        nrm=np.linalg.norm(tail,axis=1)
        tail/=np.maximum(nrm,1.e-30)[:,None]
        for ang in (.21,.38,.56):
            vec.append(u*np.cos(ang)+tail*np.sin(ang))
    vec=np.concatenate(vec)
    ids=np.tile(owner,len(vec)//len(u))
    norm=np.linalg.norm(vec,axis=1)
    vec/=np.maximum(norm,1e-30)[:,None]
    words=quantize(vec,edges,6)[0]
    # Dormant bits can carry the old, already-compiled word.
    words=np.where(dead_mask(words,edges,6),old[ids],words)
    uv=orbit(words,edges)
    n0=(np.abs(u[ids])>1e-10).sum(axis=1)
    n1=(np.abs(uv)>1e-10).sum(axis=1)
    keep=(n1>=5)&(n1>n0) if arm=='dense' else (n1>n0)&(n1<=n0+2)
    if not np.any(keep): return []
    ids,words,uv=ids[keep],words[keep],uv[keep]
    fv=pair.feature(uv)
    gain=row_gains(fv-f[ids],s[ids],np.einsum('ij,ij->i',wb[ids],wb[ids]),res)
    return [(int(ids[h]),words[h],uv[h],fv[h],float(gain[h])) for h in np.argsort(-gain,kind='stable')]

def feasible(cards):
    return [c for c in cards if c['angle_width']<=128 and c['angle_T_pass']<=c['cap_at_lambda52']]

def solve(a):
    t,pair,edges=read_target(a.source)
    with np.load(a.archive,allow_pickle=False) as dat:d=dict(dat)
    np.testing.assert_array_equal(edges,d['tree_edges'])
    actual=d['actual'].copy(); allw=d['w'].copy(); n=pair.n
    r,b,c=allw.shape; assert int(d['bits'])==6
    uu=orbit(actual[n:],edges).reshape(r,b,n)
    np.testing.assert_allclose(uu,d['u'],atol=5e-14,rtol=0.)
    f=pair.feature(uu)
    z=allw.transpose(0,2,1)@f
    res=t.copy()
    for x in z:res-=x.T@x
    ids=np.arange(n,len(actual)).reshape(r,b)
    hist=[dict(sweep=0,error_2_ha=float(np.linalg.norm(res)),resources=bill(actual,allw.shape))]
    support0=(np.abs(uu)>1.e-10).sum(axis=2)
    all_moves=[]
    for sw in range(a.sweeps):
        rejects=0; tested=0; probes=0; accepted=0
        for g in (range(r) if sw%2==0 else reversed(range(r))):
            res+=z[g].T@z[g]
            v,w,x=fit_block(res,f[g],c)
            if a.arm!='weights':
                after=res-x.T@x
                props=build_proposals(actual[ids[g]],uu[g],f[g],w,x,after,pair,edges,a.arm)
                probes+=len(props)
                shortlisted=[]
                for j,word,u,feat,sg in props[:a.offers]:
                    draft=f[g].copy(); draft[j]=feat
                    merit,nw,nx=fit_block(res,draft,c)
                    tested+=1
                    if merit>v+1.e-10:shortlisted.append((merit,j,word,u,feat,sg,nw,nx))
                choices=[]
                current_j8=next(p for p in bill(actual,allw.shape) if p['J']==8)['angle_T_pass'] if a.policy=='price' else 0
                for candidate in sorted(shortlisted,key=lambda v:-v[0]):
                    merit,j,word,u,feat,sg,nw,nx=candidate
                    old=actual[ids[g,j]].copy()
                    actual[ids[g,j]]=word
                    cards=bill(actual,allw.shape)
                    actual[ids[g,j]]=old
                    if not feasible(cards):
                        rejects+=1
                        continue
                    delta=next(p for p in cards if p['J']==8)['angle_T_pass']-current_j8
                    priority=(merit-v)/(1+max(delta,0)) if a.policy=='price' else merit-v
                    choices.append((priority,candidate,cards))
                    if a.policy=='gain':break
                if choices:
                    _,candidate,cards=max(choices,key=lambda p:p[0])
                    merit,j,word,u,feat,sg,nw,nx=candidate
                    actual[ids[g,j]]=word
                    f[g,j]=feat; uu[g,j]=u
                    all_moves.append(dict(group=g,row=j,sweep=sw+1,gain_Ha2=merit-v,
                                         fixed_weight_guess_Ha2=sg,physical_support=int((np.abs(u)>1.e-10).sum()),resources=cards))
                    w,x=nw,nx;accepted+=1
            allw[g]=w;z[g].fill(0.);z[g,:len(x)]=x
            res-=x.T@x
        e2=float(np.linalg.norm(res))
        assert e2<=hist[-1]['error_2_ha']+2e-10
        point=dict(sweep=sw+1,error_2_ha=e2,rows_screened=probes,exact_psd_trials=tested,accepted=accepted,
                   resource_rejects=rejects,resources=bill(actual,allw.shape))
        hist.append(point); print(a.arm,point,flush=True)
    np.testing.assert_array_equal(actual[:n],d['actual'][:n])
    e2,uv=official(actual,allw,pair,edges,b)
    np.testing.assert_allclose(e2,np.linalg.norm(res),atol=2e-10)
    np.testing.assert_allclose(uu,uv,atol=5e-14,rtol=0.)
    support1=(np.abs(uv)>1.e-10).sum(axis=2)
    z2=(allw.transpose(0,2,1)@pair.feature(uv)).reshape(r*c,-1)
    spec=np.linalg.svd(z2,compute_uv=False)
    rank={str(q):int((spec>spec[0]*q).sum()) for q in (1e-6,1e-9,1e-12)}
    a.out.mkdir(parents=True,exist_ok=True)
    dst=a.out/'diagnostic.npz'
    np.savez_compressed(dst,bits=6,actual=actual,u=uv,w=allw,tree_edges=edges,words=actual[n:].reshape(r,b,-1))
    cards=hist[-1]['resources']
    best=min(feasible(cards),key=lambda p:p['proxy_lambda52'])
    counts=emit(actual,best,a.out/'exact',a.check)
    rec=dict(scope='fixed FeMoCo E2, exact lookup only, not a full score',arm=a.arm,
             source_sha256=sha(a.source),input_sha256=sha(a.archive),archive_sha256=sha(dst),
             shape=[r,b,c],config=dict(sweeps=a.sweeps,offers=a.offers,policy=a.policy),trace=hist,E2_ha=e2,
             before_support_hist=np.bincount(support0.ravel()).tolist(),
             after_support_hist=np.bincount(support1.ravel()).tolist(),numerical_gram_rank=rank,
             accepted=all_moves,winning_lookup=best,emitted_counts=counts,
             dirty_word_check='PASS' if a.check else 'not_run')
    (a.out/'receipt.json').write_text(json.dumps(rec,indent=2)+'\n')
    print('FINAL',a.arm,e2,best['angle_T_pass'],rec['after_support_hist'],rank,flush=True)

def test():
    rng=np.random.default_rng(16)
    z=rng.normal(size=(4,9)); w=rng.normal(size=(8,4)); df=rng.normal(size=(8,9))
    res=rng.normal(size=(9,9)); res=(res+res.T)/2
    exact=[]
    for wi,d in zip(w,df):
        zp=z+wi[:,None]*d
        delta=zp.T@zp-z.T@z
        exact.append(np.vdot(res,res)-np.vdot(res-delta,res-delta))
    np.testing.assert_allclose(row_gains(df,w@z,np.square(w).sum(axis=1),res),exact,atol=5.e-13)
    print('PASS: batched single-row fixed-weight merit agrees with dense oracle')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path);p.add_argument('--archive',type=Path);p.add_argument('--out',type=Path)
    p.add_argument('--arm',choices=('weights','dense','sparse'),default='dense')
    p.add_argument('--sweeps',type=int,default=2);p.add_argument('--offers',type=int,default=6)
    p.add_argument('--policy',choices=('gain','price'),default='gain')
    p.add_argument('--check',action='store_true');p.add_argument('--test',action='store_true')
    a=p.parse_args()
    if a.test:test()
    else:solve(a)
