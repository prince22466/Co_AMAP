"""Generate new, cheaply encoded b6 FeMoCo directions at protected row slots."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, svd
from core_response_assign import core_basis
from quantized_pursuit import read_target,fit_block
from unlock_sixth import orbit,official,bill,emit,sha
from group_witness import witness


def pad(x,c):
    return np.pad(x,((0,c-len(x)),(0,0)))


def gram(x):return x.T@x


def block_gain(h,c):
    l=eigh((h+h.T)*.5,check_finite=False,eigvals_only=True)
    return float(np.sum(np.maximum(l[-c:],0.)**2))


def shortlist(oldword,q,rq,pair,edges,mode,rng,edits,final_width,mask_offsets):
    """Offer one/two small low-bit XOR edits, favor missing-side residual response."""
    base=np.asarray(oldword)
    p=len(base)
    offsets=np.array(mask_offsets,dtype=np.int64)
    cols=np.repeat(np.arange(p),len(offsets))
    xor=np.tile(offsets,p)
    one=np.tile(base,(len(cols),1))
    one[np.arange(len(cols)),cols]^=xor
    def select(words,k):
        f=pair.feature(orbit(words,edges))
        projection=f@q
        z=f-projection@q.T
        n2=np.einsum('ij,ij->i',z,z)
        if mode=='guided':
            cross=z@rq
            merit=np.einsum('ij,ij->i',cross,cross)/np.maximum(n2,1.e-14)
        else:
            merit=rng.random(len(n2))
        merit[(n2<1.e-10)|(np.sum(np.square(f-pair.feature(orbit(base[None],edges))),axis=1)<1.e-15)]=-np.inf
        # Tie-break on original position; many native dominated options are exact ties.
        ix=np.argsort(-merit,kind='stable')
        ix=ix[np.isfinite(merit[ix])][:k]
        return words[ix]
    first=select(one,final_width)
    if edits==1 or not len(first): return first
    # Match the first-pass width, then reopen only branch-neighbors of the
    # best four single edits. No dense chart or geometry is quantized.
    second=np.repeat(first[:4],len(cols),axis=0)
    second[np.arange(len(second)),np.tile(cols,min(4,len(first)))]^=np.tile(xor,min(4,len(first)))
    pool=np.unique(np.concatenate([first,second]),axis=0)
    nchange=np.count_nonzero(pool!=base,axis=1)
    return select(pool[nchange>0],final_width)


def examine(g, seed, features, res, x, positions, pair, edges, c, mode, rng, edits, shortlist_width, mask_offsets):
    """Match the exact optimal PSD rank-c block to a frozen-row refit."""
    orig=features[g]
    residual=res+gram(x[g])
    _,basew,basez=fit_block(residual,orig,c)
    _,sv,v=svd(orig,full_matrices=False,check_finite=False)
    qr=v[sv>max(sv[0]*2e-10,1.e-14)].T
    bound0=block_gain(qr.T@(residual@qr),c)
    records=[]
    for slot in positions:
        spare=np.delete(orig,slot,axis=0)
        _,s,v=svd(spare,full_matrices=False,check_finite=False)
        q=v[s>max(s[0]*2e-10,1.e-14)].T
        rq=residual@q
        core=q.T@rq
        words=shortlist(seed[slot],q,rq,pair,edges,mode,rng,edits,shortlist_width,mask_offsets)
        if not len(words):continue
        f=pair.feature(orbit(words,edges))
        z=f-(f@q)@q.T
        n2=np.einsum('ij,ij->i',z,z)
        useful=n2>1.e-10
        words,f,z,n2=words[useful],f[useful],z[useful],n2[useful]
        vec=z/np.sqrt(n2)[:,None]
        # All candidate complements p have p⊥Q. Only the small extended
        # compression [[Q'RQ,Q'Rp],[p'RQ,p'Rp]] is needed.
        diag=np.einsum('ij,ij->i',vec@residual,vec)
        cross=vec@rq
        small=np.zeros((len(words),len(core)+1,len(core)+1))
        small[:,:-1,:-1]=core
        small[:,-1,:-1]=small[:,:-1,-1]=cross
        small[:,-1,-1]=diag
        for word,newf,compressed in zip(words,f,small):
            margin=block_gain(compressed,c)-bound0
            if margin>2.e-10:
                records.append((float(margin),int(slot),word,newf))
    return residual,basew,pad(basez,c), sorted(records,key=lambda a:-a[0])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('archive',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--library',nargs='*',type=Path,default=[])
    p.add_argument('--sweeps',type=int,default=1);p.add_argument('--core',type=int,default=27)
    p.add_argument('--edits',type=int,default=1);p.add_argument('--offers',type=int,default=10)
    p.add_argument('--cost-slack',type=int,default=0);p.add_argument('--mode',choices=['guided','random'],default='guided')
    p.add_argument('--offsets',nargs="+",type=int,default=[1,2,3,4,8]);
    p.add_argument('--check',action='store_true');p.add_argument('--witness-sweeps',type=int,default=8)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    t,pair,edges=read_target(a.source)
    with np.load(a.archive,allow_pickle=False) as dat:d=dict(dat)
    init,pw=d['actual'].copy(),d['w'].copy()
    assert int(d['bits'])==6
    np.testing.assert_array_equal(edges,d['tree_edges'])
    r,b,c=pw.shape
    n=pair.n
    lib=[]
    for f in a.library:
        with np.load(f,allow_pickle=False) as cand:
            np.testing.assert_array_equal(edges,cand['tree_edges'])
            assert int(cand['bits'])==6
            lib.append(cand['actual'][n:])
    library=orbit(np.unique(np.concatenate(lib),axis=0),edges) if lib else np.zeros((0,n))
    f=pair.feature(orbit(init[n:],edges)).reshape(r,b,-1)
    x=pw.transpose(0,2,1)@f
    R=t.copy()
    for z in x:R-=gram(z)
    frozen=pw.copy();xf=x.copy();Rf=R.copy()
    words=init.copy()
    rng=np.random.default_rng(814035)
    matched=[]
    start=float(np.linalg.norm(R))
    start_cards=bill(init,pw.shape,js=(8,))
    budget=start_cards[0]['cap_at_lambda52']
    for ix in range(a.sweeps):
        for g in (range(r) if ix%2==0 else reversed(range(r))):
            lo=n+g*b
            seed=words[lo:lo+b].copy()
            core=core_basis(f[g],x[g],a.core)
            slots=np.setdiff1d(np.arange(b),core)
            res,basew,basez,opts=examine(g,seed,f,R,x,slots,pair,edges,c,
                                             a.mode,rng,a.edits,a.offers,a.offsets)
            wnow,znow=basew,basez
            selected=None;over_cost=0;in_previous_library=0
            for margin,slot,patch,v in opts[:a.offers]:
                # No immediately available "new" benefit can reuse the old
                # finite physical library, modulo orbital sign.
                if len(library) and np.max(np.abs(library@orbit(patch[None],edges)[0]))>1-2.e-13:
                    in_previous_library+=1; continue
                actual=words.copy(); actual[lo+slot]=patch
                card=bill(actual,pw.shape,js=(8,))[0]
                if card['angle_T_pass']>budget-a.cost_slack or card['angle_width']>128:
                    over_cost+=1; continue
                candf=f[g].copy();candf[slot]=v
                _,wt,zt=fit_block(res,candf,c)
                zt=pad(zt,c)
                merit=lambda z: 2.*np.sum((z@res)*z)-np.square(z@z.T).sum()
                gain=float(merit(zt)-merit(basez))
                np.testing.assert_allclose(gain,margin,atol=2.e-9,rtol=3.e-6)
                if gain<=2.e-10:continue
                selected=dict(slot=slot,changed_cols=np.flatnonzero(seed[slot]!=patch).tolist(),
                              exact_squared_E2_gain=gain,J8_T=card['angle_T_pass'])
                wnow,znow=wt,zt
                f[g]=candf;words=actual
                break
            pw[g],x[g]=wnow,znow
            R=res-gram(znow)
            # Same group visits/order, including all groups where geometry
            # was rejected, and the same exact PSD solver on frozen words.
            fbase=pair.feature(orbit(init[lo:lo+b],edges))
            rc=Rf+gram(xf[g])
            _,frozen[g],xc=fit_block(rc,fbase,c)
            xf[g]=pad(xc,c)
            Rf=rc-gram(xf[g])
            rec=dict(sweep=ix,group=g,offers=len(opts),cap_reject=over_cost,old_library_reject=in_previous_library,
                     selected=selected,trial_E2=float(np.linalg.norm(R)),frozen_E2=float(np.linalg.norm(Rf)))
            matched.append(rec)
            print(json.dumps(rec),flush=True)
    out=dict(scope='fixed FeMoCo word-only chemistry and lookup, not a full official score',
             source_sha256=sha(a.source),input_sha256=sha(a.archive),library_sha256=[sha(x) for x in a.library],
             shape=[r,b,c],core_width=a.core,sweeps=a.sweeps,max_angle_edits=a.edits,mode=a.mode,offsets=a.offsets,
             initial_E2_Ha=start,initial_exact_bills=start_cards,trace=matched,products={})
    for nm,actual,w in [('frozen',init,frozen),('new',words,pw)]:
        v,u=official(actual,w,pair,edges,b)
        np.testing.assert_allclose(v,np.linalg.norm(Rf if nm=='frozen' else R),rtol=0.,atol=3.e-9)
        ff=pair.feature(u)
        low=witness(t,ff,a.witness_sweeps)
        rank=int(np.linalg.matrix_rank((w.transpose(0,2,1)@ff).reshape(r*c,-1),tol=1.e-8))
        path=a.out/f'{nm}.npz'
        np.savez_compressed(path,actual=actual,u=u,w=w,bits=6,tree_edges=edges,
                            words=actual[n:].reshape(r,b,-1))
        out['products'][nm]=dict(E2_Ha=v,group_floor_Ha=low['combined_floor_Ha'],rank=rank,
                                 cards=bill(actual,w.shape),sha256=sha(path))
    assert np.array_equal(words[:n],init[:n])
    vn=out['products']['new']
    vn['changed_rows']=int(np.count_nonzero(np.any(words!=init,axis=1)))
    vn['changed_words']=int(np.count_nonzero(words!=init))
    if a.check:
        card=next(x for x in vn['cards'] if x['J']==8)
        vn['exact_j8_emit']=emit(words,card,a.out/'exact-j8',True)
    (a.out/'receipt.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out['products'],flush=True)
def selftest():
    from quantized_pursuit import PairBasis
    edges=np.column_stack([np.zeros(4,dtype=np.int64),np.arange(1,5)])
    pair=PairBasis(5)
    rng=np.random.default_rng(42)
    a=rng.integers(0,64,(1,6,4))
    f=pair.feature(orbit(a.reshape(-1,4),edges)).reshape(1,6,-1)
    target=pair.feature(orbit(rng.integers(0,64,(12,4)),edges))
    target=target.T@target
    _,w,z=fit_block(target,f[0],3)
    x=pad(z,3)[None]
    res=target-gram(x[0])
    chk,w0,z0,responses=examine(0,a[0],f,res,x,[1,3],pair,edges,3,'guided',rng,2,12,[1,2,3,4,8])
    np.testing.assert_allclose(chk,target)
    assert responses
    merit=lambda z: 2.*np.sum((z@target)*z)-np.square(z@z.T).sum()
    for gain,slot,word,newf in responses:
        c=f[0].copy();c[slot]=newf
        _,_,x1=fit_block(target,c,3)
        np.testing.assert_allclose(gain,merit(x1)-merit(z0),atol=2.e-12)
    print("PASS: missing-side shortlist, matched PSD gain and exact one-direction compression")
if __name__=='__main__':
    import sys
    if sys.argv[1:]==["--test"]:
        selftest()
    else:
        main()
