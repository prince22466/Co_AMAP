"""Multi-row FeMoCo search with whole-group residual and old-witness compressions."""
from __future__ import annotations
import argparse
import json

from pathlib import Path
import numpy as np
from scipy.linalg import eigh, eigvalsh
from scipy.optimize import linear_sum_assignment
from quantized_pursuit import read_target, quantize, fit_block
from core_response_assign import core_basis
from diverse_cohort import spectrum_basis, physical_seeds, extras_for_slots
from unlock_sixth import orbit, official, bill, sha
from reuse_cut import build


def sym(x):
    return (x+x.T)*.5


def kernel(x, h, c):
    z=eigvalsh(sym(x.T@h@x),subset_by_index=(max(0,x.shape[1]-c),x.shape[1]-1),
               check_finite=False)
    return float(np.sum(np.maximum(z,0.)**2))


def slate(f,x,tminus,witness,mode,pair,edges,n,active,beam,k,eta,fixed_words,retain):
    s=len(f)-n
    protect=core_basis(f,x,s)
    slots=np.setdiff1d(np.arange(len(f)),protect)
    q=spectrum_basis(f[protect])
    if q.shape[1]!=s: return slots,[]
    choices=[]
    residual,_=physical_seeds(tminus,q,pair,k)
    choices.append(residual)
    if mode=="witness":
        # Replace half the equal-size iteration pool with Ritz lifts of the
        # cached witness itself. These depend on whole-core couplings.
        wider,_=physical_seeds(witness,q,pair,k)
        choices=[residual[::2],wider[::2]]
    phys=np.concatenate(choices,axis=0)
    z,_=quantize(np.concatenate((phys,-phys),axis=0),edges,6)
    count=len(phys)
    data=z[:count]
    ff0=pair.feature(orbit(data,edges))
    ii=np.sort(np.unique(np.round(ff0,13),axis=0,return_index=True)[1])
    owned=np.max(np.abs(ff0[ii]@f.T),axis=1)>1-5e-14
    ii=ii[~owned]
    new=ff0[ii]
    if len(new)<n:return slots,[]
    words=np.stack((z[ii],z[ii+count]),axis=1)
    np.testing.assert_allclose(new,pair.feature(orbit(z[ii+count],edges)),atol=2e-14)
    if retain:
        oldwords=fixed_words[slots]
        words=np.concatenate((words,np.repeat(oldwords[:,None,:],2,axis=1)),axis=0)
        new=np.concatenate((new,f[slots]))
    # Work in one maximum-rank span of retained core and all offered
    # Veronese rows. Candidate-specific Gram-Schmidt resolves correlations.
    span=spectrum_basis(np.vstack((f[protect],new)))
    orig=f[protect]@span
    ff=new@span
    q=spectrum_basis(orig)
    h=sym(span.T@(tminus@span))
    zmat=sym(span.T@(witness@span))
    baseq=spectrum_basis(f)
    basegain=kernel(baseq,tminus,c=active)
    baseleak=max(0.,float(eigvalsh(sym(baseq.T@(witness@baseq)),check_finite=False)[-1]))
    initial=((),q,basegain,baseleak)
    partial=[initial]
    for depth in range(n):
        best={}
        for inds,matrix,_,_ in partial:
            vec=ff-(ff@matrix)@matrix.T
            dn=np.linalg.norm(vec,axis=1)
            for i in np.flatnonzero(dn>1.e-7):
                nextids=tuple(sorted((*inds,int(i))))
                if nextids in best: continue
                m=np.column_stack((matrix,vec[i]/dn[i]))
                gain=kernel(m,h,c=active)
                leak=max(0.,float(eigvalsh(sym(m.T@zmat@m),check_finite=False,
                                            subset_by_index=(m.shape[1]-1,m.shape[1]-1))[-1]))
                combined=gain-basegain
                # Marginal witness escape is measured on the entire new
                # group projector, never summed over independent row scores.
                if mode=="witness":
                    combined+=eta*(leak*leak-baseleak*baseleak)
                best[nextids]=(combined,nextids,m,gain,leak)
        vals=sorted(best.values(),key=lambda z:z[0],reverse=True)[:beam]
        partial=[z[1:] for z in vals]
    opts=[]
    enc,dist=extras_for_slots(words,fixed_words[slots],edges)
    for ids,_,gain,leak in partial:
        if gain<=basegain+1.e-10:continue
        row,col=linear_sum_assignment(dist[:,ids])
        assert np.array_equal(row,np.arange(n))
        owned=np.asarray(ids,dtype=int)[col]
        rw=enc[np.arange(n),owned]
        opts.append((gain-basegain,leak,baseleak,rw,new[owned]))
    return slots,opts


def arm(t,pair,edges,w0,words0,witness,mode,a):
    r,b,c=w0.shape
    live=words0.copy()
    w=w0.copy()
    f=pair.feature(orbit(words0[pair.n:],edges)).reshape(r,b,-1)
    x=w.transpose(0,2,1)@f
    residual=t-x.reshape(r*c,-1).T@x.reshape(r*c,-1)
    stock=lambda arr:bill(arr,w.shape,js=(8,))[0]
    saved=stock(live)
    log=[]
    for g in range(r):
        old=x[g].copy()
        tminus=residual+old.T@old
        _,wa,xa=fit_block(tminus,f[g],c)
        xa=np.pad(xa,((0,c-len(xa)),(0,0)))
        src=live[pair.n+g*b:pair.n+(g+1)*b]
        row=dict(group=g,accepted=False)
        if mode!="frozen":
            slots,choices=slate(f[g],old,tminus,witness,mode,pair,edges,a.rows,c,a.beam,a.width,a.weight,src,a.retain)
            row["proposals"]=len(choices)
            row["rejected_stock_T"]=[]
            for gain,leak,oldleak,wr,ff in choices:
                p=live.copy()
                p[pair.n+g*b+slots]=wr
                billp=stock(p)
                if billp["angle_T_pass"]>a.stock:
                    row["rejected_stock_T"].append(billp["angle_T_pass"])
                    continue
                newfeatures=f[g].copy()
                newfeatures[slots]=ff
                _,wb,xb=fit_block(tminus,newfeatures,c)
                xb=np.pad(xb,((0,c-len(xb)),(0,0)))
                merit=lambda z: 2.*np.sum((z@tminus)*z)-np.square(z@z.T).sum()
                verified=merit(xb)-merit(xa)
                np.testing.assert_allclose(verified,gain,atol=1.e-8,rtol=1.e-5)
                live=p
                saved=billp
                f[g]=newfeatures
                wa,xa=wb,xb
                row.update(accepted=True,slots=slots.tolist(),gain_Ha_squared=gain,
                           whole_group_prior_Ha=oldleak,whole_group_after_Ha=leak,
                           stock_T=billp["angle_T_pass"])
                break
        w[g],x[g]=wa,xa
        residual=tminus-xa.T@xa
        row["E2_Ha"]=float(np.linalg.norm(residual))
        log.append(row)
        print(mode,row,flush=True)
    path=a.out/f"{mode}.npz"
    decoded=orbit(live[pair.n:],edges).reshape(r,b,-1)
    err,official_decoded=official(live,w,pair,edges,b)
    np.testing.assert_allclose(decoded,official_decoded,atol=2e-14)
    np.testing.assert_allclose(err,log[-1]["E2_Ha"],atol=2.e-8)
    np.savez_compressed(path,actual=live,u=decoded,w=w,tree_edges=edges,bits=6,
                        words=live[pair.n:].reshape(r,b,-1))
    return dict(archive_sha256=sha(path),E2_Ha=err,stock=saved,visits=log,
                fitted_rank=int(np.linalg.matrix_rank(x.reshape(r*c,-1),tol=1.e-8)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("archive",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--rows",type=int,default=4);p.add_argument("--beam",type=int,default=5)
    p.add_argument("--width",type=int,default=5);p.add_argument("--weight",type=float,default=.4)
    p.add_argument("--stock",type=int,default=1355);p.add_argument("--sweeps",type=int,default=12)
    p.add_argument("--arms",nargs="+",default=["frozen","gain","witness"])
    p.add_argument("--retain",action="store_true",help="allow incumbents among the searched four slots")
    a=p.parse_args()
    t,pair,edges=read_target(a.s14)
    with np.load(a.archive,allow_pickle=False) as d:w,words=d["w"],d["actual"]
    assert np.all(words<64)
    r,b,c=w.shape
    f=pair.feature(orbit(words[pair.n:],edges)).reshape(r,b,-1)
    u,X,inner,norm,shift=build(t,f,a.sweeps)
    witness=sym(t-(u@X)@u.T)
    print("prepared",inner,norm,shift,flush=True)
    a.out.mkdir(parents=True,exist_ok=True)
    result=dict(source_sha256=sha(a.s14),input_sha256=sha(a.archive),shape=w.shape,
                options={k:v for k,v in vars(a).items() if not isinstance(v,Path)},
                witness_inner=inner,witness_norm=norm,shift=shift,arms={})
    for mode in a.arms:
        result["arms"][mode]=arm(t,pair,edges,w,words,witness,mode,a)
        (a.out/"receipt.json").write_text(json.dumps(result,indent=2)+"\n")
        print(mode,result["arms"][mode]["E2_Ha"],flush=True)

if __name__=="__main__":
    main()
