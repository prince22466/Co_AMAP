"""Fixed FeMoCo R27/B23/C12: support-aware b5 group reseeding."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from dfthcsos.verify import evaluate_words
from compact_cofit import first_words
from quantized_pursuit import read_target,fit_block,quantize
from early_templates import nearest_builder
from angle_gauge import gauge_words
from address_reseed import spectral_bank
from innovation import marginal_bank
from dead_branch_completion import dead_mask
from fixed_geometry_rank import cap_start,compile_bill
from union_floor import floor

def preserve_inactive(tab,old,edges,bits):
    """Copy the high branch only for rotations proved dead on the proposal."""
    dead=dead_mask(tab,edges,bits)
    new=np.where(dead,(tab&7)|(old&24),tab)
    return new,dead

def penalized_bank(u,y,b,n,penalty,channels=None):
    """Frobenius spectral marginal times an address-structure discount."""
    if channels is None and np.all(penalty==1):
        return marginal_bank(u,y,b,n,True)
    work=y.copy()
    norm=np.ones(len(u))
    coef=np.zeros((len(u),b))
    selected=np.full(b,-1,dtype=int)
    avail=np.ones(len(u),dtype=bool)
    z=np.zeros((b,y.shape[1]))
    for k in range(b):
        good=avail&(norm>1e-9)
        if not good.any():break
        v=work/np.sqrt(np.maximum(norm,1e-9))[:,None]
        energy=np.square(v).sum(axis=1)
        if channels is not None and k>=channels and channels<z.shape[1]:
            # Restrict the approximate PSD gain to the C best directions
            # already captured by the selected rows. With that projector
            # fixed, the rank-one change in squared norm is exact.
            lam,q=np.linalg.eigh(z[:k].T@z[:k])
            pq=np.square(v@q[:,-channels:])
            gain=(np.square(pq.sum(axis=1))+2*(pq@np.maximum(lam[-channels:],0.)))*penalty
        else:
            gain=(energy**2+2*np.square(v@z[:k].T).sum(axis=1))*penalty
        pick=int(np.argmax(np.where(good,gain,-np.inf))); j=pick//n
        selected[j]=pick; avail[j*n:(j+1)*n]=False
        z[k]=v[pick]
        gram=np.square(u@u[pick])-coef[:,:k]@coef[pick,:k]
        coef[:,k]=gram/np.sqrt(norm[pick])
        work-=coef[:,k,None]*z[k]
        norm-=coef[:,k]**2
    return np.where(selected>=0,selected,(np.arange(b)+1)*n-1)

def propose(old,res,pair,edges,project,ids,seed,args):
    b,length=old.shape
    atoms,y_basis=spectral_bank(res,pair,args.modes,args.atoms,seed)
    old_u=reconstruct_u_vectors(old/16,edges)
    raw=gauge_words(quantize(np.concatenate((atoms,old_u)),edges,5)[0],edges,5)[0]
    bank=np.concatenate((np.broadcast_to(raw,(b,*raw.shape)),old[:,None,:]),axis=1)
    n=bank.shape[1]
    bank=project(bank.reshape(-1,length),edges,5,[],np.repeat(ids,n))
    repeat=np.repeat(old,n,axis=0)
    if args.arm=="stock":
        u=reconstruct_u_vectors(bank/16,edges)
        return marginal_bank(u,pair.feature(u)@y_basis,b,n,True),bank,u,len(u)
    bank,dead=preserve_inactive(bank,repeat,edges,5)
    u=reconstruct_u_vectors(bank/16,edges)
    y=pair.feature(u)@y_basis
    if args.arm=="carry":
        choose=marginal_bank(u,y,b,n,True)
    else:
        past_dead=np.repeat(dead_mask(old,edges,5),n,axis=0)
        changes=np.count_nonzero(((bank^repeat)&24)!=0,axis=1)
        lost=np.count_nonzero(past_dead&~dead,axis=1)
        # Exact inactive slots are free coordinates in subsequent compilation.
        # Charge a lost free slot and the forced change of an active branch;
        # 32 charges reduce the heuristic merit by exp(-bias).
        penalty=np.exp(-args.bias*(changes+lost)/32)
        choose=penalized_bank(u,y,b,n,penalty,args.channels if args.arm=="rank-support" else None)
    return choose,bank,u,len(u)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def solve(args,t,pair,edges,d):
    bits=int(d["bits"]); mask=int(d["mask"]); tab=d["templates"]; original=d["actual"]
    assert bits==5 and mask==7
    n=pair.n
    words=d["words"].copy(); r,b,_=words.shape; c=args.channels
    u=reconstruct_u_vectors(words.reshape(-1,n-1)/16,edges).reshape(r,b,n)
    np.testing.assert_array_equal(words.reshape(-1,n-1),original[n:])
    f=pair.feature(u)
    w=np.stack([cap_start(fg,wg,c) for fg,wg in zip(f,d["w"])])
    x=w.transpose(0,2,1)@f
    res=t.copy()
    for block in x:res-=block.T@block
    trace=[float(np.linalg.norm(res))]; counts=[]; screened=0
    project=nearest_builder(tab,bits,mask)
    for s in range(args.sweeps):
        accepted=0
        for g in range(r):
            res+=x[g].T@x[g]
            z,ww,xx=fit_block(res,f[g],c)
            if args.arm!="weights":
                choose,bank,uu,nrow=propose(words[g],res,pair,edges,project,n+g*b+np.arange(b),
                                           args.seed+g+s*r,args)
                screened+=nrow
                nf=pair.feature(uu[choose])
                ng,nw,nx=fit_block(res,nf,c)
                if ng>z+1e-12:
                    words[g],u[g],f[g]=bank[choose],uu[choose],nf
                    ww,xx=nw,nx;accepted+=1
            w[g]=ww; x[g].fill(0.); x[g,:len(xx)]=xx
            res-=xx.T@xx
        trace.append(float(np.linalg.norm(res))); counts.append(accepted)
        assert trace[-1]<=trace[-2]+2e-10
        print(args.arm,s+1,trace[-1],accepted,flush=True)
    inputs,first=first_words(u,w,edges,bits)
    first,fd=preserve_inactive(project(first,edges,bits,[],np.arange(n)),original[:n],edges,bits)
    actual=np.concatenate((first,words.reshape(-1,n-1)))
    np.testing.assert_array_equal(actual&mask,tab)
    e2=evaluate_words(inputs,actual,edges,bits)["error_2"]
    np.testing.assert_allclose(e2,trace[-1],atol=2e-10)
    db=dead_mask(original,edges,bits); da=dead_mask(actual,edges,bits)
    args.out.mkdir(parents=True,exist_ok=False)
    archive=args.out/"diagnostic.npz"
    np.savez_compressed(archive,u=u,w=w,bits=bits,tree_edges=edges,words=words,actual=actual,
                        templates=tab,mask=mask)
    cards=[compile_bill(actual,bits,w.shape,j) for j in (7,9)]
    record=dict(scope="fixed FeMoCo E2 and exact emitted lookup, not a full score",arm=args.arm,
        archive_sha256=sha(archive),input_sha256=sha(args.archive),s14_sha256=sha(args.source),
        channels=c,sweeps=args.sweeps,seed=args.seed,modes=args.modes,atoms=args.atoms,bias=args.bias,
        E2_ha=e2,trace=trace,accepted_transactions=counts,screened_candidates=screened,resources=cards,
        inactive_start=int(db.sum()),inactive_final=int(da.sum()),
        seed_inactive_retained=int((da&db).sum()),
        word_changes=int((actual!=original).sum()),active_high_changes=int((((actual^original)&24)!=0)[~da].sum()))
    (args.out/"receipt.json").write_text(json.dumps(record,indent=2)+"\n")
    print(args.arm,e2,[(x["J"],x["angle_T_pass"]) for x in cards],flush=True)

def synthetic_test():
    e=np.array([[0,1],[1,2],[0,3]])
    cand=np.array([[0,0,2],[8,1,2],[9,1,2],[0,9,10]],dtype=int)
    old=np.array([[24,24,26],[24,25,26],[1,1,26],[24,1,2]],dtype=int)
    new,mask=preserve_inactive(cand,old,e,5)
    assert np.any(cand!=new)
    np.testing.assert_array_equal((cand!=new)&~mask,False)
    np.testing.assert_array_equal(new&7,cand&7)
    np.testing.assert_allclose(reconstruct_u_vectors(new/16,e),reconstruct_u_vectors(cand/16,e),atol=2e-14)
    print("PASS: copied high branch words are confined to inactive rotations, preserve low bits and decoded vectors.")
    rng=np.random.default_rng(3113)
    z=rng.standard_normal((16,13)); v=rng.standard_normal((16,13))
    lam,q=np.linalg.eigh(z.T@z); k=q[:,-12:]; a=k.T@z.T@z@k
    vv=v@k; p=vv**2
    approx=p.sum(axis=1)**2+2*p@lam[-12:]
    exact=np.linalg.norm(a[None,:,:]+vv[:,:,None]*vv[:,None,:],axis=(1,2))**2-np.linalg.norm(a)**2
    np.testing.assert_allclose(approx,exact,atol=2e-10)
    print("PASS: compressed rank-12 sketch gain agrees with explicit projected PSD update.")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path);p.add_argument("--archive",type=Path);p.add_argument("--out",type=Path)
    p.add_argument("--arm",choices=("weights","stock","carry","support","rank-support"),default="support")
    p.add_argument("--sweeps",type=int,default=2);p.add_argument("--seed",type=int,default=61317)
    p.add_argument("--channels",type=int,default=12);p.add_argument("--modes",type=int,default=13)
    p.add_argument("--atoms",type=int,default=5);p.add_argument("--bias",type=float,default=1.5)
    p.add_argument("--test",action="store_true");a=p.parse_args()
    if a.test:synthetic_test()
    else:
        t,pair,edges=read_target(a.source)
        with np.load(a.archive,allow_pickle=False) as dat:d=dict(dat)
        np.testing.assert_equal(edges,d["tree_edges"])
        solve(a,t,pair,edges,d)
