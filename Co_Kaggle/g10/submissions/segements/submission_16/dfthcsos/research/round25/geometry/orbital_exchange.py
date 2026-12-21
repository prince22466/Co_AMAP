"""Globally targeted finite-ray exchange with exact compressed PSD block screens."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, qr, norm
from scipy.sparse.linalg import eigsh
from quantized_pursuit import read_target,quantize
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from teacher_union import global_projection_floor, costs, word_e2
from coupled_retract import x_from,gram,group_obj,fit_local,pairing

def merge_bank(t,pair,u,w,bits,edges,seed=95):
    x=x_from(u,w,pair); re=t-gram(x)
    rng=np.random.default_rng(seed)
    ev,vec=eigsh(re,k=20,which="LA",v0=rng.standard_normal(len(re)),tol=1.e-7,maxiter=300)
    # Each residual chemical direction proposes physical polarization
    # eigenrays, including both signs of the orbital-matrix eigenvalues.
    rays=[]
    for h in pair.unpack(vec[:,::-1].T):
        a,b=eigh(h,check_finite=False)
        rays.extend(b[:,np.argsort(np.abs(a))[-9:]].T)
    words,decode=quantize(np.asarray(rays),edges,bits)
    f=pair.feature(decode)
    keep=np.sort(np.unique(np.round(f,12),axis=0,return_index=True)[1])
    return words[keep],decode[keep],f[keep]

def block_eval(h,f,c,full=False):
    a,b,v=np.linalg.svd(f,full_matrices=False)
    keep=b>max(2.e-10*b[0],1.e-14)
    a,b,v=a[:,keep],b[keep],v[keep]
    hb=v@h@v.T; hb=.5*(hb+hb.T)
    k=min(c,len(v))
    good=eigh(hb,eigvals_only=not full,check_finite=False,
                 subset_by_index=(len(v)-k,len(v)-1))
    if full:
        ev,vec=good
    else:
        ev=good
    ev=np.maximum(ev,0.)
    loss=-float(ev@ev)
    if not full:return loss
    w=(a/b)@(vec*np.sqrt(ev))
    pout=np.zeros((len(f),c));pout[:,:k]=w
    return loss,pout

def exchange(target,pair,words0,u0,w0,edges,bits,tab0,bank,swaps,sweeps,method):
    words_b,u_b,f_b=bank
    words=words0.copy();u=u0.copy();w=w0.copy();x=x_from(u,w,pair)
    r,b,c=w.shape;oldscore=word_e2(w,u,tab0,edges,bits)
    e=target-gram(x); order=[j for p in pairing(x,e) for j in p]
    trace=[]
    rng=np.random.default_rng(77)
    for g in order:
        e+=x[g].T@x[g]
        base=pair.feature(u[g])
        qq,_,_=np.linalg.svd(base.T,full_matrices=False)
        # Preselect with at least two physical gain terms: novelty-weighted
        # residual energy beyond Frobenius overlap, and residual coupling
        # with the group's own signed span.
        fproj=f_b-(f_b@qq)@qq.T
        n2=np.square(fproj).sum(axis=1)
        z=fproj@e
        num=np.square(z@qq).sum(axis=1)+.35*np.square(np.einsum("ni,ni->n",z,fproj))
        priority=np.divide(num,n2,out=np.full_like(num,-1.),where=n2>1.e-9)
        wants=np.flatnonzero(priority>=0)
        if method=="guided":
            take=wants[np.argsort(priority[wants],kind="stable")[-18:]]
        elif method=="random":
            take=np.sort(rng.choice(wants,min(18,len(wants)),replace=False))
        else:
            raise ValueError(method)
        mat=np.concatenate((base,f_b[take]))
        ref=qr(mat.T,mode="economic",check_finite=False)[0]
        fp=mat@ref; rr=ref.T@(e@ref)
        selected=np.arange(b)
        start=block_eval(rr,fp[selected],c)
        pre=group_obj(x[g],e)
        assert start<=pre+2.e-8
        cho=[]
        for _ in range(swaps):
            weak=[]
            for j in range(b):
                if selected[j]>=b: continue
                m=np.delete(selected,j)
                weak.append((block_eval(rr,fp[m],c),j))
            weak=sorted(weak)[:5]
            proposals=[]
            for _,j in weak:
                for k,donor in enumerate(take,start=b):
                    if k in selected: continue
                    test=selected.copy();test[j]=k
                    m=block_eval(rr,fp[test],c)
                    proposals.append((m,j,k,int(donor)))
            if not proposals:break
            score,j,k,d=min(proposals)
            if score>=start-1.e-12:break
            cho.append(dict(slot=j,bank_index=d,merit_gain=start-score))
            selected[j]=k;start=score
        opt,nw=block_eval(rr,fp[selected],c,full=True)
        for j,k in enumerate(selected):
            if k<b:
                assert j==k
                continue
            words[g,j]=words_b[take[k-b]]; u[g,j]=u_b[take[k-b]]
        w[g]=nw;x[g]=nw.T@pair.feature(u[g])
        assert abs(group_obj(x[g],e)-opt)<2.e-8
        e-=x[g].T@x[g]
        rec=dict(group=int(g),E2_Ha=float(norm(e)),selected=cho,group_change_sq=pre-opt)
        trace.append(rec);print(method,rec,flush=True)
    refits=[]
    for _ in range(sweeps):
        _,w,x=fit_local(u,w,target,pair,1)
        refits.append(float(norm(target-gram(x))))
    actual=np.concatenate((tab0[:pair.n],words.reshape(-1,len(edges))))
    exact=word_e2(w,u,actual,edges,bits)
    np.testing.assert_allclose(exact,refits[-1],atol=2.e-8,rtol=0.)
    return dict(u=u,w=w,bits=np.array(bits),actual=actual,words=words,tree_edges=edges), trace,refits,exact

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("source",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--swaps",type=int,default=2);p.add_argument("--sweeps",type=int,default=3)
    p.add_argument("--arms",nargs="+",default=("guided","random"))
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    t,pair,_=read_target(a.s14)
    d=dict(np.load(a.source,allow_pickle=False));u=d["u"];w=d["w"]; tab=d["actual"]
    n=pair.n;e=d["tree_edges"];bits=int(d["bits"])
    first=word_e2(w,u,tab,e,bits);bank=merge_bank(t,pair,u,w,bits,e)
    hf=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    result=dict(seed_sha256=hf(a.source),s14_sha256=hf(a.s14),scope=__doc__,initial_E2_Ha=first,
                bank_size=len(bank[0]),swaps=a.swaps,sweeps=a.sweeps,arms={})
    f=a.out/"receipt.json"
    print("bank",len(bank[0]),flush=True)
    for arm in a.arms:
        arr,trace,refits,err=exchange(t,pair,tab[n:].reshape(*w.shape[:2],-1),u,w,e,bits,tab,
                                     bank,a.swaps,a.sweeps,arm)
        lo=global_projection_floor(t,pair.feature(arr["u"]));ct=costs(arr["actual"],w.shape,bits)[:8]
        out=a.out/f"{arm}.npz";np.savez_compressed(out,**arr)
        result["arms"][arm]=dict(E2_Ha=err,trace=trace,refits=refits,output_sha256=hf(out),
                                  bounds={"union_Ha":lo},compiler=ct)
        f.write_text(json.dumps(result,indent=2)+"\n")
        print("final",arm,err,lo,ct[0],flush=True)

if __name__=="__main__":
    main()
