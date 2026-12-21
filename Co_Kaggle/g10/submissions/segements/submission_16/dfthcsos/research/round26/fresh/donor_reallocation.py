"""Reshape the fixed FeMoCo fit by redistributing dissolved teacher groups."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, norm
from quantized_pursuit import read_target, quantize, fit_block
from teacher_union import global_projection_floor, costs, word_e2
from union_retract import merit

PIN="592f96846c3eb8d1e8a2ae7c8eec126e6289cf3361dfb54f5fe459e70157a291"
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def select(cap,pool,z,k0,T,residual,x_other,C):
    # Local compressed residual exact, optional data reuse after adjoining one ray.
    Ft=pool@T
    E=Ft-(pool@x_other.T)@x_other
    orig=z@T-(z@x_other.T)@x_other
    used=[]
    notes=[]
    for _ in range(cap):
        h=z@orig.T
        outside=pool-(pool@z.T)@z
        ons=np.linalg.norm(outside,axis=1)
        coeff=pool@z.T
        eout=E-coeff@orig
        oo=outside/np.maximum(ons[:,None],1e-14)
        eo=eout/np.maximum(ons[:,None],1e-14)
        diag=np.einsum("nd,nd->n",oo,eo)
        mix=eo@z.T
        bound=2*np.square(mix).sum(axis=1)+np.square(np.maximum(diag,0.))
        bound[ons<1e-9]=-np.inf
        shortlist=np.argsort(bound)[-6:][::-1]
        H=np.empty((len(h)+1,len(h)+1))
        H[:-1,:-1]=(h+h.T)*.5
        win=(-np.inf,None)
        for i in shortlist:
            if not np.isfinite(bound[i]):
                continue
            H[:-1,-1]=H[-1,:-1]=mix[i]
            H[-1,-1]=diag[i]
            ev=eigh(H,subset_by_index=(max(0,len(H)-C),len(H)-1),eigvals_only=True,check_finite=False)
            capscore=float(np.square(np.maximum(ev,0.)).sum())
            if capscore>win[0]:
                win=(capscore,int(i))
        assert win[1] is not None
        i=win[1];used.append(i)
        z=np.vstack((z,oo[i]))
        orig=np.vstack((orig,eo[i]))
        notes.append((int(i),int(i<k0),win[0]))
    return np.asarray(used),notes

def refit(t,pair,u,w,sweeps):
    f=pair.feature(u)
    x=w.transpose(0,2,1)@f
    xx=x.reshape(-1,len(t))
    e=t-xx.T@xx; res=[float(norm(e))]
    for j in range(sweeps):
        for g in range(len(u)) if j%2==0 else reversed(range(len(u))):
            e+=x[g].T@x[g]
            val,ww,xnew=fit_block(e,f[g],w.shape[2])
            if val>merit(x[g],e)+1e-11:
                w[g]=ww
                x[g].fill(0.); x[g,:len(xnew)]=xnew
            e-=x[g].T@x[g]
        res.append(float(norm(e)))
    assert np.max(np.diff(res),initial=0.)<2e-8
    return w,res

def fit(t,pair,base,tree,bits,drop,B,C,mode,seed=835013):
    u,w,words=base
    orig_g,old_b,old_c=w.shape
    f=pair.feature(u)
    og=w.transpose(0,2,1)@f
    rr=[i for i in range(len(u)) if i not in drop]
    du=u[drop].reshape(-1,pair.n)
    rank_x=np.zeros((len(rr),C,len(t)))
    rank_x[:,:min(old_c,C)]=og[rr,:min(old_c,C)]
    dd=rank_x.reshape(-1,len(t))
    e=t-dd.T@dd
    notes=[];vs=[];ws=[];ds=[]
    # Most donor overlap first; controls keep the same visitation order.
    bank=pair.feature(du)
    overlap=[norm(og[g]@bank.T)**2 for g in rr]
    order=np.argsort(-np.asarray(overlap))
    order=order.tolist()
    rng=np.random.default_rng(seed)
    for k in order:
        g=rr[k]; xi=rank_x[k]
        other=rank_x.copy()
        other[k]=0
        other=other.reshape(-1,len(t))
        e+=xi.T@xi
        uc=u[g]
        orw=words[g]
        if B>old_b:
            novel=[]
            if mode=="mixed":
                # Residual action on the actual local fitted channel bundle.
                # This denominator only affects ordering of eigendirections.
                term=og[g]@e
                _,ss,V=np.linalg.svd(term,full_matrices=False)
                for v in V[:7]:
                    ev,vec=eigh(pair.unpack(v),check_finite=False)
                    for j in np.argsort(np.abs(ev))[-4:]:
                        novel.append(vec[:,j])
            if mode=="random":
                nr=rng.normal(size=(28,pair.n));nr/=np.linalg.norm(nr,axis=1,keepdims=True)
                novel=nr
            packed=np.vstack((du,novel)) if len(novel) else du
            qw,q=quantize(packed,tree,bits)
            full=pair.feature(q)
            q0=np.linalg.qr(f[g].T,mode="reduced")[0].T
            picked,diag=select(B-old_b,full,q0,len(du),t,e,other,C)
            uc=np.vstack((u[g],q[picked]))
            orw=np.vstack((words[g],qw[picked]))
        else:
            diag=[]
        win,wf,xn=fit_block(e,pair.feature(uc),C)
        old_merit=merit(xi,e)
        if win<old_merit-1e-10:
            wf=np.zeros((B,C)); wf[:old_b,:old_c]=w[g]
            xn=xi.copy()
        xi.fill(0.);xi[:len(xn)]=xn
        e-=xi.T@xi
        notes.append(dict(group=g,predecessor=k,admitted=diag,E2_Ha=float(norm(e))))
        vs.append((k,uc)); ws.append((k,wf)); ds.append((k,orw))
    sorted_arr=lambda a:np.asarray([v for _,v in sorted(a,key=lambda p:p[0])])
    return sorted_arr(vs),sorted_arr(ws),sorted_arr(ds),notes

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("seed",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--shape",type=int,nargs=3,default=[32,61,28])
    p.add_argument("--sweeps",type=int,default=5)
    p.add_argument("--modes",nargs="+",default=["donor","mixed"])
    p.add_argument("--extra-control",action="store_true")
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    assert sha(a.seed)==PIN
    t,pair,edges=read_target(a.s14)
    d=dict(np.load(a.seed,allow_pickle=False));u,w,bits=d["u"],d["w"],int(d["bits"])
    edges=d["tree_edges"];n=pair.n
    r,b,c=a.shape
    rr,bb,cc=w.shape
    words=d["actual"][n:].reshape(rr,bb,n-1)
    x=w.transpose(0,2,1)@pair.feature(u)
    gram=[float(norm(y@y.T)) for y in x]
    drop=np.argsort(gram)[:rr-r].tolist()
    result={}
    if a.extra_control:
        wc,trace=refit(t,pair,u,w.copy(),a.sweeps+1)
        result["frozen"]=dict(E2_Ha=word_e2(wc,u,d["actual"],edges,bits),trace=trace,shape=list(w.shape))
        print("frozen",result["frozen"],flush=True)
    for label in a.modes:
        uv,wv,ww,notes=fit(t,pair,(u,w,words),edges,bits,drop,b,c,label)
        fits,trace=refit(t,pair,uv,wv,a.sweeps)
        aw=np.concatenate((d["actual"][:n],ww.reshape(r*b,n-1)))
        se=word_e2(fits,uv,aw,edges,bits)
        assert abs(se-trace[-1])<2e-8
        lo=global_projection_floor(t,pair.feature(uv))
        px=costs(aw,fits.shape,bits)[0]
        dest=a.out/(label+".npz")
        np.savez_compressed(dest,u=uv,w=fits,tree_edges=edges,bits=bits,actual=aw,words=ww)
        result[label]=dict(E2_exact_Ha=se,trace=trace,shape=list(fits.shape),notes=notes,
             global_projection_floor_Ha=lo,resources=[px],archive_sha256=sha(dest))
        print(label,se,lo,trace,px,flush=True)
    j=dict(seed_sha256=PIN,s14_sha256=sha(a.s14),target=a.shape,
           dropped_groups=drop,dropped_teacher_Gram_Frobenius_Ha=[gram[i] for i in drop],
           mode_control="candidate rays included donor only, donor + residual, or donor + random",
           scope="Fixed FeMoCo exact E2 diagnostics; no full verification",arms=result)
    (a.out/"receipt.json").write_text(json.dumps(j,indent=2)+"\n")
if __name__=="__main__":
    main()
