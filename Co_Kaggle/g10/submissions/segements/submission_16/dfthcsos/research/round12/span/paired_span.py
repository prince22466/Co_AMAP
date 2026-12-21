"""Fixed FeMoCo: matched two-group dictionary replacement with exact rollback."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import address_reseed as base
from innovation import marginal_bank

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def pairing(z):
    """Match groups whose current reconstructed positive factors overlap."""
    r=len(z)
    scale=np.array([np.linalg.norm(x@x.T) for x in z])
    pairs=[(float(np.square(z[i]@z[j].T).sum()/max(1e-30,scale[i]*scale[j])),i,j)
           for i in range(r) for j in range(i+1,r)]
    matched=[]; used=set()
    for sim,i,j in sorted(pairs,key=lambda v:(-v[0],v[1],v[2])):
        if i not in used and j not in used:
            matched.append(([i,j],sim)); used.update((i,j))
    return matched+[([i],None) for i in range(r) if i not in used]

def separated_cross(u,y,b,n):
    """Cross-group novelty, but retain only same-group Frobenius cross terms."""
    work=y.copy()
    norm=np.ones(len(u))
    coef=np.zeros((len(u),2*b))
    z=np.zeros((2*b,y.shape[1]))
    valid=np.ones(len(u),dtype=bool)
    idx=np.full(2*b,-1,dtype=int)
    group=np.arange(len(u))//(b*n)
    picked_group=np.zeros(2*b,dtype=int)
    for k in range(2*b):
        good=valid & (norm>1e-9)
        if not good.any(): break
        v=work/np.sqrt(np.maximum(norm,1e-9))[:,None]
        energy=np.square(v).sum(axis=1)**2
        cross=np.square(v@z[:k].T)
        energy += 2*(cross*(group[:,None]==picked_group[None,:k])).sum(axis=1)
        pick=int(np.argmax(np.where(good,energy,-np.inf))); j=pick//n
        idx[j]=pick; valid[j*n:(j+1)*n]=False
        z[k]=v[pick]; picked_group[k]=group[pick]
        gram=np.square(u@u[pick])-coef[:,:k]@coef[pick,:k]
        coef[:,k]=gram/np.sqrt(norm[pick])
        work-=coef[:,k,None]*z[k]
        norm-=coef[:,k]**2
    return np.where(idx>=0,idx,(np.arange(2*b)+1)*n-1)

def propose(t,pair,edges,word,proj,ids,bits,seed,arm,modes,atoms):
    block,b,nword=word.shape
    stock=word.reshape(block*b,nword)
    a,ybasis=base.spectral_bank(t,pair,modes,atoms,seed)
    vectors=base.reconstruct_u_vectors(stock/(1<<(bits-1)),edges)
    # Each group's own incumbent atoms enlarge that group's candidate bank,
    # and are supplied unchanged to both arms.
    words=[]
    for j in range(block):
        a2=np.concatenate([a,vectors[j*b:(j+1)*b]],axis=0)
        bank=base.gauge_words(base.quantize(a2,edges,bits)[0],edges,bits)[0]
        words.append(np.concatenate([np.broadcast_to(bank,(b,*bank.shape)),word[j,:,None,:]],axis=1))
    w=np.concatenate(words); width=w.shape[1]
    flat=proj(w.reshape(-1,nword),edges,bits,[],np.repeat(ids,width))
    u=base.reconstruct_u_vectors(flat/(1<<(bits-1)),edges)
    y=pair.feature(u)@ybasis
    if arm=="joint_all" and block==2:
        picks=marginal_bank(u,y,b*block,width,True)
    elif arm=="joint_group" and block==2:
        picks=separated_cross(u,y,b,width)
    else:
        n=b*width
        picks=np.concatenate([marginal_bank(u[j:j+n],y[j:j+n],b,width,True)+j
                              for j in range(0,len(u),n)])
    return flat[picks].reshape(word.shape),u[picks].reshape(block,b,pair.n),len(u)

def refit(t,features,z_init,c,steps):
    """Same block-coordinate exact rank-capped positive solve in every trial."""
    x=[z.copy() for z in z_init]
    rr=t.copy()
    for z in x: rr-=z.T@z
    start=float(np.linalg.norm(rr))
    w=[None]*len(x)
    for _ in range(steps):
        for k,f in enumerate(features):
            rr+=x[k].T@x[k]
            _,w[k],x[k]=base.fit_block(rr,f,c)
            rr-=x[k].T@x[k]
    return float(np.linalg.norm(rr)),w,x,start

def run(args,t,pair,edges,dat):
    words=dat["words"].copy(); w=dat["w"].copy(); r,b,c=w.shape; n=pair.n
    bits=int(dat["bits"]); mask=int(dat["mask"]); tab=dat["templates"]
    proj=base.nearest_builder(tab,bits,mask)
    u=base.reconstruct_u_vectors(words.reshape(-1,n-1)/(1<<(bits-1)),edges).reshape(r,b,n)
    f=pair.feature(u); z=w.transpose(0,2,1)@f
    pairs=pairing(z)
    res=t.copy()
    for x in z:res-=x.T@x
    start=float(np.linalg.norm(res)); trace=[start]; stats=[]; shots=0
    for s in range(args.sweeps):
        counts=[0,0,0,0]
        for k,(g,overlap) in enumerate(pairs):
            ids=n+np.asarray(g)[:,None]*b+np.arange(b)
            existing=float(np.linalg.norm(res))
            for j in g:res+=z[j].T@z[j]
            old_wds=words[g]; old_u=u[g]
            old_f=f[g]
            before,_,xx,_=refit(res,old_f,z[g],c,args.inner)
            assert before<=existing+2e-10
            control,ww,cx,_=refit(res,old_f,xx,c,args.inner)
            assert control<=before+2e-10
            best=(control,ww,cx,old_wds,old_u,old_f,0)
            if args.arm!="weights":
                if args.arm=="conditioned" and len(g)==2:
                    answers=[]
                    for q in range(2):
                        other=xx[1-q]
                        answers.append(propose(res-other.T@other,pair,edges,old_wds[q:q+1],
                                       proj,ids[q],bits,args.seed+s*len(pairs)+k,
                                       args.arm,args.modes,args.atoms))
                    pw=np.concatenate([x[0] for x in answers])
                    pu=np.concatenate([x[1] for x in answers])
                    examined=sum(x[2] for x in answers)
                else:
                    pw,pu,examined=propose(res,pair,edges,old_wds,proj,ids.ravel(),bits,
                                          args.seed+s*len(pairs)+k,args.arm,args.modes,args.atoms)
                shots+=examined
                pf=pair.feature(pu)
                # Same 2^g replacements evaluated in all orbital arms.
                # Newly proposed groups start from zero; unchanged groups
                # start from the exact weights-only paired result.
                for flag in range(1,1<<len(g)):
                    m=(flag>>np.arange(len(g)))&1
                    ff=np.where(m[:,None,None],pf,old_f)
                    init=[np.zeros_like(xx[j]) if m[j] else xx[j] for j in range(len(g))]
                    ee,nw,nx,_=refit(res,ff,init,c,args.inner)
                    if ee<best[0]-1e-12:
                        best=(ee,nw,nx,np.where(m[:,None,None],pw,old_wds),
                              np.where(m[:,None,None],pu,old_u),ff,flag)
            ee,ww,xx,bw,bu,bf,flag=best
            words[g]=bw; u[g]=bu; f[g]=bf
            for q,j in enumerate(g):
                w[j]=ww[q]
                z[j].fill(0.); z[j,:len(xx[q])]=xx[q]
                res-=xx[q].T@xx[q]
            counts[flag]+=1
        e=float(np.linalg.norm(res)); assert e<=trace[-1]+1e-9
        trace.append(e); stats.append(counts)
        print(args.arm,s+1,e,counts,flush=True)
    d,first=base.first_words(u,w,edges,bits)
    actual=np.concatenate([proj(first,edges,bits,[],np.arange(n)),words.reshape(-1,n-1)])
    np.testing.assert_array_equal(actual&mask,tab)
    e2=float(base.evaluate_words(d,actual,edges,bits)["error_2"])
    np.testing.assert_allclose(e2,trace[-1],atol=2e-10)
    path=args.out/"diagnostic.npz"
    np.savez_compressed(path,u=u,w=w,bits=bits,tree_edges=edges,words=words,actual=actual,
                        templates=tab,mask=mask)
    gates=base.resource_rows(actual,bits,w.shape,compile=True)
    floor=base.floor(actual,edges,bits,r*c,(n,pair.i,pair.j,pair.d,t))
    data=dict(scope="fixed FeMoCo word-only chemistry and exact emitted lookup; not a full score",
              arm=args.arm,s14_sha256=digest(args.source),archive_sha256=digest(args.archive),
              diagnostic_sha256=digest(path),shape=list(w.shape),bits=bits,inner_refits=args.inner,
              modes=args.modes,atoms=args.atoms,seed=args.seed,sweeps=args.sweeps,trajectory=trace,
              paired_overlaps=pairs,accepted_flag_histogram=stats,screened_rows=shots,
              exact_word_e2_ha=e2,resources=gates,frozen_relaxed_floor=floor)
    (args.out/"receipt.json").write_text(json.dumps(data,indent=2)+"\n")
    print(args.arm,"official",e2,"emitted",gates[0]["angle_T_pass"],"floor",floor["union_floor_ha"],flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True); p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True); p.add_argument("--arm",choices=("weights","separate","joint_all","joint_group","conditioned"),required=True)
    p.add_argument("--modes",type=int,default=13); p.add_argument("--atoms",type=int,default=5)
    p.add_argument("--seed",type=int,default=51106); p.add_argument("--sweeps",type=int,default=2)
    p.add_argument("--inner",type=int,default=1)
    args=p.parse_args(); args.out.mkdir(parents=True)
    t,pair,edges=base.read_target(args.source)
    with np.load(args.archive,allow_pickle=False) as dat:
        np.testing.assert_array_equal(edges,dat["tree_edges"])
        run(args,t,pair,edges,dat)
