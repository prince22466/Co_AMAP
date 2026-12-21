"""Project a jointly retracted FeMoCo atlas into an exact existing circuit family."""
import argparse
from pathlib import Path
import numpy as np
from dfthcsos.verify import load_inputs,evaluate_words
from quantized_pursuit import quantize
from joint_quantized import forward
from dead_branch_completion import dead_mask
from function_shears import (
    BITS,J,R23,read_target,digest,reconstruct_u_vectors,objective_geometry,
    fit_union,support_floor,union_floor,write,batch_deltas,bit_table,packed,positions,
    null_functions,intersection,support_candidates,indexbits,eliminate,compose,
)


def angular_diff(a,b):
    return ((a-b+32)%64-32)*(np.pi/32)


def choose_gauge(a,desired,edges,n):
    r=reconstruct_u_vectors(a[n:]/32,edges)
    z=desired.reshape(-1,n)
    cut=len(z)
    word,orb=quantize(np.concatenate((z,-z),axis=0),edges,BITS)
    align=np.abs(np.sum(orb*z[np.arange(2*cut)%cut],axis=1))
    np.testing.assert_allclose(align,1.,atol=2.e-10,rtol=0.)
    # A dormant gate has no geometry effect. Keep its exact old words.
    word=np.where(dead_mask(word,edges,BITS),np.tile(a[n:],(2,1)),word)
    g=[]
    for j in (0,1):
        chosen=word[j*cut:(j+1)*cut]
        _,tape=forward(chosen*np.pi/32,edges,n)
        mag=tape[0]**2+tape[1]**2
        ds=angular_diff(a[n:],chosen)
        g.append((np.sum(mag*ds**2,axis=1),mag))
    flips=g[1][0]<g[0][0]
    wr=word[np.arange(cut)+flips*cut]
    mag=np.where(flips[:,None],g[1][1],g[0][1])
    same=np.abs(np.sum(r*z,axis=1))>1.-1.e-13
    wr[same]=a[n:][same]
    return np.concatenate((a[:n],wr)),mag


def all_functions(basis,maxuse):
    if len(basis)<=maxuse:
        w=a=b=old=0
        for i in range(1,1<<len(basis)):
            m=i^(i>>1);j=(m^old).bit_length()-1;old=m
            x,y,z=basis[j];w^=x;a^=y;b^=z
            yield w,a,b
    else:
        yield from support_candidates(basis,160)


def full_rank(M):
    p={}
    for i,vec in enumerate(M):
        if not eliminate(p,vec,1<<i)[0]:return False
    return True


def transform(y,M):
    source=packed(y)
    bits=np.zeros_like(y)
    for k,i in enumerate(M):
        bits[positions(compose(source,i),len(y)),k]=1
    return bits.reshape(len(bits),J,BITS)@(1<<np.arange(BITS))


def fit_tables(tab,teacher,active,weights,n,method,opt):
    y=[bit_table(d,BITS) for d in batch_deltas(tab,J)]
    g=[packed(p) for p in y]
    ns=[null_functions(q,(1<<n)-1,None) for q in g]
    found=[]; dims=[]; nrows=len(tab)
    for j in range(len(y)):
        lo=j*J; hi=min(lo+J,tab.shape[1])
        bases=intersection(ns[j],ns[j+1]) if j+1<len(y) else [(w,a,0) for w,a in ns[j]]
        dims.append(len(bases))
        functions=[(u,a,b) for u,a,b in all_functions(bases,opt.max_dim) if 0<u.bit_count()<=opt.maxrows]
        if not functions:continue
        support=np.zeros((len(functions),nrows-n),dtype=float)
        for i,(carrier,a,b) in enumerate(functions):
            rs=positions(carrier,nrows)
            assert np.all(rs>=n);support[i,rs-n]=1.
        preference=[]
        for c in range(lo,hi):
            curr=tab[n:,c]; dest=teacher[n:,c]
            for bit in range(BITS):
                perturbed=curr^(1<<bit)
                if method=="angular":
                    # Wrapped distance to target, not Hamming distance
                    # (multiple bits can switch at a lattice carry).
                    benefit=angular_diff(curr,dest)**2-angular_diff(perturbed,dest)**2
                else:
                    benefit=(np.where((curr^dest)&(1<<bit),1.,-1.))*(1<<bit)/32
                preference.append(active[:,c]*weights*benefit)
        merit=support@np.asarray(preference).T
        for k,r in enumerate(merit.T):
            for i in np.argsort(r)[-opt.offer:][::-1]:
                if r[i]<=1.e-12:break
                w,a,b=functions[int(i)]
                found.append((float(r[i]),j,k,int(w),int(a),int(b)))
    return sorted(found,reverse=True),dims,y


def choices(tab,targets,deltas,limit):
    kmax=J*BITS
    cubes=[[1<<k for k in range(kmax)] for j in deltas]
    used=set(); accepted=[]
    for benefit,j,k,carrier,a,b in targets:
        key=(j,k)
        if key in used:continue
        cubes[j][k]^=a
        if b:cubes[j+1][k]^=b
        if not full_rank(cubes[j]) or (b and not full_rank(cubes[j+1])):
            cubes[j][k]^=a
            if b:cubes[j+1][k]^=b
            continue
        accepted.append((j,k,carrier,a,b,benefit));used.add(key)
        if len(accepted)>=limit:break
    z=np.asarray([transform(y,m) for y,m in zip(deltas,cubes,strict=True)])
    cumulative=np.bitwise_xor.accumulate(z,axis=0)
    raw=cumulative.transpose(1,0,2).reshape(len(tab),-1)
    assert np.all(raw[:,tab.shape[1]:]==0)
    return raw[:,:tab.shape[1]],cubes,accepted


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("seed",type=Path)
    p.add_argument("teacher",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--max-dim",type=int,default=10)
    p.add_argument("--maxrows",type=int,default=130)
    p.add_argument("--offer",type=int,default=5)
    p.add_argument("--sweeps",type=int,default=3)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    assert digest(a.seed)==R23
    t,pair,_=read_target(a.s14)
    d=np.load(a.seed,allow_pickle=False); z=np.load(a.teacher,allow_pickle=False)
    n=pair.n
    tab=d["actual"].astype(np.int64); edges=d["tree_edges"]; w=d["w"]
    np.testing.assert_array_equal(edges,z["tree_edges"])
    assert w.shape==(20,31,15) and int(z["bits"])==BITS
    target,active=choose_gauge(tab,z["u"],edges,n)
    theta=tab[n:]*np.pi/32
    u0,tape=forward(theta,edges,n)
    active=np.maximum(active,tape[0]**2+tape[1]**2)
    f=pair.feature(u0).reshape(*w.shape[:2],-1)
    _,frozen=fit_union(t,f,w,a.sweeps)
    results=[]
    for method in ("angular","hamming"):
        offers,dims,ys=fit_tables(tab,target,active,np.linalg.norm(w,axis=2).ravel()**.3,n,method,a)
        print(method,"offers",len(offers),"common_dimensions",dims,flush=True)
        for limit in (8,16,32,64,len(offers)+1):
            words,transforms,acts=choices(tab,offers,ys,limit)
            assert np.array_equal(words[:n],tab[:n])
            u=reconstruct_u_vectors(words[n:]/32,edges).reshape(*w.shape[:2],n)
            ww,tr=fit_union(t,pair.feature(u),w,a.sweeps)
            e=evaluate_words(load_inputs(dict(U=u,W=ww,H2_I=ww.sum(axis=1),H1_I=np.array(0.),
                          Hsym_lower=np.zeros(n*(n+1)//2))),words,edges,BITS)["error_2"]
            np.testing.assert_allclose(e,tr[-1],atol=2.e-8,rtol=0.)
            changed=int(np.count_nonzero(np.any(np.abs(u-u0.reshape(u.shape))>1.e-12,axis=2)))
            rec=dict(mode=method,limit=limit,accepted=len(acts),changed_rows=changed,
                     bits=int(np.sum(np.unpackbits((words^tab).astype(np.uint8)))),
                     E2_Ha=e,trace_Ha=tr)
            print(rec,flush=True)
            results.append((rec,words,u,ww,transforms,acts))
    best,words,u,ww,M,acts=min(results,key=lambda v:v[0]["E2_Ha"])
    archive=a.out/"candidate.npz"
    np.savez_compressed(archive,u=u,w=ww,bits=np.array(BITS),actual=words,tree_edges=edges,
                        words=words[n:].reshape(*w.shape[:2],-1))
    report=dict(archive_sha256=digest(archive),seed_sha256=R23,
                teacher_sha256=digest(a.teacher),scope=__doc__,sweeps=a.sweeps,
                frozen_Ha=frozen,arms=[v[0] for v in results],winning=best,transforms=M,offers=acts,
                exact_symbolic_floor_Ha=support_floor(t,pair,words[n:].reshape(*w.shape[:2],-1),edges,BITS)[0],
                union_span_floor_Ha=union_floor(t,pair.feature(u)))
    write(a.out/"receipt.json",report)
    print("Final",best,"frozen",frozen[-1],flush=True)

if __name__=="__main__":
    main()
