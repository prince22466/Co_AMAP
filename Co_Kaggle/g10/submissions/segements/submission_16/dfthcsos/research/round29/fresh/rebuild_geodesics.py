"""Rebuild same-width FeMoCo group charts with exact two-ray lookahead."""
import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, qr, svd, norm

from quantized_pursuit import read_target, quantize, fit_block
from teacher_union import global_projection_floor, word_e2
from donor_reallocation import refit
from wave_profile import solve_group

PIN="dc80c343626015c3c8df671f9586ae94f42da91ca97d2ffc352b050b635974e5"

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def PSDvalue(H,c):
    dim=len(H)
    e=eigh((H+H.T)*.5,subset_by_index=(max(0,dim-c),dim-1),
           check_finite=False,eigvals_only=True)
    return float(np.square(np.maximum(e,0.)).sum())

def intrinsic(q,F):
    return F-(F@q.T)@q

def compressed_ray(q,Z,ZR,i,j=None):
    """Residualized, orthonormal extra pair and their exact R images."""
    a=Z[i]; s=norm(a)
    if s<2.e-8:return None
    a=a/s; ar=ZR[i]/s
    if j is None:return a[None],ar[None]
    v=Z[j]; f=v@a
    v=v-f*a; h=norm(v)
    if h<2.e-8:return None
    vr=(ZR[j]-f*ar)/h
    return np.vstack((a,v/h)),np.vstack((ar,vr))

def pair_value(Q,RQ,extra,img,c):
    a=RQ@Q.T
    z=img@Q.T
    d=img@extra.T
    H=np.block([[a,z.T],[z,d]])
    return PSDvalue(H,c)

def eigenpool(pair, vecs, per=4):
    p=[]; twins=[]
    for h in vecs:
        e,v=eigh(pair.unpack(h),check_finite=False)
        ix=np.argsort(np.abs(e))[-per:][::-1]
        p.extend(v[:,ix].T)
        j0,j1=int(np.argmax(e)),int(np.argmin(e))
        if j0!=j1:
            a,b=v[:,j0],v[:,j1]
            twins.append(np.asarray((a+b,a-b))*.5**.5)
    return np.asarray(p),twins

def keep_scores(f,w):
    # For an independent physical chart F and x = W^T F, removing row i
    # changes the best projection of x by ||W[i]||^2 / (FF^T)^-1[i,i].
    l,s,r=svd(f,full_matrices=False,check_finite=False)
    mask=s>max(s[0]*2.e-10,1.e-14)
    if not mask.all():
        lev=np.linalg.norm(w,axis=1)**2
        return lev,"coefficient_norm_fallback_rank_deficient"
    g=np.sum((l/s)**2,axis=1)
    return np.linalg.norm(w,axis=1)**2/np.maximum(g,1.e-20),"exact_leave_one_out"

def candidates(pair,u,w,old,Q,M,eg,global_pool,edges,bits,donors,mode):
    R=M-eg.T@eg
    L=intrinsic(Q,(R@Q.T).T).T
    # Target directions for local cross residual and separate learned
    # channel action. Both are recomputed from the actual current fit.
    s,_,_=svd(L,full_matrices=False,check_finite=False)
    j=intrinsic(Q,eg@R)
    h,_,_=svd(j.T,full_matrices=False,check_finite=False)
    dirs=np.vstack((s[:,:12].T,h[:,:8].T))
    ep,tw=eigenpool(pair,dirs,4)
    flat=[z for z in ep];flat.extend(global_pool)
    templates=[]
    # Shared base pool contains the entire evacuated physical cohort.
    donor_start=len(flat)
    for i in donors:flat.append(u[i])
    if mode=="geodesic":
        for z in tw[:12]:
            k=len(flat);flat.extend(z);templates.append((k,k+1))
        anchor=np.argsort(-np.linalg.norm(w,axis=1),kind="stable")[:5]
        for j in anchor:
            a=u[j]
            score=np.linalg.norm(ep@pair.unpack(dirs[0]),axis=1)
            for i in np.argsort(-score,kind="stable")[:4]:
                v=ep[i]-a*(a@ep[i])
                if norm(v)<.10:continue
                v=v/norm(v)
                for angle in (.28,.55):
                    k=len(flat)
                    flat.extend((np.cos(angle)*a+np.sin(angle)*v,
                                 np.cos(angle)*a-np.sin(angle)*v))
                    templates.append((k,k+1))
    ca,cu=quantize(np.asarray(flat),edges,bits)
    # Preserve the actual encoded donor instead of canonicalizing its
    # possibly equivalent trigonometric representation.
    stop=donor_start+len(donors)
    ca[donor_start:stop]=old[donors]
    cu[donor_start:stop]=u[donors]
    return ca,cu,templates

def select(M,F,Q,old_words,c,words,templates,count):
    Z=intrinsic(Q,F)
    ZR=Z@M
    RQ=Q@M
    chosen=[]
    events=[]
    while len(chosen)<count:
        s=np.linalg.norm(Z,axis=1)
        nearby=ZR@Q.T
        diag=np.einsum("nd,nd->n",Z,ZR)
        d2=np.maximum(s**2,1.e-20)
        power=(2.*np.square(nearby).sum(axis=1))/d2+np.square(np.maximum(diag/d2,0.))
        ok=s>2.e-8
        ok[chosen]=False
        power[~ok]=-np.inf
        shortlist=np.argsort(power,kind="stable")[-7:][::-1]
        active=[int(k) for k in shortlist if ok[k]]
        count2=min(2,count-len(chosen))
        opts=[]
        if count2==2:
            opts.extend(combinations(active,2))
            # Reserve explicit paired moves. Pair utility is decided by
            # the full bordered PSD profile, not by the sum of proxies.
            templ=[ij for ij in templates if ok[ij[0]] and ok[ij[1]]]
            templ=sorted(templ,key=lambda ij:power[ij[0]]+power[ij[1]],reverse=True)
            opts.extend(templ[:12])
        if count2==1 or not opts:
            opts.extend((j,) for j in active)
        best=(-np.inf,None,None,None)
        for ij in dict.fromkeys(tuple(sorted(z)) for z in opts):
            vals=compressed_ray(Q,Z,ZR,*ij)
            if vals is None:continue
            u,ur=vals
            val=pair_value(Q,RQ,u,ur,c)
            if val>best[0]+1.e-14:
                best=val,ij,u,ur
        if best[1] is None:break
        val,ij,u,ur=best
        moved=set(ij)
        old_contains=[words[j].tobytes() in old_words for j in ij]
        paired=any(set(x)==moved for x in templates)
        events.append(dict(rows=len(ij),new=sum(not z for z in old_contains),paired=paired,
                           value=val,trials=len(set(opts))))
        c0=Z@u.T
        Z-=c0@u
        ZR-=c0@ur
        Q=np.concatenate((Q,u))
        RQ=np.concatenate((RQ,ur))
        chosen.extend(ij)
    return chosen,events

def one_group(pair,M,u,w,old,edges,bits,rays,drop,mode):
    F=pair.feature(u); c=w.shape[-1]
    value,fw,rx=fit_block(M,F,c)
    if mode=="frozen":
        return u,fw,rx,old,dict(accepted=False,replacements=0,proposed_pairs=0,
                              local_geometry_gain_sq=0.,rank_control_capture_sq=value)
    score,why=keep_scores(F,fw)
    donors=np.argsort(score,kind="stable")[:drop]
    stay=np.asarray(sorted(set(range(len(u)))-set(donors)),dtype=int)
    Q=qr(F[stay].T,mode="economic",check_finite=False)[0].T
    words,basis,edges0=candidates(pair,u,fw,old,Q,M,rx,rays,edges,bits,donors,mode)
    # Remove exact duplicate words while mapping positive and negative
    # geodesic endpoints to the surviving row IDs.
    new,ii,mi=np.unique(words,axis=0,return_index=True,return_inverse=True)
    templates=sorted({tuple(sorted((int(mi[i]),int(mi[j])))) for i,j in edges0 if mi[i]!=mi[j]})
    basis=basis[ii]
    src={p.tobytes() for p in old}
    F0=pair.feature(basis)
    opt,events=select(M,F0,Q,src,c,new,templates,drop)
    diag=dict(accepted=False,replacements=0,proposed_pairs=sum(e["paired"] for e in events),
              rank_control_capture_sq=value,local_geometry_gain_sq=0.,
              criterion=why,exact_lookaheads=sum(e["trials"] for e in events))
    if len(opt)!=drop:return u,fw,rx,old,diag
    new_u=u.copy();new_words=old.copy()
    new_u[donors]=basis[opt];new_words[donors]=new[opt]
    val,w2,X2=fit_block(M,pair.feature(new_u),c)
    assert abs(val-events[-1]["value"])<2.e-8,(val,events[-1])
    if val>value+1.e-12:
        diag.update(accepted=True,
                    replacements=sum(new[j].tobytes() not in src for j in opt),
                    local_geometry_gain_sq=val-value)
        return new_u,w2,X2,new_words,diag
    return u,fw,rx,old,diag

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("archive",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--drop",type=int,default=16)
    p.add_argument("--cycles",type=int,default=1)
    p.add_argument("--waves",type=int,default=16)
    p.add_argument("--steps",type=int,default=35)
    p.add_argument("--refits",type=int,default=3)
    p.add_argument("--arms",nargs="+",default=("frozen","spectral","geodesic","geodesic-wave"),
                   choices=("frozen","spectral","geodesic","geodesic-wave"))
    a=p.parse_args()
    ds=sha(a.archive)
    assert ds==PIN
    a.out.mkdir(parents=True,exist_ok=False)
    d=dict(np.load(a.archive,allow_pickle=False));u0=d["u"];w0=d["w"];A0=d["actual"]
    r,b,c=w0.shape; assert (r,b,c)==(33,64,28)
    bits=int(d["bits"]);edges=d["tree_edges"]
    t,pair,edges0=read_target(a.s14)
    n=pair.n
    words0=A0[n:].reshape(r,b,n-1)
    X0=w0.transpose(0,2,1)@pair.feature(u0)
    xx=X0.reshape(-1,len(t))
    R0=t-xx.T@xx
    val,vec=eigh(R0,subset_by_index=(len(t)-16,len(t)-1),check_finite=False)
    ray,tw=eigenpool(pair,vec[:,::-1].T,4)
    order=np.argsort([-norm(g@R0) for g in X0],kind="stable").tolist()
    results=dict(seed_sha256=ds,s14_sha256=sha(a.s14),initial_E2_Ha=float(norm(R0)),
                 drop=a.drop,cycles=a.cycles,waves=a.waves,wave_steps=a.steps,
                 refits=a.refits,visit_order=order,arms={})
    f=a.out/"receipt.json"
    initial={}
    for arm in a.arms:
        key=arm.split("-")[0]
        if key in initial:
            u,w,ws,X,R,rebuild=initial[key]
            u,w,ws,X,R=u.copy(),w.copy(),ws.copy(),X.copy(),R.copy()
        else:
            u,w,ws,X,R=u0.copy(),w0.copy(),words0.copy(),X0.copy(),R0.copy()
            rebuild=[]
            for j in range(a.cycles):
                for g in order if j%2==0 else order[::-1]:
                    prev=float(norm(R))
                    M=R+X[g].T@X[g]
                    v,w2,X2,W,rec=one_group(pair,M,u[g],w[g],ws[g],edges,bits,ray,a.drop,key)
                    u[g],w[g],ws[g]=v,w2,W
                    X[g].fill(0.);X[g,:len(X2)]=X2
                    R=M-X[g].T@X[g]
                    after=float(norm(R)); assert after<=prev+2.e-8,(prev,after)
                    rec.update(cycle=j,group=int(g),E2_Ha=after)
                    rebuild.append(rec);print(key,rec,flush=True)
            initial[key]=(u.copy(),w.copy(),ws.copy(),X.copy(),R.copy(),rebuild)
        wave=[]; h=np.pi/(1<<(bits-1))
        for g in order[:a.waves]:
            before=float(norm(R));M=R+X[g].T@X[g]
            v,W,uu,ww,X1,rec=solve_group(ws[g],M,pair,edges,c,h,
                                         "metric" if arm.endswith("wave") else "frozen",a.steps,.35,5.)
            rec.update(rows_moved=int(np.count_nonzero(np.any(W!=ws[g],axis=1))),group=int(g))
            u[g],w[g],X[g],ws[g]=uu,ww,X1,W
            R=M-X[g].T@X[g]
            after=float(norm(R));assert after<=before+2.e-8,(before,after)
            rec.update(E2_Ha=after);wave.append(rec)
            print(arm,"station",rec,flush=True)
        fit,trace=refit(t,pair,u,w,a.refits)
        actual=np.concatenate((A0[:n],ws.reshape(-1,n-1)))
        E2=word_e2(fit,u,actual,edges,bits)
        floor=global_projection_floor(t,pair.feature(u))
        assert abs(E2-trace[-1])<2.e-8
        out=a.out/f"{arm}.npz"
        np.savez_compressed(out,u=u,w=fit,bits=bits,tree_edges=edges,actual=actual,words=ws)
        results["arms"][arm]=dict(E2_Ha=E2,global_floor_Ha=floor,output_sha256=sha(out),
                   replacements=sum(z["replacements"] for z in rebuild),
                   accepted_groups=sum(z["accepted"] for z in rebuild),
                   accepted_geodesic_pairs=sum(z["proposed_pairs"] for z in rebuild if z["accepted"]),
                   exact_refits=trace,rebuild=rebuild,geometry=wave)
        f.write_text(json.dumps(results,indent=2)+"\n")
        print("final",arm,E2,floor,sha(out),flush=True)

if __name__=="__main__":
    main()
