"""Waveform-locked multiword retargeting on the fixed compact FeMoCo atlas."""
import argparse
from pathlib import Path
import numpy as np
from scipy.linalg import eigh,norm,qr
from dfthcsos.verify import load_inputs,evaluate_words
from quantized_pursuit import quantize
from function_shears import (
    BITS,J,R23,read_target,digest,reconstruct_u_vectors,objective_geometry,
    fit_union,support_floor,union_floor,write,batch_deltas,bit_table,packed,positions,
    null_functions,intersection,support_candidates,indexbits,
)


def low_rank_physical(E,pair,edges,k):
    lo=len(E)
    # E=fit−target. Take the k most deficient and k most excess
    # directions; positive score means a desired missing direction.
    a,v=eigh(E,subset_by_index=(0,k-1),check_finite=False)
    b,z=eigh(E,subset_by_index=(lo-k,lo-1),check_finite=False)
    ev=np.r_[-a,-b]
    psd=np.column_stack((v,z))
    mats=pair.unpack(v.T)
    vals,axes=np.linalg.eigh(mats)
    rows=[]
    for i,arr in enumerate(vals):
        place=np.argsort(np.abs(arr))[-4:]
        rows.extend(axes[i,:,j] for j in place)
    a=np.asarray(rows)
    words,_=quantize(np.concatenate((a,-a)),edges,BITS)
    return ev,psd,words


def make_options(tab,groups,carrier,words,gr,cu,weights,n):
    j,w,left,right=carrier
    nwords=tab.shape[1];width=min(J,nwords-j*J)
    cols=np.arange(j*J,j*J+width)
    permitted=((1<<(width*BITS))-1)&~(left|right)
    allows=np.asarray([(permitted>>(k*BITS))&63 for k in range(width)])
    if not np.any(allows):return []
    rows=positions(w,len(tab))
    gg=(rows-n)//groups
    old=tab[np.ix_(rows,cols)]
    eligible=set()
    # Coherent retarget: match a residual eigendirection's Givens chart
    # on the reachable slice, anchoring on a small-weight affected ray.
    for i in np.argsort(weights[rows-n])[:2]:
        A=(words[:,cols]^old[i])&allows
        for a in A:
            nz=int(sum(int(k)<<(i*BITS) for i,k in enumerate(a)))
            if nz:eligible.add(nz)
    # Matched energy-local gradient control (same exact waveform).
    for curvature in (.1,.6):
        choices=[]
        for i,k in enumerate(cols):
            ms=np.asarray([q for q in range(1,64) if q&~int(allows[i])==0],dtype=int)
            if not len(ms):continue
            pp=((old[:,i,None]^ms[None,:])-old[:,i,None])*np.pi/32
            pp=(pp+np.pi)%(2*np.pi)-np.pi
            val=(gr[rows,k,None]*pp+curvature*cu[rows,k,None]*pp**2).sum(axis=0)
            for pick in np.argsort(val)[:min(2,len(ms))]:
                choices.append((float(val[pick]),int(ms[pick])<<(i*BITS),i))
        choices.sort()
        have={}; m=0
        for _,code,i in choices:
            eligible.add(code)
            if i not in have:
                have[i]=code;m|=code;eligible.add(m)
    return [(v,rows,gg,cols) for v in sorted(eligible)]


def update(tab,move,feat,pair,edges,n):
    rows=np.asarray(move["rows"]);j=move["delta"]; m=move["targets"]
    width=min(J,tab.shape[1]-j*J)
    cols=np.arange(j*J,j*J+width)
    wordmask=np.asarray([(m>>(6*i))&63 for i in range(width)])
    trial=tab.copy()
    trial[np.ix_(rows,cols)]^=wordmask
    ray=reconstruct_u_vectors(trial[rows]/32,edges)
    fs=feat.copy();fs.reshape(-1,feat.shape[-1])[rows-n]=pair.feature(ray)
    return trial,fs


def proposals(tab,f,x,E,gr,cu,weights,pair,edges,n,opt):
    y=[packed(bit_table(d,BITS)) for d in batch_deltas(tab,J)]
    ns=[null_functions(q,(1<<n)-1,None) for q in y]
    ev,psd,words=low_rank_physical(E,pair,edges,opt.rank)
    r,b,d=f.shape
    # Exact negative-spectrum criterion is used only after full refit.
    # This low-rank score privileges brand-new group span, including rows
    # whose old coefficients have near-zero gradient.
    qlist=[qr(row.T,mode="economic",check_finite=False)[0] for row in f]
    proj=np.asarray([q.T@psd for q in qlist])
    v=x
    offered=[]
    for j in range(len(y)):
        bases=intersection(ns[j],ns[j+1]) if j+1<len(y) else [(w,a,0) for w,a in ns[j]]
        slots=min(J,tab.shape[1]-j*J)*BITS
        valid=[]
        for raw,left,right in set(support_candidates(bases,opt.maxrows)):
            if not ((1<<slots)-1)&~(left|right):continue
            if not 2<=raw.bit_count()<=opt.maxrows:continue
            ix=positions(raw,len(tab))
            if len(set((ix-n)//b))<2:continue
            strong=float(np.sum(weights[ix-n]))
            valid.append((strong,raw,left,right))
        # Prefer weak, potentially redundant rows, but allow a second
        # shortlist that has more cross-group physical coverage.
        valid.sort()
        diverse=set(tuple(x[1:]) for x in valid[:opt.carriers])
        for _,raw,left,right in sorted(valid,key=lambda t:(-len(
                    np.unique((positions(t[1],len(tab))-n)//b)),t[0]))[:max(2,opt.carriers//3)]:
            diverse.add((raw,left,right))
        for raw,left,right in sorted(diverse):
            opts=make_options(tab,b,(j,raw,left,right),words,gr,cu,weights,n)
            if not opts:continue
            mask=np.asarray([a[0] for a in opts],dtype=np.int64)
            rows,gg,cols=opts[0][1:]
            old=tab[rows]
            batch=np.broadcast_to(old,(len(mask),*old.shape)).copy()
            word_changes=(mask[:,None]>>np.arange(len(cols))[None,:]*BITS)&63
            batch[:,:,cols]^=word_changes[:,None,:]
            u=reconstruct_u_vectors(batch.reshape(-1,tab.shape[1])/32,edges).reshape(len(mask),len(rows),n)
            ff=pair.feature(u)
            original=f.reshape(-1,d)[rows-n]
            fchange=(ff-original[None,...]).reshape(-1,d)
            signal=np.zeros((len(mask),len(rows)))
            major=np.zeros_like(signal)
            for i,g in enumerate(gg):
                a=fchange[i::len(rows)]
                proj_coef=a@qlist[g]
                nov=a@psd-proj_coef@proj[g]
                target_projection=(nov**2)@ev
                lengths=np.sum(a*a,axis=1)
                # Positive novelty through a deficient tensor direction;
                # penalize damage on rows with strong incumbent coefficients.
                signal[:,i]=target_projection/np.maximum(lengths,.005)
                major[:,i]=lengths*weights[rows[i]-n]**2
                signal[lengths<1.e-14,i]=0.
            flat=np.sum(signal,axis=1)
            burden=np.sum(major,axis=1)
            delta=np.pi/32*((batch[:,:,cols]-old[None,:,cols])+32)% (2*np.pi)-np.pi
            # Explicit wrap avoids equality-induced negative steps on unmodified bits.
            delta=((batch[:,:,cols]-old[None,:,cols]+32)%64-32)*np.pi/32
            gradient=np.sum(gr[np.ix_(rows,cols)][None,:,:]*delta,axis=(1,2))
            physical=np.count_nonzero(np.linalg.norm((ff-original[None,...]),axis=-1)>1.e-10,axis=1)
            for i,k in enumerate(mask):
                if not physical[i]:continue
                touched=int(sum(int(v).bit_count() for v in word_changes[i]))
                move=dict(delta=j,targets=int(k),rows=rows.tolist(),a=int(left),b=int(right),
                          active_angles=int(np.count_nonzero(word_changes[i])),
                          active_bits=touched,predicted_rows=int(physical[i]))
                s0=float(flat[i]-1.5*burden[i]);s1=float(-gradient[i]-.7*burden[i])
                offered.append((s0,s1,move))
    return offered


def arm(m,a0,w0,t,pair,edges,opt):
    arr=a0.copy(); w=w0.copy(); n=pair.n
    history=[];moves=[]
    for step in range(1,opt.steps+1):
        f,x,E,_,gr,cu=objective_geometry(arr,w,t,pair,edges,n)
        fw,fr=fit_union(t,f,w,1)
        if m=="frozen":
            offers=[]
        else:
            offers=proposals(arr,f,x,E,gr,cu,np.linalg.norm(w,axis=2).ravel(),pair,edges,n,opt)
        choose={}; admitted=None
        if offers:
            for index in (0,1):
                for _,_,p in sorted(offers,key=lambda v:v[index],reverse=True)[:opt.screen//2]:
                    mark=(p["delta"],p["targets"],p["a"],p["b"])
                    choose[mark]=p
        best=float(fr[-1]); unlocked=best
        evaluated=[]
        for mo in choose.values():
            zz,ff=update(arr,mo,f,pair,edges,n)
            ww,tr=fit_union(t,ff,w,1)
            err=tr[-1]
            if err<best-1.e-8:
                best=err; admitted=(zz,ww,mo)
            evaluated.append((err,mo))
        if admitted is not None:
            arr,w,p=admitted
            moves.append(p)
        else:
            w=fw
        rec=dict(step=step,offered=len(offers),evaluated=len(evaluated),
                 local_frozen_Ha=unlocked,selected_Ha=best,
                 lowest_candidate_Ha=min((p[0] for p in evaluated),default=None),
                 accepted=admitted[-1] if admitted is not None else None)
        history.append(rec);print(m,rec,flush=True)
    u=reconstruct_u_vectors(arr[n:]/32,edges).reshape(*w.shape[:2],n)
    f=pair.feature(u)
    e2=evaluate_words(load_inputs(dict(U=u,W=w,H2_I=w.sum(axis=1),H1_I=np.array(0.),
                          Hsym_lower=np.zeros(n*(n+1)//2))),arr,edges,BITS)["error_2"]
    np.testing.assert_array_equal(arr[:n],a0[:n])
    np.testing.assert_allclose(e2,history[-1]["selected_Ha"],atol=2.e-8,rtol=0.)
    dst=opt.out/f"{m}.npz"
    np.savez_compressed(dst,u=u,w=w,bits=np.array(BITS),actual=arr,tree_edges=edges,
                        words=arr[n:].reshape(*w.shape[:2],-1))
    u0=reconstruct_u_vectors(a0[n:]/32,edges).reshape(*w.shape[:2],n)
    changed=(np.abs(np.sum(u*u0,axis=2)) < 1.-2.e-14)
    return dict(E2_Ha=e2,sha256=digest(dst),history=history,moves=moves,
                actual_changed_rows=int(changed.sum()),actual_changed_groups=int(np.any(changed,axis=1).sum()),
                exact_symbolic_floor_Ha=support_floor(t,pair,arr[n:].reshape(*w.shape[:2],-1),edges,BITS)[0],
                union_span_floor_Ha=union_floor(t,f),
                fitted_rank=int(np.linalg.matrix_rank((w.transpose(0,2,1)@f).reshape(-1,len(t)),tol=1.e-8)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("seed",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--steps",type=int,default=5)
    p.add_argument("--maxrows",type=int,default=15)
    p.add_argument("--rank",type=int,default=10)
    p.add_argument("--carriers",type=int,default=14)
    p.add_argument("--screen",type=int,default=16)
    p.add_argument("--arms",nargs="+",default=["multi","frozen"])
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    assert digest(a.seed)==R23
    t,pair,_=read_target(a.s14)
    q=np.load(a.seed,allow_pickle=False)
    w=q["w"]; tab=q["actual"].astype(np.int64); edges=q["tree_edges"]
    assert w.shape==(20,31,15) and int(q["bits"])==BITS
    out=dict(archive_sha256=R23,s14_sha256=digest(a.s14),scope=__doc__,
             steps=a.steps,screen=a.screen,arms={})
    for name in a.arms:
        out["arms"][name]=arm(name,tab,w,t,pair,edges,a)
        write(a.out/"receipt.json",out)
        print(name,"FINAL",out["arms"][name]["E2_Ha"],flush=True)

if __name__=="__main__":
    main()
