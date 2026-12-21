"""Exact zero-Toffoli shape moves within an emitted fixed-FeMoCo lookup family.

A reversible binary linear transformation conjugates the public word target.
Neighboring ANGLE deltas can add the same waveform to the same output bit;
the XOR prefix then changes exactly one physical angle column, not the
one-body words, padding, or other angles.
"""
import argparse
from itertools import combinations
from pathlib import Path
import numpy as np
from dfthcsos.verify import load_inputs,evaluate_words
from rectangles import (
    BITS,J,R23,read_target,digest,reconstruct_u_vectors,objective_geometry,
    change_loss,fit_union,support_floor,union_floor,write,batch_deltas,bit_table,
)
from refit_rectangles import recolor


def packed(y):
    u=np.packbits(np.asarray(y,dtype=np.uint8).T,axis=1,bitorder="little")
    return [int.from_bytes(bytes(z),"little") for z in u]


def positions(mask,n):
    b=mask.to_bytes((n+7)//8,"little")
    final=np.unpackbits(np.frombuffer(b,dtype=np.uint8),bitorder="little",count=n)
    return np.flatnonzero(final)


def indexbits(mask):
    while mask:
        m=mask & -mask
        yield m.bit_length()-1
        mask^=m


def compose(y,control):
    wave=0
    for bit in indexbits(control):
        wave^=y[bit]
    return wave


def eliminate(pivots,w,control):
    while w:
        j=w.bit_length()-1
        old=pivots.get(j)
        if old is None:
            pivots[j]=(w,control)
            return True,control
        w^=old[0]; control^=old[1]
    return False,control


def null_functions(y,guard,k):
    """Exclude the target field from controls; constrain all guard addresses."""
    piv={}; independent={}; null=[]
    for j,w in enumerate(y):
        if k is not None and j==k:continue
        fresh,mask=eliminate(piv,w&guard,1<<j)
        if fresh:continue
        path=compose(y,mask)
        if path and eliminate(independent,path,mask)[0]:
            assert path&guard==0 and (k is None or mask&(1<<k)==0)
            null.append((path,mask))
    return null


def intersection(left,right):
    piv={}; basis=[]; seen={}
    shift=len(left)
    for i,(w,_) in enumerate(left+right):
        new,rels=eliminate(piv,w,1<<i)
        if new:continue
        a=b=wave=0
        for bit in indexbits(rels):
            if bit<shift:
                wave^=left[bit][0]; a^=left[bit][1]
            else:
                b^=right[bit-shift][1]
        if wave and eliminate(seen,wave,i)[0]:
            basis.append((wave,a,b))
    return basis


def support_candidates(basis,slots):
    """Offer original basis and XOR of up to three independent waveforms."""
    for x in basis:yield x
    for d in (2,3) if len(basis)<=16 else (2,):
        for opts in combinations(basis,d):
            w=a=b=0
            for row,i,j in opts:
                w^=row;a^=i;b^=j
            if 1<=w.bit_count()<=slots:
                yield (w,a,b)


def proposals(arr,gr,cu,n,method,many,spanlimit,maxbit):
    y=[packed(bit_table(d,BITS)) for d in batch_deltas(arr,J)]
    guard=(1<<n)-1
    offered=[]; dims=[]; nrows=len(arr)
    for k in range(J*BITS):
        bit=k%BITS; col=k//BITS
        if bit>maxbit:continue
        sets=[null_functions(q,guard,k) for q in y]
        for j in range(len(y)):
            angle=j*J+col
            if angle>=arr.shape[1]:continue
            if method=="paired":
                if j+1<len(y):
                    base=intersection(sets[j],sets[j+1])
                else:
                    base=[(w,a,0) for w,a in sets[j]]
                dims.append((j,k,len(sets[j]),len(base)))
                # All moves are reversible and affect exactly one true angle.
                steps=[angle]
            else:
                if angle%J>=(arr.shape[1]-1)%J+1 and j!=len(y)-1:
                    continue # preserve zero cumulative padding columns
                base=[(w,a,0) for w,a in sets[j]]
                dims.append((j,k,len(sets[j]),len(base)))
                steps=list(range(angle,arr.shape[1],J))
            if not base:continue
            vals=sorted(set(support_candidates(base,spanlimit)),key=lambda a:(a[0].bit_count(),a[0]))[:many]
            for wave,aa,bb in vals:
                rows=positions(wave,nrows)
                if len(rows)>spanlimit or len(rows)<2 or np.any(rows<n):continue
                if len(np.unique((rows-n)//31))<2:continue
                assert compose(y[j],aa)==wave and aa&(1<<k)==0
                if method=="paired" and j<len(y)-1:
                    assert compose(y[j+1],bb)==wave and bb&(1<<k)==0
                d=((1<<bit)*np.pi/32)*np.where(arr[np.ix_(rows,steps)]&(1<<bit),-1,1)
                vals0=float(np.sum(gr[np.ix_(rows,steps)]*d))
                vals1=vals0+.2*float(np.sum(cu[np.ix_(rows,steps)]*d**2))
                # Choice retained only after whole-geometry variable projection.
                offered.append((vals0,vals1,dict(
                    delta=int(j),target=int(k),steps=steps,bit=int(bit),rows=rows.tolist(),
                    a=int(aa),b=int(bb),support=int(wave.bit_count()))))
    return offered,dims


def geometry(tab,move,feat,pair,edges,n):
    rows=np.asarray(move["rows"]); cols=move["steps"]
    if len(cols)==1:
        return recolor(tab,(cols[0],move["bit"],rows,0,0),feat,pair,edges,n)
    trial=tab.copy()
    trial[np.ix_(rows,cols)]^=1<<move["bit"]
    ray=reconstruct_u_vectors(trial[rows]/32,edges)
    fs=feat.copy(); fs.reshape(-1,feat.shape[-1])[rows-n]=pair.feature(ray)
    return trial,fs


def arm(m,a0,w0,t,pair,edges,opt):
    arr=a0.copy(); w=w0.copy(); n=pair.n
    history=[]
    moves=[]
    for step in range(1,opt.steps+1):
        f,x,E,xe,gr,cu=objective_geometry(arr,w,t,pair,edges,n)
        fw,fr=fit_union(t,f,w,1)
        if m=="frozen":
            offers=[]; dims=[]
        else:
            offers,dims=proposals(arr,gr,cu,n,m,opt.pool,opt.spanlimit,opt.maxbit)
        choose={}; admitted=None
        if offers:
            for index in (0,1):
                for _,_,p in sorted(offers,key=lambda v:v[index])[:opt.screen//2]:
                    mark=(p["delta"],p["target"],p["a"],p["b"])
                    choose[mark]=p
            for _,_,p in sorted(offers,key=lambda p:(p[2]["support"],p[1]))[:opt.short]:
                mark=(p["delta"],p["target"],p["a"],p["b"])
                choose[mark]=p
        best=float(fr[-1]); unlocked=best
        evaluated=[]
        for i,p in enumerate(choose.values()):
            zz,ff=geometry(arr,p,f,pair,edges,n)
            ww,tr=fit_union(t,ff,w,1)
            err=tr[-1]
            if err<best-1.e-8:
                best=err; admitted=(zz,ww,p)
            evaluated.append((err,p["bit"],p["support"]))
        if admitted is not None:
            arr,w,p=admitted
            moves.append(p)
        else:
            w=fw
        rec=dict(step=step,max_null_dimension=max((p[2] for p in dims),default=0),
                 max_usable_dimension=max((p[3] for p in dims),default=0),
                 offered=len(offers),evaluated=len(evaluated),
                 local_frozen_Ha=unlocked,
                 selected_Ha=best,lowest_candidate_Ha=min((p[0] for p in evaluated),default=None),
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
    p.add_argument("--pool",type=int,default=12)
    p.add_argument("--maxbit",type=int,default=2)
    p.add_argument("--spanlimit",type=int,default=55)
    p.add_argument("--screen",type=int,default=9)
    p.add_argument("--short",type=int,default=3)
    p.add_argument("--arms",nargs="+",default=["paired","suffix","frozen"])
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
