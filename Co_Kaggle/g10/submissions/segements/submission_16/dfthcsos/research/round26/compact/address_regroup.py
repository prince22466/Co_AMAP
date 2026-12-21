"""Repartition original FeMoCo orbitals by exact address-side affine maps."""
from __future__ import annotations
import argparse, hashlib, itertools, json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, norm
from dfthcsos.verify import load_inputs, evaluate_words
from quantized_pursuit import read_target
from compact_lookup_frontier import score_card

SEED_SHA="a89d5a213bc7879ea8da114c70cd848983de39abc3e6fe7bbd548aa0e82adb5c"
BITS=6; J=8; A=696; N=76; WIDTH=10
CAP=111853319.61051792

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def perm_map(masks):
    """High address bits 7,8,9 control translations on low bits 0..6."""
    ids=np.arange(1<<WIDTH)
    p=ids.copy()
    for k,m in enumerate(masks):
        if not 0<=m<128:
            raise ValueError(masks)
        p^=np.where((ids>>(k+7))&1,m,0)
    if np.any(p[:N]!=ids[:N]) or np.any(p[N:A]>=A) or np.any(p[A:]<A):
        raise ValueError(f"changes live partition: {masks}")
    assert np.array_equal(p[p],ids)
    return p

def pairs(masks):
    return [(i+7,j) for i,m in enumerate(masks) for j in range(7) if (m>>j)&1]

def masks_draw(count, seed):
    rng=np.random.default_rng(seed)
    got={(0,0,0)}
    # m2 = m0 xor shift on last partially populated bank. That bank
    # contains exactly seven complete low-3 blocks, hence shift < 8.
    for a,b,c in itertools.product((0,1,2,4,8,16,32,64),(0,1,2,4,8,16,32,64),range(8)):
        got.add((a,b,a^c))
    for _ in range(count):
        a,b,c=map(int,(rng.integers(128),rng.integers(128),rng.integers(8)))
        got.add((a,b,a^c))
    return sorted(got)

def warm_psd(local, channels):
    g=local@local.T
    z,q=eigh((g+g.T)*.5,check_finite=False,
             subset_by_index=(max(0,len(g)-channels),len(g)-1))
    use=z>1.e-14
    return q[:,use]*np.sqrt(z[use])

def update_psd(block, channels):
    z,q=eigh((block+block.T)*.5,check_finite=False,
             subset_by_index=(max(0,len(block)-channels),len(block)-1))
    use=z>1.e-14
    return q[:,use]*np.sqrt(z[use])

def fit_core(local, tr, prior, C, sweeps):
    r,b,d=local.shape
    sv=[]
    for f in local:
        q,s,v=np.linalg.svd(f,full_matrices=False)
        use=s>2.e-10*s[0]
        sv.append((q[:,use],s[use],v[use]))
    mats=[v for _,_,v in sv]
    oris=[warm_psd(s[:,None]*(q.T@w),C) for (q,s,v),w in zip(sv,prior)]
    # Maintain direct residual in a shared compressed span. This captures
    # intergroup coupling exactly for every shape/permutation.
    x=[w.T@v for w,v in zip(oris,mats)]
    res=tr.copy()
    for a in x:res-=a.T@a
    trace=[float(norm(res))]
    for k in range(sweeps):
        for i in range(r) if k%2==0 else reversed(range(r)):
            z=x[i];v=mats[i]
            res+=z.T@z
            a=update_psd((v@res)@v.T,C)
            oris[i]=a;x[i]=a.T@v
            res-=x[i].T@x[i]
        trace.append(float(norm(res)))
    assert np.max(np.diff(trace),initial=0.)<5.e-9,trace
    store=np.zeros((r,b,C))
    for k,((q,s,v),w) in enumerate(zip(sv,oris)):
        store[k,:,:w.shape[1]]=(q/s)@w
    return store,trace

def chemistry(d,t,pair,perm,w):
    r,b,_=w.shape
    u=d["u"].reshape(-1,N)[perm[N:A]-N].reshape(r,b,N)
    words=d["actual"][perm[:A]]
    inputs=load_inputs(dict(U=u,W=w,H2_I=w.sum(axis=1),H1_I=np.array(0.),
                             Hsym_lower=np.zeros(N*(N+1)//2)))
    e2=evaluate_words(inputs,words,d["tree_edges"],BITS)["error_2"]
    return u,words,e2

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("seed",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--trials",type=int,default=2000);p.add_argument("--screen",type=int,default=3)
    p.add_argument("--sweeps",type=int,default=6)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    assert digest(a.seed)==SEED_SHA
    d=dict(np.load(a.seed,allow_pickle=False)); w=d["w"];R,B,C=w.shape
    assert (R,B,C)==(20,31,15) and int(d["bits"])==BITS and len(d["actual"])==A
    t,pair,edges=read_target(a.s14)
    f=pair.feature(d["u"]).reshape(R*B,-1)
    w0=np.zeros((R*B,R*C))
    for i in range(R):w0[i*B:(i+1)*B,i*C:(i+1)*C]=w[i]
    x=w0.T@f
    qr=np.linalg.qr(f.T,mode="reduced")[0]
    packed=f@qr
    h=(qr.T@t)@qr
    # Explicit residual rather than a difference between two large norms.
    z=t-qr@(qr.T@t)
    outer=np.hypot(norm(z),norm(z@qr))
    assert norm(f-packed@qr.T)<1.e-9
    res=t-x.T@x
    base=float(norm(res)); c0=chemistry(d,t,pair,perm_map((0,0,0)),w)[2]
    assert abs(c0-base)<2.e-8
    print("actual seed E2",c0,"shared span floor",outer,flush=True)
    coef=(w0@w0.T)**2
    # Cheap heuristic prioritizes preserving strong teacher row bonds,
    # optionally looking for positive new interactions in actual residual.
    extra=np.maximum(0,(f@res)@f.T)**2
    extra[coef>0]=0
    extra/=(np.sum(extra)/max(np.sum(coef),1.e-16))
    seed=20261221
    masks=masks_draw(a.trials,seed)
    bank=np.array([perm_map(m)[N:A]-N for m in masks])
    results={}
    for rr,bb,cc in ((20,31,15),(31,20,10),(62,10,7)):
        by=(bank.reshape(len(bank),rr,bb))
        # Sum exact entries of the teacher covariance mass centered
        # along each candidate's groups, in one bounded memory block.
        cv,rv=[],[]
        for span in np.array_split(by,32):
            rows=(span[:,:,:,None],span[:,:,None,:])
            cv.extend(coef[rows].sum(axis=(1,2,3)).tolist())
            rv.extend(extra[rows].sum(axis=(1,2,3)).tolist())
        cv,rv=np.asarray(cv),np.asarray(rv)
        chosen={0:"identity"}
        for k,rho in enumerate((0.,.3,1.,2.,8.)):
            vals=cv+rho*rv
            for i in np.argsort(-vals,kind="stable")[:4]:
                chosen.setdefault(int(i),f"hybrid-{rho:g}")
        rng=np.random.default_rng(seed+rr)
        for i in rng.choice(len(bank),size=4,replace=False):
            chosen.setdefault(int(i),"random")
        screen=[]
        for i,label in chosen.items():
            idx=by[i]
            z=packed[idx];pr=w0[idx]
            _,hist=fit_core(z,h,pr,cc,a.screen)
            item=dict(masks=masks[i],arm=label,teacher_cut_mass=float(np.sum(coef)-cv[i]),
                exposed_positive_coupling=float(rv[i]),start_Ha=float(np.hypot(outer,hist[0])),
                E2_Ha=float(np.hypot(outer,hist[-1])))
            screen.append((float(item["E2_Ha"]),i,item))
        screen.sort(key=lambda t:(t[0],t[1]))
        subset=[screen[0],next((x for x in screen if x[1]==0),screen[0])]
        if subset[0][1]==subset[1][1] and len(screen)>1:subset[1]=screen[1]
        cast=[]
        for _,i,rec in subset:
            idx=by[i]
            ww,fit=fit_core(packed[idx],h,w0[idx],cc,a.sweeps)
            pp=perm_map(masks[i]);u,words,e2=chemistry(d,t,pair,pp,ww)
            tr=np.hypot(outer,fit)
            assert abs(e2-tr[-1])<2.e-8
            px=score_card(ww.shape,BITS,J,1226,128,"exact input conjugation / unchanged lookup")
            name=f"R{rr}-" + ("identity" if not i else f"affine-{i}")
            path=a.out/(name+".npz")
            np.savez_compressed(path,u=u,w=ww,tree_edges=d["tree_edges"],bits=np.array(BITS),
                actual=words,words=words[N:].reshape(rr,bb,-1))
            it=rec|dict(final_word_E2_Ha=e2,word_trace_Ha=tr.tolist(),archive_sha256=digest(path),
                caps=px,output=name)
            print(name,it,flush=True);cast.append(it)
        results[f"R{rr}"]=dict(shape=[rr,bb,cc],screen_cases=len(masks),fitted_screen=[r[2] for r in screen],
            finalist=cast)
    (a.out/"receipt.json").write_text(json.dumps(dict(seed_sha256=digest(a.seed),s14_sha256=digest(a.s14),
        seed_E2_Ha=c0,global_fixed_union_floor_Ha=outer,seed_for_selection=seed,
        scoped_effect="address-side permutation; global packed span invariant",
        cap_at_30x=CAP,results=results),indent=2)+"\n")

if __name__=="__main__":
    main()
