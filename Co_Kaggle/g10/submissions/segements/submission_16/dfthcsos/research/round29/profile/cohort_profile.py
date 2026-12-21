"""Variable projection in 3–4 jointly moving FeMoCo b7 geometry groups."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import norm
from scipy.optimize import minimize
from quantized_pursuit import read_target
from teacher_union import global_projection_floor, costs, word_e2
from coupled_retract import fit_local, gram, group_obj, x_from
from paired_profile import project, physical_basis, envelope_probe

TOL=1.e-12


def affinity(u,x,res,pair,mode="normal"):
    """Couple groups whose response points outside similar fitted chart directions."""
    r,c,d=x.shape
    xf=x.reshape(r*c,d)
    xr=(xf@res).reshape(x.shape)
    # This projected residual action is unchanged by the arbitrary gauge
    # (orthogonal channel rotations) used for scoring normalization.
    n=[]
    for f,action in zip(pair.feature(u),xr):
        P=physical_basis(f)[2]
        n.append(action-(action@P.T)@P)
    n=np.asarray(n)
    def overlaps(f,g):
        t=(f.reshape(r*c,d)@g.reshape(r*c,d).T).reshape(r,c,r,c)
        return np.sqrt(np.square(t).sum(axis=(1,3)))
    ref=overlaps(x,x)
    diag=np.sqrt(np.maximum(np.diag(ref),1.e-18))
    a=ref/(diag[:,None]*diag[None,:])
    b=overlaps(xr,x)
    q=overlaps(n,n)
    diag=np.sqrt(np.maximum(np.diag(q),1.e-18))
    q/=diag[:,None]*diag[None,:]
    energy=np.linalg.norm(n,axis=(1,2))
    importance=energy/max(float(np.max(energy)),1.e-18)
    for t in (a,b,q):
        np.fill_diagonal(t,0.)
        t/=max(np.max(t),1.e-18)
    s=.20*a+.25*b+.55*q if mode=="normal" else .25*a+.75*b
    return s,importance


def cluster(s,imp,size=4):
    """Deterministic disjoint affinity cohorts, anchored by largest residual action."""
    order=[]
    left=set(range(len(imp)))
    while left:
        k=max(left,key=lambda j:(imp[j]+.40*float(np.max(s[j])), -j))
        groups=[k];left.remove(k)
        while left and len(groups)<size:
            k=max(left,key=lambda j:(.65*float(np.max(s[j,groups]))+.35*float(np.mean(s[j,groups]))+.22*imp[j],-j))
            groups.append(k);left.remove(k)
        order.append(tuple(groups))
    return order


def lattice(words,D,slope,mod):
    """Candidate generation only: common, signed mixed, and overlapping subwaves."""
    R=len(words)
    seen={words.tobytes()}
    s=[(f"line-{k:g}",np.full(R,k)) for k in (.35,.5,.65,.82,1.,1.15,1.35,1.6)]
    if R>1:
        row_alignment=-np.einsum("rbe,rbe->r",D,slope)/np.maximum(np.abs(D).sum(axis=(1,2)),1.e-12)
        top=np.argsort(row_alignment,kind="stable")[-max(1,R//2):]
        flag=np.zeros(R,dtype=bool);flag[top]=True
        for a,b in [(1.2,.65),(.65,1.2),(1.3,0.),(0.,1.3),(1.15,-.35),(-.35,1.15),(.75,1.35),(1.35,.75)]:
            s.append((f"wave-{a:g}-{b:g}",np.where(flag,a,b)))
        for i in range(R):
            a=np.zeros(R);a[i]=1.15
            s.append((f"only-{i}",a))
            a=np.ones(R);a[i]=0.
            s.append((f"skip-{i}",a))
    for label,amp in s:
        q=(words+np.rint(D*amp[:,None,None]).astype(np.int64))%mod
        sig=q.tobytes()
        if sig not in seen:
            seen.add(sig)
            yield label,q


def solve(words,oldw,res,pair,edges,h,steps,sweepprop,sweepaccept,geometry,span=8.,power=.40):
    angles=words*h
    base,u,W,X,tape,start=project(angles,res,pair,edges,oldw,sweepaccept,True)
    held,hu,hw,hx,_,ment=project(angles,res,pair,edges,W,sweepaccept,True)
    assert held<=base+2.e-8
    best=held,words,hu,hw,hx,ment,"frozen"
    rec=dict(iterations=0,evaluations=0,offers=0,opening_change_Ha=start["coefficient_change_Ha"])
    if geometry:
        R,B,E=angles.shape
        da,db=tape[:2]
        curve=8.*np.square(W@X).sum(axis=-1)[...,None]*(da.reshape(R,B,E)**2+db.reshape(R,B,E)**2)+1.e-10
        reference=np.median(curve[curve>1.e-8]) if np.any(curve>1.e-8) else 1.
        scale=np.clip((reference/np.maximum(curve,1.e-8))**power,.30,4.)
        _,slope=project(angles,res,pair,edges,W,sweepprop)
        def obj(zz):
            aa=angles+h*scale*zz.reshape(angles.shape)
            val,g=project(aa,res,pair,edges,W,sweepprop,False,.30,curve,h)
            return val-base,(g*h*scale).ravel()
        z=minimize(obj,np.zeros(angles.size),method="L-BFGS-B",jac=True,
                   bounds=list(zip((-span/scale).ravel(),(span/scale).ravel())),
                   options=dict(maxiter=steps,ftol=1.e-12,gtol=1.e-9,maxls=20))
        D=z.x.reshape(angles.shape)*scale
        count=0
        for label,q in lattice(words,D,slope,int(round(2*np.pi/h))):
            val,U,Wn,Xn,_,diag=project(q*h,res,pair,edges,W,sweepaccept,True)
            count+=1
            if val<best[0]-TOL:
                best=val,q,U,Wn,Xn,diag,label
        rec.update(iterations=int(z.nit),evaluations=int(z.nfev),offers=count,reason=str(z.message),
                   continuous_direction_max_bins=float(np.max(np.abs(D))))
    return best,rec


def run(t,pair,u,w,tab,edges,bits,sweeps,steps,span,blocks,arm,proposal,accept):
    u=u.copy();w=w.copy();words=tab[pair.n:].reshape(*w.shape[:2],-1).copy()
    x=x_from(u,w,pair);res=t-gram(x)
    h=np.pi/(1<<(bits-1));trace=[]
    for ix in blocks:
        sel=np.asarray(ix)
        res+=gram(x[sel])
        old=group_obj(x[sel],res)
        chosen,rec=solve(words[sel],w[sel],res,pair,edges,h,steps,proposal,accept,arm!="frozen",span)
        val,q,nu,nw,nx,diag,label=chosen
        exact=group_obj(nx,res)
        np.testing.assert_allclose(val,exact,atol=2.e-8,rtol=0.)
        assert exact<=old+2.e-8,(exact,old)
        per_group=np.count_nonzero(q!=words[sel],axis=(1,2)).tolist()
        rec.update(groups=list(ix),label=label,word_switches=int(sum(per_group)),
                   per_group_switches=per_group,fitted_optimum=diag,gain_sq=old-exact)
        u[sel],w[sel],x[sel],words[sel]=nu,nw,nx,q
        res-=gram(x[sel])
        rec["E2_Ha"]=float(norm(res))
        trace.append(rec);print(arm,rec,flush=True)
    refits=[]
    for _ in range(sweeps):
        _,w,x=fit_local(u,w,t,pair,1)
        refits.append(float(norm(t-gram(x))))
    actual=np.concatenate((tab[:pair.n],words.reshape(-1,len(edges))))
    exact=word_e2(w,u,actual,edges,bits)
    np.testing.assert_allclose(exact,refits[-1],atol=2.e-8,rtol=0.)
    return dict(u=u,w=w,bits=np.array(bits),actual=actual,words=words,tree_edges=edges),trace,refits,exact


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("seed",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--steps",type=int,default=95);p.add_argument("--sweeps",type=int,default=3)
    p.add_argument("--span",type=float,default=8.);p.add_argument("--inner-proposal",type=int,default=7)
    p.add_argument("--inner-accept",type=int,default=16)
    p.add_argument("--size",type=int,default=4);p.add_argument("--mode",choices=("normal","raw"),default="normal")
    p.add_argument("--limit",type=int,default=0,help="Cap active cohorts, identical in both arms")
    p.add_argument("--arms",nargs="+",default=("frozen","cohort"),choices=("frozen","cohort","singles"))
    a=p.parse_args()
    if min(a.steps,a.sweeps,a.inner_proposal,a.inner_accept,a.size)<1 or a.limit<0 or a.span<=0.:
        p.error("positive iteration, size and search limits required")
    a.out.mkdir(parents=True,exist_ok=False)
    t,pair,_=read_target(a.s14)
    d=dict(np.load(a.seed,allow_pickle=False));u=d["u"];w=d["w"]; tab=d["actual"]
    e=d["tree_edges"];bits=int(d["bits"])
    first=word_e2(w,u,tab,e,bits); x=x_from(u,w,pair);res=t-gram(x)
    scores,imp=affinity(u,x,res,pair,a.mode)
    order=cluster(scores,imp,a.size)
    if a.limit:order=order[:a.limit]
    hs=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    result=dict(seed_sha256=hs(a.seed),s14_sha256=hs(a.s14),scope=__doc__,initial_E2_Ha=first,
                steps=a.steps,sweeps=a.sweeps,span=a.span,order=order,mode=a.mode,
                inner_proposal=a.inner_proposal,inner_accept=a.inner_accept,
                residual_action_priority=imp.tolist(),arms={})
    f=a.out/"receipt.json"
    if "cohort" in a.arms:
        sel=np.asarray(order[0])
        words=tab[pair.n:].reshape(*w.shape[:2],-1)
        rel=res+gram(x[sel])
        h=np.pi/(1<<(bits-1))
        diag=envelope_probe(words[sel],w[sel],rel,pair,e,h,a.inner_proposal)
        result["envelope_probe_initial"]={"groups":sel.tolist(),**diag}
        if max(x["normalized_error"] for x in diag["directions"])>.04 or diag["analytic_relative_gradient_delta"]>.06:
            a.inner_proposal=max(12,a.inner_proposal)
            result["inner_proposal"]=a.inner_proposal
            result["envelope_probe_higher"]=envelope_probe(words[sel],w[sel],rel,pair,e,h,a.inner_proposal)
        print("envelope",result["envelope_probe_initial"],flush=True)
    print("Starting",first,order,flush=True)
    for arm in a.arms:
        out=a.out/f"{arm}.npz"
        blocks=[(i,) for block in order for i in block] if arm=="singles" else order
        arrays,trace,refits,exact=run(t,pair,u,w,tab,e,bits,a.sweeps,a.steps,a.span,blocks,arm,
                                     a.inner_proposal,a.inner_accept)
        np.savez_compressed(out,**arrays)
        lo=global_projection_floor(t,pair.feature(arrays["u"]))
        ct=costs(arrays["actual"],w.shape,bits)[:8]
        result["arms"][arm]=dict(E2_Ha=exact,trace=trace,refits=refits,output_sha256=hs(out),bounds={"union_Ha":lo},compiler=ct)
        f.write_text(json.dumps(result,indent=2)+"\n")
        print("final",arm,exact,lo,ct[0],flush=True)

if __name__=="__main__":
    main()
