"""Overlapping six-group FeMoCo retraction with a global-span proposal guide."""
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
from paired_profile import project, envelope_probe
from cohort_profile import affinity

TOL=1.e-12


def global_guide(t,f):
    """Orthogonal projection onto all packed physical features, not per group."""
    z=f.reshape(-1,f.shape[-1]).T
    q,r=np.linalg.qr(z,mode="reduced")
    dia=np.abs(np.diag(r))
    if len(dia) and np.min(dia)<2.e-10*max(1.,np.max(dia)):
        u,s,_=np.linalg.svd(z,full_matrices=False)
        q=u[:,s>max(1.e-14,2.e-10*s[0])]
    h=q.T@(t@q)
    nn=t-q@(h@q.T)
    guide=(nn+nn.T)*.5
    # T - PTP is exactly orthogonal to the projected-space matrix block.
    err=float(norm(q.T@(guide@q)))
    assert err<2.e-8,err
    return q,guide,err


def global_affinity(u,x,t,q,pair):
    r,c,d=x.shape
    xf=x.reshape(r*c,d)
    res=t-gram(x)
    s,imp=affinity(u,x,res,pair,mode="normal")
    xr=xf@res
    ng=xr-(xr@q)@q.T
    h=(ng@ng.T).reshape(r,c,r,c)
    gg=np.sqrt(np.square(h).sum(axis=(1,3)))
    v=np.sqrt(np.maximum(np.diag(gg),1.e-18))
    gg/=v[:,None]*v[None,:]
    np.fill_diagonal(gg,0.)
    gg/=max(np.max(gg),1.e-18)
    glob=np.linalg.norm(ng.reshape(x.shape),axis=(1,2))
    glob/=max(np.max(glob),1.e-18)
    return .55*gg+.45*s,.68*glob+.32*imp


def schedule(s,imp,owners,size=6,repeat=1):
    """Cover new groups, retaining one previously moved partner per later block."""
    n=len(imp)
    usage=np.zeros(n,dtype=int)
    groups=[]
    pending=set(range(n))
    while pending:
        known=sum(usage>0)
        feasible=min(size,n)
        count=min(len(pending), feasible-(min(repeat,known) if groups else 0))
        first=max(pending,key=lambda i:(imp[i],-i))
        block=[first]
        old_count={owners[first]:1}
        def pick(pool):
            if not pool:return None
            preferred=[i for i in pool if old_count.get(owners[i],0)<2]
            if preferred:pool=preferred
            def objective(i):
                w=s[i,block]
                distinct=float(owners[i] not in old_count)
                return .60*float(np.max(w))+.40*float(np.mean(w))+.20*imp[i]+.18*distinct,-i
            return max(pool,key=objective)
        def add(i):
            block.append(i)
            old_count[owners[i]]=old_count.get(owners[i],0)+1
        while len(block)<count:
            i=pick(sorted(pending-set(block)))
            if i is None:break
            add(i)
        while len(block)<feasible:
            i=pick([j for j in range(n) if usage[j]==1 and j not in block])
            if i is None:i=pick(sorted(pending-set(block)))
            if i is None:break
            add(i)
        groups.append(tuple(block))
        usage[block]+=1
        pending.difference_update(block)
    assert np.min(usage)>=1 and np.max(usage)<=2
    return groups,usage


def integer_offers(words,paths,slope,mod):
    """Budget-matched candidate families; guides never enter acceptance."""
    seen={words.tobytes()}
    R=len(words)
    for name,D in paths:
        amplit=[(f"line-{s:g}",np.full(R,s)) for s in (.40,.60,.82,1.,1.2,1.45)]
        if R>1:
            alignment=-np.einsum("rbe,rbe->r",D,slope)/np.maximum(np.abs(D).sum(axis=(1,2)),1.e-12)
            hi=np.argsort(alignment,kind="stable")[-max(1,R//2):]
            flag=np.zeros(R,dtype=bool);flag[hi]=True
            for a,b in [(1.15,.62),(.62,1.15),(1.2,0.),(0.,1.2),(1.1,-.28),(-.28,1.1)]:
                amplit.append((f"wave-{a:g}-{b:g}",np.where(flag,a,b)))
        for label,amp in amplit:
            q=(words+np.rint(D*amp[:,None,None]).astype(np.int64))%mod
            sig=q.tobytes()
            if sig not in seen:
                seen.add(sig)
                yield f"{name}-{label}",q


def solve(words,oldw,res,guide,pair,edges,h,steps,sweepprop,sweepaccept,geometry,span,gamma):
    a=words*h
    base,u,W,X,tape,start=project(a,res,pair,edges,oldw,sweepaccept,True)
    held,hu,hw,hx,_,ment=project(a,res,pair,edges,W,sweepaccept,True)
    assert held<=base+2.e-8
    best=held,words,hu,hw,hx,ment,"frozen"
    rec=dict(iterations=0,evaluations=0,offers=0,opening_change_Ha=start["coefficient_change_Ha"])
    if not geometry:return best,rec
    R,B,E=a.shape
    da,db=tape[:2]
    curve=8.*np.square(W@X).sum(axis=-1)[...,None]*(da.reshape(R,B,E)**2+db.reshape(R,B,E)**2)+1.e-10
    reference=np.median(curve[curve>1.e-8]) if np.any(curve>1.e-8) else 1.
    scale=np.clip((reference/np.maximum(curve,1.e-8))**.40,.30,4.)
    _,slope=project(a,res,pair,edges,W,sweepprop)
    bounds=list(zip((-span/scale).ravel(),(span/scale).ravel()))
    paths=[]
    plan=[]
    tail=max(1,int(round(steps*.24))) if steps>=3 else 0
    head=steps-2*tail
    def track(name,H,n,z):
        origin=project(a,H,pair,edges,W,sweepprop)[0]
        def obj(zz):
            aa=a+h*scale*zz.reshape(a.shape)
            val,g=project(aa,H,pair,edges,W,sweepprop,False,.30,curve,h)
            return val-origin,(g*h*scale).ravel()
        z0=minimize(obj,z.copy(),method="L-BFGS-B",jac=True,
                    bounds=bounds,options=dict(maxiter=n,ftol=1.e-12,gtol=1.e-9,maxls=20))
        plan.append(dict(stage=name,budget=n,iterations=int(z0.nit),evaluations=int(z0.nfev),
                         reason=str(z0.message)))
        return z0.x.copy()
    shared=track("opening",res,head,np.zeros(a.size))
    if tail:
        for name,H in (("true",res),("outside",res+gamma*guide)):
            zz=track(name,H,tail,shared)
            paths.append((name,zz.reshape(a.shape)*scale))
    else:
        paths.append(("true",shared.reshape(a.shape)*scale))
    count=0
    gains={}
    for label,q in integer_offers(words,paths,slope,int(round(2*np.pi/h))):
        # Deliberately use the true block residual, not the guided objective.
        val,U,Wn,Xn,_,diag=project(q*h,res,pair,edges,W,sweepaccept,True)
        count+=1
        mode=label.split("-")[0]
        gains[mode]=min(val-held,gains.get(mode,0.))
        if val<best[0]-TOL:
            best=val,q,U,Wn,Xn,diag,label
    rec.update(iterations=sum(x["iterations"] for x in plan),evaluations=sum(x["evaluations"] for x in plan),
               offers=count,stage=plan,true_chemistry_candidate_delta_sq=gains)
    return best,rec


def run(t,guide,pair,u,w,tab,edges,bits,sweeps,steps,span,gamma,blocks,arm,proposal,accept):
    u=u.copy();w=w.copy();words=tab[pair.n:].reshape(*w.shape[:2],-1).copy()
    x=x_from(u,w,pair);res=t-gram(x)
    h=np.pi/(1<<(bits-1));trace=[]
    for ix in blocks:
        sel=np.asarray(ix)
        res+=gram(x[sel])
        old=group_obj(x[sel],res)
        chosen,rec=solve(words[sel],w[sel],res,guide,pair,edges,h,steps,proposal,accept,arm!="frozen",span,gamma)
        val,k,nu,nw,nx,diag,label=chosen
        exact=group_obj(nx,res)
        np.testing.assert_allclose(val,exact,atol=2.e-8,rtol=0.)
        assert exact<=old+2.e-8,(exact,old)
        per_group=np.count_nonzero(k!=words[sel],axis=(1,2)).tolist()
        rec.update(groups=list(ix),label=label,word_switches=int(sum(per_group)),
                   per_group_switches=per_group,fitted_optimum=diag,gain_sq=old-exact)
        u[sel],w[sel],x[sel],words[sel]=nu,nw,nx,k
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
    p.add_argument("s14",type=Path);p.add_argument("seed",type=Path)
    p.add_argument("first_receipt",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--steps",type=int,default=104);p.add_argument("--sweeps",type=int,default=3)
    p.add_argument("--span",type=float,default=9.);p.add_argument("--guide",type=float,default=1.0)
    p.add_argument("--size",type=int,default=6);p.add_argument("--repeat",type=int,default=1)
    p.add_argument("--inner-proposal",type=int,default=8);p.add_argument("--inner-accept",type=int,default=18)
    p.add_argument("--arms",nargs="+",default=("frozen","overlap"),choices=("frozen","overlap"))
    a=p.parse_args()
    if min(a.steps,a.sweeps,a.inner_proposal,a.inner_accept,a.size)<1 or not 0<=a.repeat<a.size or a.span<=0.:
        p.error("positive iteration, size and search limits required")
    a.out.mkdir(parents=True,exist_ok=False)
    t,pair,_=read_target(a.s14)
    d=dict(np.load(a.seed,allow_pickle=False));u=d["u"];w=d["w"]; tab=d["actual"]
    e=d["tree_edges"];bits=int(d["bits"])
    first=word_e2(w,u,tab,e,bits); x=x_from(u,w,pair)
    q,guide,err=global_guide(t,pair.feature(u))
    s,imp=global_affinity(u,x,t,q,pair)
    seed_doc=json.loads(a.first_receipt.read_text())
    hs=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    digest=hs(a.seed)
    assert seed_doc["arms"]["cohort"]["output_sha256"]==digest
    owners=np.full(len(u),-1)
    for ix,z in enumerate(seed_doc["order"]):
        owners[z]=ix
    assert np.min(owners)>=0
    order,usage=schedule(s,imp,owners,a.size,a.repeat)
    result=dict(seed_sha256=digest,s14_sha256=hs(a.s14),scope=__doc__,initial_E2_Ha=first,
                steps=a.steps,sweeps=a.sweeps,span=a.span,order=order,
                prior_order=seed_doc["order"],previous_schedule_receipt_sha256=hs(a.first_receipt),
                global_Q_rank=int(q.shape[1]),global_outside_Ha=float(norm(guide)),global_guide_orthogonality_Ha=err,
                guide=a.guide,repeat=a.repeat,membership_count=usage.tolist(),
                inner_proposal=a.inner_proposal,inner_accept=a.inner_accept,
                residual_action_priority=imp.tolist(),arms={})
    del q
    f=a.out/"receipt.json"
    if "overlap" in a.arms:
        sel=np.asarray(order[0])
        words=tab[pair.n:].reshape(*w.shape[:2],-1)
        rel=t-gram(x)+gram(x[sel])
        h=np.pi/(1<<(bits-1))
        diag=envelope_probe(words[sel],w[sel],rel,pair,e,h,a.inner_proposal)
        result["envelope_probe_initial"]={"groups":sel.tolist(),**diag}
        if max(x["normalized_error"] for x in diag["directions"])>.04 or diag["analytic_relative_gradient_delta"]>.06:
            a.inner_proposal=max(12,a.inner_proposal)
            result["inner_proposal"]=a.inner_proposal
            result["envelope_probe_higher"]=envelope_probe(words[sel],w[sel],rel,pair,e,h,a.inner_proposal)
        print("envelope",result["envelope_probe_initial"],flush=True)
    print("Starting",first,order,usage.tolist(),float(norm(guide)),flush=True)
    for arm in a.arms:
        out=a.out/f"{arm}.npz"
        arrays,trace,refits,exact=run(t,guide,pair,u,w,tab,e,bits,a.sweeps,a.steps,a.span,a.guide,order,arm,
                                     a.inner_proposal,a.inner_accept)
        np.savez_compressed(out,**arrays)
        lo=global_projection_floor(t,pair.feature(arrays["u"]))
        ct=costs(arrays["actual"],w.shape,bits)[:8]
        result["arms"][arm]=dict(E2_Ha=exact,trace=trace,refits=refits,output_sha256=hs(out),bounds={"union_Ha":lo},compiler=ct)
        f.write_text(json.dumps(result,indent=2)+"\n")
        print("final",arm,exact,lo,ct[0],flush=True)

if __name__=="__main__":
    main()
