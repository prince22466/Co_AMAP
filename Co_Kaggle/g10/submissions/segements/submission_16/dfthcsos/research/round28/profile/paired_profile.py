"""Coupled FeMoCo b7 variable projection in compressed per-group feature bases."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import cholesky, eigh, norm, solve_triangular
from scipy.optimize import minimize
from quantized_pursuit import read_target
from teacher_union import global_projection_floor, costs, word_e2
from coupled_retract import fit_local, gram, group_obj, pairing, x_from
from joint_quantized import forward, reverse

TOL=1.e-12


def physical_basis(f):
    """F = A P with an orthonormal P. Return A^{-T}, generalized for singular F."""
    try:
        l=cholesky(f@f.T,lower=True,check_finite=False)
        li=solve_triangular(l,np.eye(len(f)),lower=True,check_finite=False)
        if np.linalg.norm(li,np.inf)<1.e3:
            return l,li,li@f
    except np.linalg.LinAlgError:
        pass
    u,s,v=np.linalg.svd(f,full_matrices=False)
    keep=s>max(s[0]*2.e-10,1.e-14)
    return u[:,keep]*s[keep], (u[:,keep]/s[keep]).T, v[keep]


def select(m,c):
    """Exact constrained optimum in one reduced coefficient block."""
    gen,vec=eigh((m+m.T)*.5,subset_by_index=(max(0,len(m)-c),len(m)-1),check_finite=False)
    z=np.zeros((c,len(m)))
    mask=gen>0.0
    z[:np.count_nonzero(mask)]=vec[:,mask].T*np.sqrt(gen[mask])[:,None]
    return z


def project(angles,res,pair,edges,w0,inner=8,full=False,penalty=0.,curve=None,h=None):
    """Profile two fitted PSD blocks by alternating exact reduced updates."""
    R,B,E=angles.shape
    c=w0.shape[2]
    u,tape=forward(angles.reshape(R*B,E),edges,pair.n)
    u=u.reshape(R,B,pair.n)
    f=pair.feature(u)
    Fr=(f.reshape(R*B,-1)@res).reshape(f.shape)
    m=[physical_basis(v) for v in f]
    a,li,v=zip(*m)
    compressed=[(L@g)@P.T for L,g,P in zip(li,Fr,v)]
    s=[[None if i==j else v[i]@v[j].T for j in range(R)] for i in range(R)]
    # Initial coordinate factor exactly represents the supplied physical weights.
    z=[W.T@A for W,A in zip(w0,a)]
    end=0.
    k=-1
    for k in range(inner):
        end=0.
        for i in range(R) if k%2==0 else reversed(range(R)):
            g=compressed[i].copy()
            for j in range(R):
                if j!=i:
                    coeff=z[j]@s[j][i]
                    g-=coeff.T@coeff
            zz=select(g,c)
            # Gauge-invariant block-Gram change; no subtraction of nearly equal energies.
            end=max(end,float(norm(zz.T@zz-z[i].T@z[i])))
            z[i]=zz
        if end<2.e-8 and k>=1: break
    w=np.asarray([L.T@D.T for L,D in zip(li,z)])
    x=np.asarray([D@V for D,V in zip(z,v)])
    xf=x.reshape(R*c,-1)
    yr=np.asarray([W.T@F for W,F in zip(w,Fr)]).reshape(xf.shape)
    xy=xf@xf.T
    val=float(np.vdot(xy,xy)-2.*np.vdot(xf,yr))
    if full:
        return val,u,w,x,tape,dict(inner_sweeps=k+1,coefficient_change_Ha=end)
    gx=(4.*(xy@xf-yr)).reshape(x.shape)
    deriv=pair.unpack(w@gx)
    du=2*np.einsum("...ij,...j->...i",deriv,u,optimize=True)
    dg=reverse(du.reshape(R*B,pair.n),tape,edges).reshape(angles.shape)
    if penalty:
        freq=2.*np.pi/h
        val+=penalty/(freq*freq)*np.sum(curve*(1.-np.cos(freq*angles)))
        dg+=penalty/freq*curve*np.sin(freq*angles)
    return val,dg


def envelope_probe(words,oldw,res,pair,edges,h,inner):
    """Spot-check finite-iteration envelope errors on two held states."""
    a=words*h
    base,u,w,x,tape,stats=project(a,res,pair,edges,oldw,20,True)
    _,g_hi=project(a,res,pair,edges,w,20)
    _,g=project(a,res,pair,edges,w,inner)
    scale=max(float(norm(g_hi)),1.e-12)
    out={"analytic_relative_gradient_delta":float(norm(g_hi-g)/scale),
         "converged_gradient_norm":scale}
    flat=g_hi.ravel()/scale
    rnd=np.random.default_rng(815043).normal(size=flat.shape)
    rnd/=norm(rnd)
    errors=[]
    for direction in (flat,rnd):
        delta=direction.reshape(a.shape)*2.e-5
        plus,_=project(a+delta,res,pair,edges,w,20)
        minus,_=project(a-delta,res,pair,edges,w,20)
        fd=(plus-minus)/4.e-5
        errors.append(dict(finite_difference=float(fd),analytic=float(np.vdot(g,direction.reshape(g.shape))),
                           normalized_error=float(abs(fd-np.vdot(g.ravel(),direction))/scale)))
    out["directions"]=errors
    return out


def rank_pairs(words,w,x,res,pair,edges,h,order):
    """Choose a bounded subset by preconditioned paired derivative norm."""
    rows=[]
    for ix in order:
        sel=np.asarray(ix)
        rs=res+gram(x[sel])
        a=words[sel]*h
        old,u,W,X,tape,stats=project(a,rs,pair,edges,w[sel],6,True)
        _,g=project(a,rs,pair,edges,W,6)
        R,B,E=a.shape
        da,db=tape[:2]
        curve=8.*np.square(W@X).sum(axis=-1)[...,None]*(da.reshape(R,B,E)**2+db.reshape(R,B,E)**2)+1.e-10
        reference=np.median(curve[curve>1.e-8]) if np.any(curve>1.e-8) else 1.
        scale=np.clip((reference/np.maximum(curve,1.e-8))**.40,.30,4.)
        score=float(norm(scale*g*h)**2)
        rows.append((ix,score))
    return sorted(rows,key=lambda a:(-a[1],a[0]))


def block_offers(words,direction,mod):
    R=words.shape[0]
    seen={words.tobytes()}
    scale=[(f"line-{s:g}",np.full(R,s)) for s in (.40,.65,.82,1.,1.15,1.35,1.6)]
    if R==2:
        for i,j in [(1.,.67),(.67,1.),(1.2,.7),(.7,1.2),(.5,1.4),(1.4,.5),
                    (1.,0.),(0.,1.),(.65,0.),(0.,.65),(1.35,0.),(0.,1.35)]:
            scale.append((f"joint-{i:g}-{j:g}",np.array([i,j])))
    for label,amp in scale:
        q=(words+np.rint(direction*amp[:,None,None]).astype(np.int64))%mod
        sig=q.tobytes()
        if sig not in seen:
            seen.add(sig)
            yield label,q


def solve(words,oldw,res,pair,edges,h,steps,sweepprop,sweepaccept,geometry,span=7.,power=.40):
    angles=words*h
    base,u,w,x,tape,base_rec=project(angles,res,pair,edges,oldw,sweepaccept,True)
    R,B,E=angles.shape
    # Match the candidate coefficient schedule at frozen words too:
    # opening fit from the seed, then the same refinement budget from
    # the exact opening coefficients. This avoids counting extra warm
    # refitting alone as a geometry improvement.
    held,hu,hw,hx,_,held_rec=project(angles,res,pair,edges,w,sweepaccept,True)
    np.testing.assert_array_less(held,base+2.e-8)
    chosen=held,words,hu,hw,hx,held_rec,"frozen"
    if geometry:
        vr=w@x
        da,db=tape[:2]
        curve=8.*np.square(vr).sum(axis=-1)[...,None]*(da.reshape(R,B,E)**2+db.reshape(R,B,E)**2)+1.e-10
        reference=np.median(curve[curve>1.e-8]) if np.any(curve>1.e-8) else 1.
        precond=np.clip((reference/np.maximum(curve,1.e-8))**power,.30,4.)
        def obj(zz):
            aa=angles+h*precond*zz.reshape(angles.shape)
            val,g=project(aa,res,pair,edges,w,sweepprop,False,.30,curve,h)
            return val-base,(g*h*precond).ravel()
        z=minimize(obj,np.zeros(angles.size),method="L-BFGS-B",jac=True,
                   bounds=list(zip((-span/precond).ravel(),(span/precond).ravel())),
                   options=dict(maxiter=steps,ftol=1.e-12,gtol=1.e-9,maxls=20))
        D=z.x.reshape(angles.shape)*precond
        count=0
        for label,q in block_offers(words,D,int(round(2*np.pi/h))):
            val,nu,nw,nx,_,rec=project(q*h,res,pair,edges,w,sweepaccept,True)
            count+=1
            if val<chosen[0]-TOL:
                chosen=val,q,nu,nw,nx,rec,label
        return chosen,dict(iterations=int(z.nit),evaluations=int(z.nfev),offers=count,reason=str(z.message),
                           projection_change_at_start=base_rec["coefficient_change_Ha"])
    return chosen,dict(iterations=0,evaluations=0,offers=0,
                       projection_change_at_start=base_rec["coefficient_change_Ha"])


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
        rec.update(groups=list(ix),label=label,word_switches=int(np.count_nonzero(q!=words[sel])),
                   fitted_optimum=diag,gain_sq=old-exact)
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
    p.add_argument("--steps",type=int,default=80);p.add_argument("--sweeps",type=int,default=3)
    p.add_argument("--span",type=float,default=8.);p.add_argument("--inner-proposal",type=int,default=6)
    p.add_argument("--inner-accept",type=int,default=10)
    p.add_argument("--reverse",action="store_true")
    p.add_argument("--limit",type=int,default=0,help="Cap active pairs, identical in both arms")
    p.add_argument("--strongest",action="store_true",help="Rank pairs by preconditioned derivative norm before selecting a bounded subset")
    p.add_argument("--arms",nargs="+",default=("frozen","paired"),choices=("frozen","paired","single"))
    a=p.parse_args()
    if min(a.steps,a.sweeps,a.inner_proposal,a.inner_accept)<1 or a.limit<0 or a.span<=0.:
        p.error("positive iteration and search limits required")
    a.out.mkdir(parents=True,exist_ok=False)
    t,pair,_=read_target(a.s14)
    d=dict(np.load(a.seed,allow_pickle=False));u=d["u"];w=d["w"]; tab=d["actual"]
    e=d["tree_edges"];bits=int(d["bits"])
    first=word_e2(w,u,tab,e,bits); x=x_from(u,w,pair)
    order=pairing(x,t-gram(x))
    if a.reverse:order=[v[::-1] for v in order[::-1]]
    ranking=None
    if a.strongest:
        words=tab[pair.n:].reshape(*w.shape[:2],-1)
        multi=[ix for ix in order if len(ix)>1]
        pool=(multi or order) if a.limit else order
        ranking=rank_pairs(words,w,x,t-gram(x),pair,e,np.pi/(1<<(bits-1)),pool)
        order=[ix for ix,_ in ranking]
    if a.limit:order=order[:a.limit]
    hs=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    result=dict(seed_sha256=hs(a.seed),s14_sha256=hs(a.s14),scope=__doc__,initial_E2_Ha=first,
                steps=a.steps,sweeps=a.sweeps,span=a.span,order=order,
                inner_proposal=a.inner_proposal,inner_accept=a.inner_accept,
                gradient_ranked_pairs=ranking,arms={})
    f=a.out/"receipt.json"
    # Check finite-iteration derivatives under realistic group overlap. This
    # affects the work/accuracy of suggestions, never their acceptance.
    if "paired" in a.arms:
        sel=np.asarray(next((ix for ix in order if len(ix)==2),order[0]))
        words=tab[pair.n:].reshape(*w.shape[:2],-1)
        res=t-gram(x)+gram(x[sel])
        h=np.pi/(1<<(bits-1))
        diag=envelope_probe(words[sel],w[sel],res,pair,e,h,a.inner_proposal)
        result["envelope_probe_initial"]={"groups":sel.tolist(),**diag}
        if max(x["normalized_error"] for x in diag["directions"])>.04 or diag["analytic_relative_gradient_delta"]>.06:
            a.inner_proposal=max(12,a.inner_proposal)
            result["inner_proposal"]=a.inner_proposal
            result["envelope_probe_higher"]=envelope_probe(words[sel],w[sel],res,pair,e,h,a.inner_proposal)
        print("envelope",result["envelope_probe_initial"],flush=True)
    print("Starting",first,order,flush=True)
    for arm in a.arms:
        out=a.out/f"{arm}.npz"
        blocks=[(i,) for block in order for i in block] if arm=="single" else order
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
