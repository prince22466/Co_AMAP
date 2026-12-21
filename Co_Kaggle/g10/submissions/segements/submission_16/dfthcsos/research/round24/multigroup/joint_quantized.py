"""Simultaneous discrete Givens corrections for fixed FeMoCo molecular chemistry."""
import argparse
from pathlib import Path
import numpy as np
from spectral_bank import (
    fit_union, stock_pricing, union_floor, read_target, reconstruct_u_vectors,
    load_inputs, evaluate_words, sha, write, INTERIM_CAP,
)


def forward(theta,edges,n):
    """Vectorized Givens sweep and stored derivative wrt each rotation."""
    u=np.zeros((len(theta),n))
    u[:,0]=1.
    da=np.empty_like(theta); db=np.empty_like(theta)
    cs=np.cos(theta); sn=np.sin(theta)
    for k,(i,j) in enumerate(edges):
        a,b=u[:,i].copy(),u[:,j].copy()
        u[:,i]=cs[:,k]*a-sn[:,k]*b
        u[:,j]=sn[:,k]*a+cs[:,k]*b
        # A plane rotation derivative rotates the new state by 90 degrees.
        da[:,k]=-u[:,j]
        db[:,k]=u[:,i]
    return u, (da,db,cs,sn)


def reverse(grad_u,tape,edges):
    da,db,cs,sn=tape
    w=grad_u.copy()
    g=np.empty_like(da)
    for k in range(len(edges)-1,-1,-1):
        i,j=edges[k]
        a,b=w[:,i].copy(),w[:,j].copy()
        g[:,k]=a*da[:,k]+b*db[:,k]
        w[:,i]=a*cs[:,k]+b*sn[:,k]
        w[:,j]=-a*sn[:,k]+b*cs[:,k]
    return g


def state(u,w,pair):
    f=pair.feature(u.reshape(*w.shape[:2],pair.n))
    r,_,c=w.shape
    x=(w.transpose(0,2,1)@f).reshape(r*c,-1)
    return f,x


def objective(theta,w,t,edges,pair,gradient=False):
    if gradient:
        u,tape=forward(theta,edges,pair.n)
    else:
        u=reconstruct_u_vectors(theta/np.pi,edges)
    f,x=state(u,w,pair)
    e=x.T@x-t
    z=float(np.vdot(e,e))
    if not gradient:
        return z
    gx=4.*x@e
    gf=w@gx.reshape(len(w),w.shape[2],-1)
    h=pair.unpack(gf.reshape(len(u),-1))
    gu=2.*(h@u[...,None])[...,0]
    return z,reverse(gu,tape,edges)


def offered(gradient,limit):
    """Discrete balanced line search with independent per-row scaling.

    Seed rotations that are large relative to their row gradient, then rank
    possible signed updates globally. Every offer is checked against the actual
    simultaneous Hamiltonian loss, not the linearized surrogate.
    """
    s=np.abs(gradient)
    top=s.max(axis=1)
    if top.max(initial=0.)<1e-14:
        return
    fit=np.divide(s, top[:,None],out=np.zeros_like(s),where=top[:,None]>1e-14)
    ranking=np.argsort(np.argsort(-s,axis=1),axis=1)
    eligible=(ranking<3) & (fit>=.5)
    score=np.where(eligible,s,0.)
    ranked=np.argsort(score.ravel(),kind="stable")[::-1]
    ranked=ranked[score.flat[ranked]>0.]
    for count in sorted(set(min(len(ranked),k) for k in (64,128,256,512,1024,limit))):
        if count<=0: continue
        ids=ranked[:count]
        direction=np.zeros_like(gradient,dtype=np.int64)
        direction.flat[ids]=-np.sign(gradient.flat[ids]).astype(np.int64)
        yield direction



def row_merit(delta,v,rv,s,residual):
    """Exact squared Frobenius change for a single physical row."""
    d2=np.einsum("ij,ij->i",delta,delta)
    v2=np.einsum("ij,ij->i",v,v)
    dot=np.einsum("ij,ij->i",v,delta)
    dv=np.einsum("ij,ij->i",rv,delta)
    drd=np.einsum("ij,ij->i",delta@residual,delta)
    return 4*dv+2*s*drd+2*v2*d2+2*dot**2+4*s*dot*d2+s**2*d2**2


def exact_offered(arr,w,t,pair,edges,bits,gradient,limit):
    """Use one-row curvature before testing simultaneous exact proposals."""
    m=1<<bits
    u=reconstruct_u_vectors(arr/(m//2),edges)
    feats,x=state(u,w,pair)
    r,b,c=w.shape
    vectors=(w@x.reshape(r,c,-1)).reshape(r*b,-1)
    strengths=np.square(w).sum(axis=2).ravel()
    residual=x.T@x-t
    rv=(w@(x@residual).reshape(r,c,-1)).reshape(r*b,-1)
    ix=np.argsort(np.abs(gradient),axis=1)[:,-2:]
    order=np.repeat(np.arange(len(arr)),ix.shape[1])
    columns=ix.ravel()
    votes=-np.sign(gradient[order,columns]).astype(np.int64)
    gains=[]
    for start in range(0,len(order),128):
        sl=slice(start,start+128)
        rows=order[sl]
        trial=arr[rows].copy()
        trial[np.arange(len(rows)),columns[sl]]=(trial[np.arange(len(rows)),columns[sl]]+votes[sl])%m
        new=pair.feature(reconstruct_u_vectors(trial/(m//2),edges))
        delta=new-feats.reshape(len(arr),-1)[rows]
        gains.extend(row_merit(delta,vectors[rows],rv[rows],strengths[rows],residual))
    seen=set()
    candidates=[]
    for q in np.argsort(gains):
        if gains[q]>-1e-12: break
        row=int(order[q])
        if row in seen: continue
        seen.add(row); candidates.append(q)
    if not candidates:return
    q=np.asarray(candidates,dtype=int)
    max_size=min(len(q),limit)
    for count in sorted(set(min(max_size,i) for i in (1,8,32,64,128,256,512,max_size))):
        if count<=0: continue
        i=q[:count]
        direction=np.zeros_like(arr)
        direction[order[i],columns[i]]=votes[i]
        yield direction

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("archive",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--steps",type=int,default=10);p.add_argument("--max-words",type=int,default=1800)
    p.add_argument("--method",choices=("gradient","exact"),default="gradient")
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    t,pair,edges=read_target(a.s14)
    with np.load(a.archive,allow_pickle=False) as dat:
        w0=dat["w"]; tab0=dat["actual"]; bits=int(dat["bits"])
        np.testing.assert_array_equal(edges,dat["tree_edges"])
    step=np.pi/(1<<(bits-1)); m=1<<bits
    arr=tab0[pair.n:].copy()
    wc=w0.copy(); ww=w0.copy()
    residual=lambda tab,w:objective(tab*step,w,t,edges,pair)
    decode=lambda tab: reconstruct_u_vectors(tab/(1<<(bits-1)),edges)
    ff=lambda tab: pair.feature(decode(tab).reshape(*w0.shape[:2],pair.n))
    before=float(np.sqrt(residual(arr,ww)))
    ca0=stock_pricing(tab0,w0.shape,bits)[0]
    fc0=ff(arr)
    history=[]
    history_w=[]
    for i in range(a.steps):
        wc,control=fit_union(t,fc0,wc,1)
        history_w.append(control[-1])
        current,g=objective(arr*step,ww,t,edges,pair,True)
        choices=[]
        offers=(offered(g,a.max_words) if a.method=="gradient" else
                exact_offered(arr,ww,t,pair,edges,bits,g,a.max_words))
        for delta in offers:
            trial=(arr+delta)%m
            err=residual(trial,ww)
            choices.append((err,int(np.count_nonzero(delta)),trial))
        selected=False
        for err,changed,trial in sorted(choices,key=lambda x:x[0]):
            if err>=current-1e-10: break
            if (c:=stock_pricing(np.concatenate((tab0[:pair.n],trial)),ww.shape,bits)[0])["proxy_lambda52"]>INTERIM_CAP:
                continue
            arr=trial; selected=True
            break
        ww,trace=fit_union(t,ff(arr),ww,1)
        row=dict(step=i+1,proposals=[(float(np.sqrt(v)),move) for v,move,_ in choices],
             accepted=selected,accepted_word_count=changed if selected else 0,
             from_Ha=float(np.sqrt(current)),frozen_matched_Ha=control[-1],refit_Ha=trace[-1])
        history.append(row)
        print(row,flush=True)
    actual=np.concatenate((tab0[:pair.n],arr))
    u=decode(arr).reshape(*w0.shape[:2],pair.n)
    t1=load_inputs(dict(U=u,W=ww,H2_I=ww.sum(axis=1),H1_I=np.array(0.),
                        Hsym_lower=np.zeros(pair.n*(pair.n+1)//2)))
    e2=evaluate_words(t1,actual,edges,bits)["error_2"]
    np.testing.assert_allclose(e2,history[-1]["refit_Ha"],rtol=0.,atol=2e-8)
    np.testing.assert_array_equal(actual[:pair.n],tab0[:pair.n])
    fn=a.out/"joint.npz"
    np.savez_compressed(fn,u=u,actual=actual,w=ww,tree_edges=edges,bits=bits,words=arr.reshape(*w0.shape[:2],-1))
    write(a.out/"receipt.json",dict(source_sha256=sha(a.s14),input_sha256=sha(a.archive),
             output_sha256=sha(fn),shape=w0.shape,method=a.method,original_E2_Ha=before,final_E2_Ha=e2,
             original_price=ca0,steps=history,stock_price=stock_pricing(actual,w0.shape,bits)[0],
             matched_fixed_word_E2_Ha=history_w[-1],changed_rows=int(np.any(tab0[pair.n:]!=arr,axis=1).sum()),
             union_span_floor_Ha=union_floor(t,ff(arr))))
    print("Final exact words E2",e2,"vs frozen",history_w[-1],flush=True)


if __name__=="__main__":
    main()
