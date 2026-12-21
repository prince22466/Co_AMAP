"""Finite FeMoCo ray moves evaluated by exact rank-two Gram updates."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, norm
from quantized_pursuit import read_target, quantize, fit_block
from teacher_union import global_projection_floor, costs, word_e2
from union_retract import merit

SHA="592f96846c3eb8d1e8a2ae7c8eec126e6289cf3361dfb54f5fe459e70157a291"

def ranks(d,h,a,E,Eh=None):
    if Eh is None:
        Eh=E@h
    s2=np.sum(d*d,axis=1); p=d@h
    b2=2*(h@h)*s2+2*p*p+4*a*p*s2+a*a*s2*s2
    ex=2*d@Eh+a*np.sum((d@E)*d,axis=1)
    return b2-2*ex


def geodesic_proposals(u,M,angles,method):
    v=M@u
    g=v-u*(u@v)
    modes=[g]
    if method=="spectral":
        _,V=eigh(M,check_finite=False,subset_by_index=(len(u)-2,len(u)-1))
        for e in V.T[::-1]:
            e=e*np.sign(u@e) if abs(u@e)>1.e-12 else e
            modes.append(e-u*(u@e))
        Z=np.eye(len(u))-np.outer(u,u)
        _,U=eigh(Z@M@Z,check_finite=False,subset_by_index=(len(u)-1,len(u)-1))
        axis=U[:,0]
        if axis@g<0:axis=-axis
        modes.append(axis)
    out=[u.copy()]
    for m in modes:
        m=m-u*(u@m)
        mag=norm(m)
        if mag<1.e-14:continue
        ee=m/mag
        for z in angles:
            out.append(np.cos(z)*u+np.sin(z)*ee)
    return np.asarray(out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("archive",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--rounds",type=int,default=5);p.add_argument("--rows",type=int,default=5)
    p.add_argument("--seed-sha",default=SHA)
    p.add_argument("--arm",choices=("all","gradient","spectral","fixed"),default="all")
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    assert hashlib.sha256(a.archive.read_bytes()).hexdigest()==a.seed_sha
    t,pair,_=read_target(a.s14)
    d=dict(np.load(a.archive,allow_pickle=False));u0,w0,bits=d["u"],d["w"],int(d["bits"])
    edges=d["tree_edges"];n=pair.n
    r,b,c=w0.shape;nn=len(t)
    f0=pair.feature(u0)
    x0=w0.transpose(0,2,1)@f0;X=x0.reshape(-1,nn)
    E0=t-X.T@X
    results={}
    for mode in ("fixed","gradient","spectral") if a.arm=="all" else (a.arm,):
        u=u0.copy();w=w0.copy(); f=f0.copy();x=x0.copy()
        words=d["actual"][n:].reshape(r,b,n-1).copy()
        e=E0.copy();tr=[float(norm(e))];moves=[]
        for k in range(a.rounds):
            changed=0
            order=range(r) if k%2==0 else reversed(range(r))
            for g in order:
                if mode!="fixed":
                    allforce=(w[g]@x[g])@e
                    grad_mat=pair.unpack(allforce)
                    a0=np.einsum("bij,bj->bi",grad_mat,u[g],optimize=True)
                    a0-=np.sum(a0*u[g],axis=1)[:,None]*u[g]
                    order_slots=np.argsort(-np.linalg.norm(a0,axis=1))[:a.rows]
                    for slot in order_slots:
                        wg=w[g,slot]
                        h=wg@x[g];p0=e@h
                        pts=geodesic_proposals(u[g,slot],pair.unpack(p0),(.018,.035,.065,.115),mode)
                        ww,dec=quantize(pts,edges,bits)
                        df=pair.feature(dec)-f[g,slot]
                        predictions=ranks(df,h,wg@wg,e,p0)
                        pick=int(np.argmin(predictions))
                        change=predictions[pick]
                        if change < -1.e-12:
                            dd=df[pick]
                            delta=np.outer(h,dd)
                            correction=delta+delta.T+(wg@wg)*np.outer(dd,dd)
                            # Verify against a numerically stable exact contraction.
                            known=float(np.vdot(correction,correction)-2*np.vdot(e,correction))
                            assert abs(known-change)<1.e-9,(known,change)
                            e-=correction
                            x[g]+=np.outer(wg,dd)
                            f[g,slot]+=dd
                            u[g,slot]=dec[pick];words[g,slot]=ww[pick]
                            changed+=1
                e+=x[g].T@x[g]
                val,w1,x1=fit_block(e,f[g],c)
                if val>merit(x[g],e)+1.e-12:
                    w[g]=w1;x[g].fill(0.);x[g,:len(x1)]=x1
                e-=x[g].T@x[g]
            xx=x.reshape(-1,nn)
            delta_norm=norm((t-xx.T@xx)-e)
            assert delta_norm<1.e-8
            tr.append(float(norm(e)));moves.append(changed)
            print(mode,k,tr[-1],changed,flush=True)
        allwords=np.concatenate((d["actual"][:n],words.reshape(-1,n-1)))
        se=word_e2(w,u,allwords,edges,bits)
        assert abs(se-tr[-1])<2.e-8
        price=costs(allwords,w.shape,bits)[0]
        lo=global_projection_floor(t,f)
        dst=a.out/f"{mode}.npz"
        np.savez_compressed(dst,u=u,w=w,tree_edges=edges,bits=bits,actual=allwords,words=words)
        results[mode]=dict(E2_exact_Ha=se,trace=tr,shape=list(w.shape),new_physical_ray_moves=moves,
            global_projection_floor_Ha=lo,resources=[price],archive_sha256=hashlib.sha256(dst.read_bytes()).hexdigest())
        (a.out/"receipt.json").write_text(json.dumps(dict(seed_sha256=a.seed_sha,
            s14_sha256=hashlib.sha256(a.s14.read_bytes()).hexdigest(),arms=results),indent=2)+"\n")
        print(mode,"final",results[mode],flush=True)

if __name__=="__main__":
    main()
