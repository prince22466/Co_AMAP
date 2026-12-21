"""Relieve fixed FeMoCo group coupling by targeted residual-spectral recharting."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, qr, norm
from scipy.sparse.linalg import eigsh, LinearOperator
from quantized_pursuit import read_target, quantize, fit_block
from teacher_union import global_projection_floor, costs, word_e2
from union_retract import merit


def atoms(e,group,features,pair,words,tree,bits,rank,proposals):
    """Ritz modes of the miss, orthogonal to the current group's full span."""
    q=qr(features.T,mode="economic",check_finite=False)[0]
    def mv(a):
        u=a-q@(q.T@a)
        y=e@u
        return y-q@(q.T@y)
    k=min(8,len(e)//4)
    vals,vec=eigsh(LinearOperator(e.shape,matvec=mv,dtype=np.float64),
                   k=k,which="LA",tol=2.e-6,v0=np.ones(len(e)))
    pool=[]
    for ev,z in zip(vals[::-1],vec.T[::-1]):
        if ev<=0:continue
        ee,V=eigh(pair.unpack(z),check_finite=False)
        for j in np.argsort(np.abs(ee))[-3:]:
            pool.append(V[:,j])
    slot=np.argsort(np.linalg.norm(group,axis=1))[:5]
    if not pool:
        return None,0
    cand,uv=quantize(np.asarray(pool),tree,bits)
    fnew=pair.feature(uv)
    best=None;considered=0
    for s in slot:
        keep=np.delete(features,s,axis=0)
        q0=qr(keep.T,mode="economic",check_finite=False)[0]
        v=fnew-(fnew@q0)@q0.T
        vnorm=np.linalg.norm(v,axis=1)
        v/=np.maximum(vnorm,1.e-16)[:,None]
        # Include couplings from the new component back into retained group.
        evp=v@e
        mixed=np.sum((evp@q0)**2,axis=1)
        diag=np.sum(evp*v,axis=1)
        proxy=2*mixed+np.maximum(0.,diag)**2
        proxy[vnorm<1.e-9]=-np.inf
        for ii in np.argsort(proxy)[-proposals:]:
            if not np.isfinite(proxy[ii]):continue
            f=features.copy(); f[s]=fnew[ii]
            score,c0,z0=fit_block(e,f,rank)
            considered+=1
            if best is None or score>best[0]:
                best=(score,s,cand[ii].copy(),uv[ii].copy(),f,c0,z0)
    return best,considered


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("archive",type=Path)
    p.add_argument("out",type=Path);p.add_argument("--seed-sha",required=True)
    p.add_argument("--sweeps",type=int,default=3);p.add_argument("--rechart-groups",type=int,default=14)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    assert hashlib.sha256(a.archive.read_bytes()).hexdigest()==a.seed_sha
    t,pair,_=read_target(a.s14)
    d=dict(np.load(a.archive,allow_pickle=False));u0,w0,bits=d["u"],d["w"],int(d["bits"])
    edges=d["tree_edges"];n=pair.n
    r,b,c=w0.shape;nn=len(t)
    f0=pair.feature(u0)
    x0=w0.transpose(0,2,1)@f0;X=x0.reshape(-1,nn)
    E0=t-X.T@X
    # Schedules both arms identically from the frozen group residual pull.
    priorities=np.argsort([-norm(z@E0) for z in x0]).tolist()
    results={}
    for mode in ("fixed","innovation"):
        u=u0.copy();w=w0.copy(); f=f0.copy();x=x0.copy()
        words=d["actual"][n:].reshape(r,b,n-1).copy()
        e=E0.copy();tr=[float(norm(e))];moves=[];tested=0
        for k in range(a.sweeps):
            changed=0
            order=priorities if k%2==0 else priorities[::-1]
            for g in order:
                e+=x[g].T@x[g]
                val,w1,x1=fit_block(e,f[g],c)
                if val>merit(x[g],e)+1.e-12:
                    w[g]=w1;x[g].fill(0.);x[g,:len(x1)]=x1
                if mode=="innovation" and g in priorities[:a.rechart_groups]:
                    # Use full exact fitting target to verify each proposed move.
                    proposal,num=atoms(e,w[g],f[g],pair,words[g],edges,bits,c,2)
                    tested+=num
                    if proposal and proposal[0]>merit(x[g],e)+1.e-12:
                        _,slot,wr,uv,ff,ww,xx=proposal
                        w[g]=ww;x[g].fill(0.);x[g,:len(xx)]=xx
                        u[g,slot]=uv;words[g,slot]=wr;f[g]=ff
                        changed+=1
                e-=x[g].T@x[g]
            xx=x.reshape(-1,nn)
            assert norm((t-xx.T@xx)-e)<1.e-8
            tr.append(float(norm(e)));moves.append(changed)
            print(mode,k,tr[-1],changed,tested,flush=True)
        allwords=np.concatenate((d["actual"][:n],words.reshape(-1,n-1)))
        se=word_e2(w,u,allwords,edges,bits)
        assert abs(se-tr[-1])<2.e-8
        price=costs(allwords,w.shape,bits)[0]
        lo=global_projection_floor(t,f)
        dst=a.out/f"{mode}.npz"
        np.savez_compressed(dst,u=u,w=w,tree_edges=edges,bits=bits,actual=allwords,words=words)
        results[mode]=dict(E2_exact_Ha=se,trace=tr,shape=list(w.shape),new_physical_ray_moves=moves,
            exact_proposals_tested=tested,global_projection_floor_Ha=lo,resources=[price],
            archive_sha256=hashlib.sha256(dst.read_bytes()).hexdigest())
        (a.out/"receipt.json").write_text(json.dumps(dict(seed_sha256=a.seed_sha,
            s14_sha256=hashlib.sha256(a.s14.read_bytes()).hexdigest(),arms=results),indent=2)+"\n")
        print(mode,"final",results[mode],flush=True)

if __name__=="__main__":
    main()
