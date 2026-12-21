"""Choose exact FeMoCo physical append rays using joint error-span capture."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, qr, norm
from quantized_pursuit import read_target, quantize

BASELINE="e708f2a3943502ae26e557e5cde82174653ed8ceae86187babe0354a6ca7ba87"

def select(bank,lift,root,targets,C,D,count, checkpoints):
    X=bank.copy()
    Y=X@lift
    q=[]
    indices=[]
    samples=[]
    for k in range(min(count,len(root))+1):
        if k in checkpoints:
            if k:
                a=np.asarray(q).T
                cc=C-a@(a.T@C)
                dd=D-a@((a.T@D)@a)@a.T
                gram_residual=np.hypot(np.sqrt(2.)*norm(cc),norm(dd))
                assert np.max(np.abs(a.T@a-np.eye(k)))<1.e-9
            else:
                gram_residual=np.hypot(np.sqrt(2.)*norm(C),norm(D))
            samples.append(dict(added=k,relaxed_physical_pool_Ha=gram_residual))
        if k==min(count,len(root)):
            break
        denom=np.sum(X*X,axis=1)
        num=np.sum(Y*Y,axis=1)
        score=np.divide(num,denom,out=np.full(len(num),-np.inf),where=denom>1.e-11)
        idx=int(np.argmax(score))
        if not np.isfinite(score[idx]):
            break
        z=X[idx]/np.sqrt(denom[idx])
        if q:
            Q=np.asarray(q)
            z-=Q.T@(Q@z);z/=norm(z)
        proj=X@z
        X-=np.outer(proj,z)
        Y-=np.outer(proj,z@lift)
        q.append(z);indices.append(idx)
    return indices,samples

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("seed",type=Path)
    p.add_argument("donor",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--modes",type=int,default=128)
    a=p.parse_args()
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    assert digest(a.seed)==BASELINE
    H,basis,_=read_target(a.s14)
    d=np.load(a.seed,allow_pickle=False);U=d["u"];n=basis.n
    edges=d["tree_edges"];bits=int(d["bits"])
    f=basis.feature(U.reshape(-1,n))
    Q=qr(f.T,mode="full",check_finite=False)[0]
    A=Q[:,:len(f)];V=Q[:,len(f):]
    VH=V.T@H;C=VH@A;D=VH@V;D=(D+D.T)/2
    K=2*C@C.T+D@D
    vals,Z=eigh(K,check_finite=False)
    lift=Z*np.sqrt(np.maximum(vals,0.))
    important=V@Z[:,-a.modes:][:,::-1]
    pool=[]
    for item in important.T:
        ev,U0=eigh(basis.unpack(item),check_finite=False)
        pick=np.argsort(np.abs(ev))[-6:]
        pool.extend(U0[:,pick].T)
    pool=np.asarray(pool)
    teacher=np.load(a.donor,allow_pickle=False)["U"].reshape(-1,n)
    arms={}
    for kind,u in (("from_joint_modes",pool),("from_verified_donor",teacher),("combined",np.vstack((pool,teacher)))):
        word,v=quantize(u,edges,bits)
        x=basis.feature(v)@V
        ids,samples=select(x,lift,v,word,C,D,177,(0,59,118,177))
        res=dict(pool_size=len(v),samples=samples,selected_pool_indices=ids,extra_word_tables=word[ids].tolist())
        arms[kind]=res
        print(kind,samples,flush=True)
    records=dict(seed_sha256=BASELINE,donor_sha256=digest(a.donor),
                 fixed_target_sha256=digest(a.s14),scope="Unrestricted all-group span screens on selected quantized physical rays, not E2 fits.",arms=arms)
    a.out.write_text(json.dumps(records,separators=(",",":"))+"\n")

if __name__=="__main__":
    main()
