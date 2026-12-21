"""Fresh global molecular basis: disjoint Jacobi rotations before sparse atlas."""
import argparse, json
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh
from polar_atlas import make_orbitals,optimize
from quantized_pursuit import read_target,quantize,fit_block
from unlock_sixth import bill,official,sha

def sparse_jacobi(t,pair,k,turn_limit):
    rng=np.random.default_rng(815)
    s,v=eigsh(t,k=k,which="LA",v0=rng.standard_normal(len(t)),tol=1e-8)
    m=pair.unpack(v.T)*np.sqrt(np.maximum(s,0))[:,None,None]
    diag=np.diagonal(m,axis1=-1,axis2=-2)
    a=diag[:,pair.i]-diag[:,pair.j]
    b=2*m[:,pair.i,pair.j]
    aa=np.square(a).sum(axis=0);bb=np.square(b).sum(axis=0);ab=(a*b).sum(axis=0)
    angle=.25*np.arctan2(2*ab,aa-bb)
    angle=np.rint(angle/(np.pi/32))*(np.pi/32)
    cs=np.cos(2*angle);sn=np.sin(2*angle)
    gain=(aa*cs*cs+bb*sn*sn+2*ab*cs*sn)-aa
    p=np.eye(pair.n); used=set(); moves=[]
    for h in np.argsort(-gain,kind="stable"):
        i,j=int(pair.i[h]),int(pair.j[h])
        if i==j or i in used or j in used or gain[h]<=1e-12:continue
        c,s=np.cos(angle[h]),np.sin(angle[h])
        p[i,i]=p[j,j]=c; p[i,j]=-s;p[j,i]=s
        used.update((i,j))
        moves.append((i,j,int(round(angle[h]*32/np.pi)),float(gain[h])))
        if len(moves)==turn_limit:break
    return p,moves

def pair_map(u,pair):
    i,j,d=pair.i,pair.j,pair.d
    q=u[i[:,None],i[None,:]]*u[j[:,None],j[None,:]]
    q+=(i!=j)[None,:]*u[i[:,None],j[None,:]]*u[j[:,None],i[None,:]]
    q*=d[:,None]/d[None,:]
    return csr_matrix(q)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--incumbent",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--modes",type=int,default=32)
    p.add_argument("--turn-limit",type=int,default=76)
    a=p.parse_args()
    t,pair,edges=read_target(a.source)
    u,moves=sparse_jacobi(t,pair,a.modes,a.turn_limit)
    m=pair_map(u,pair)
    tt=m.T@(t@m)
    gap=np.max(np.abs(tt-tt.T))
    assert gap<5e-13
    np.testing.assert_allclose(np.linalg.norm(tt),np.linalg.norm(t),atol=5e-12,rtol=0.)
    np.testing.assert_allclose(u.T@u,np.eye(len(u)),atol=5e-15,rtol=0.)
    ss,trace=optimize(tt,pair,27,23,12,2,"forest",6)
    ws,us=[],[]; r,b,c=27,23,12
    for ids,z in ss:
        orbital=make_orbitals(pair,ids)@u.T
        word,dec=quantize(orbital,edges,6)
        ws.append(word);us.append(dec)
    words,us=np.stack(ws),np.stack(us)
    f=pair.feature(us)
    weights=np.zeros((r,b,c)); x=[np.zeros((c,f.shape[-1])) for _ in range(r)]
    residual=t.copy()
    fit=[]
    for h in range(5):
        for g in (range(r) if h%2==0 else reversed(range(r))):
            residual+=x[g].T@x[g]
            _,weights[g],x[g]=fit_block(residual,f[g],c)
            residual-=x[g].T@x[g]
        fit.append(float(np.linalg.norm(residual))); print("decoded",h+1,fit[-1],flush=True)
    with np.load(a.incumbent,allow_pickle=False) as dat:
        one=dat["actual"][:pair.n]
    records=[]; arrays={}
    for order in ["given","lex","rlex"]:
        blocks=[]; vals=[]; orbit=[]
        for i in range(r):
            key=words[i] if order=="lex" else -words[i]
            idx=np.lexsort(tuple(key.T[::-1])) if order!="given" else np.arange(b)
            blocks.append(words[i,idx]); vals.append(weights[i,idx]); orbit.append(us[i,idx])
        block,val,orb=map(np.stack,(blocks,vals,orbit))
        actual=np.concatenate((one,block.reshape(r*b,-1)))
        records.extend(dict(row_order=order,**l) for l in bill(actual,(r,b,c)))
        arrays[order]=(actual,block,val,orb)
    win=min(records,key=lambda q:q["proxy_lambda52"])
    actual,block,val,orb=arrays[win["row_order"]]
    e2,uu=official(actual,val,pair,edges,b)
    np.testing.assert_allclose(e2,fit[-1],atol=1e-9,rtol=0.)
    np.testing.assert_allclose(orb,uu,atol=2e-14,rtol=0.)
    a.out.mkdir(exist_ok=True,parents=True)
    dst=a.out/"rotated.npz"
    np.savez_compressed(dst,bits=6,actual=actual,words=block,tree_edges=edges,w=val,u=orb)
    rec=dict(scope="fixed FeMoCo molecular chemistry only",source_sha256=sha(a.source),
             fixed_one_body_from_sha256=sha(a.incumbent),archive_sha256=sha(dst),modes=a.modes,
             turn_limit=a.turn_limit,disjoint_orbital_turns=moves,ideal_unquantized_trace=trace,decoded_refits_e2_ha=fit,
             actual_e2_ha=e2,atlas_at_lambda52=records,best_resource_scenario=win)
    (a.out/"rotated.json").write_text(json.dumps(rec,indent=2)+"\n")
    print("Final",e2,win,flush=True)

if __name__=="__main__": main()
