"""Fixed FeMoCo low-three planes expanded by compact Walsh-address modulators."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from dfthcsos.verify import evaluate_words
from compact_cofit import first_words
from compact_integer import group_value_gradient
from quantized_pursuit import read_target, fit_block
from banked_anf import anf_coefficients, output_basis
from compact_qrom import bit_table
from compact_lookup_frontier import dfs_dims, mixed_count, score_card
from prefix_dfs import build_cached_prefix
from check_words import check

J,L=9,6
CAP=1271
BITS=5
UNIT=np.pi/16

def masks_for(ids):
    # All sixty-three nonconstant affine binary patterns and complements.
    p=np.asarray([[((mask&int(i)).bit_count()&1)==pol for i in ids]
                  for mask in range(1,1<<L) for pol in (1,0)])
    return p

def bill(table,shape,compile=False,folder=None):
    n=(len(table)-1).bit_length()
    q,cache=dfs_dims(n,J*BITS,L,0)
    ts=[]
    for j,d in enumerate(batch_deltas(table,J)):
        f=anf_coefficients(output_basis(bit_table(d,BITS))[0])
        t=cache+mixed_count(f,L,0)
        if compile:
            circ=build_cached_prefix(d,BITS,L,0,compress_output=True)
            assert (t,q)==(circ.operation_statistics().num_toffoli_like,circ.num_qubits)
            if folder is not None:
                circ.to_file(folder/f"angle_k_{j}.kmb",format="kmb")
        ts.append(t)
    return score_card(shape,BITS,J,sum(ts),q,"stock DFS",low=L,prefix=0)

def full(words,w,u,tab,edges,n):
    d,a=first_words(u,w,edges,BITS)
    a=(a&24)|(tab[:n]&7)
    return d,np.concatenate((a,words.reshape(-1,n-1)))

def unit_gradient(res,z,words,w,pair,edges):
    out=[]
    for g in range(len(words)):
        gg=res+z[g].T@z[g]
        _,grad=group_value_gradient(words[g]*UNIT,pair,edges,w[g],gg)
        out.append(grad)
    return np.concatenate(out)

def rotation_amplitude(words,edges):
    """Norm squared of the two active coordinates before each Givens step."""
    u=np.zeros((len(words),len(edges)+1))
    u[:,0]=1
    norm=np.empty_like(words,dtype=float)
    for k,(i,j) in enumerate(edges):
        a,b=u[:,i].copy(),u[:,j].copy()
        theta=words[:,k]*UNIT
        cos,sin=np.cos(theta),np.sin(theta)
        norm[:,k]=a*a+b*b
        u[:,i],u[:,j]=a*cos-b*sin,a*sin+b*cos
    return norm

def choose(grad,words,ids,p,mode,candidates,curvature=None,max_windows=3):
    flat=words.reshape(-1,words.shape[-1])
    cost=np.stack([grad*UNIT*(1<<b)*(1-2*((flat>>b)&1)) for b in range(3)])
    # Same finite pool (columns × bitplanes × parity masks) and trial budget.
    # Magnitude-only surrogate ignores whether a flip agrees with the descent sign.
    values=-cost
    if mode=="magnitude":
        values=np.abs(values)
    if curvature is not None:
        values=values-curvature
    blocks=np.unique(ids>>L)
    raw=[]
    for h in blocks:
        sel=(ids>>L)==h
        raw.append(np.einsum("mA,bAc->bcm",p[:,sel],values[:,sel],optimize=True))
    raw=np.stack(raw)
    if mode=="global":
        rank=raw.sum(axis=0)
        decode=lambda ij: tuple(np.arange(len(blocks)))
    elif mode in ("windowed","magnitude","curved","curved-single"):
        # Choose up to three windows where this reusable address parity predicts the most gain.
        win_order=np.argsort(-raw,axis=0,kind="stable")[:max_windows]
        rank=np.maximum(0,np.take_along_axis(raw,win_order,axis=0)).sum(axis=0)
        decode=lambda ij: tuple(sorted(int(k) for k in win_order[(slice(None),*ij)]
                                       if raw[(k,*ij)]>0))
    else:
        return []
    order=np.argsort(-rank.reshape(-1),kind="stable")[:candidates]
    result=[]
    for i in order:
        bit,col,mi=map(int,np.unravel_index(i,rank.shape))
        windows=decode((bit,col,mi))
        if rank[bit,col,mi]<=0 or not windows:continue
        one=np.zeros(len(ids),dtype=bool)
        for k in windows:
            one|=p[mi]&((ids>>L)==blocks[k])
        result.append((bit,col,mi,tuple(int(blocks[k]) for k in windows),one,float(rank[bit,col,mi])))
    return result

def gram_move_delta(res,old,new):
    a=float(np.sum((new@res)*new)-np.sum((old@res)*old))
    b=float(np.square(new@new.T).sum()+np.square(old@old.T).sum()-2*np.square(new@old.T).sum())
    return b-2*a

def solve(args,target,pair,edges,archive):
    n=pair.n
    if n!=76 or int(archive["bits"])!=BITS or int(archive["mask"])!=7:
        raise ValueError("This diagnostic requires the fixed FeMoCo R10 b5 low3 archive")
    words=archive["words"].copy()
    w=archive["w"].copy()
    r,b,c=w.shape
    shape=(r,b,c)
    ids=np.arange(n,n+r*b)
    ps=masks_for(ids)
    tab=archive["actual"]&7
    u=reconstruct_u_vectors(words.reshape(-1,n-1)/16,edges).reshape(r,b,n)
    z=w.transpose(0,2,1)@pair.feature(u)
    res=target-z.reshape(-1,z.shape[-1]).T@z.reshape(-1,z.shape[-1])
    out=[]
    for iteration in range(args.sweeps):
        score0=float(np.vdot(res,res))
        grad=unit_gradient(res,z,words,w,pair,edges) if args.mode!="weights" else None
        curvature=None
        if args.mode.startswith("curved"):
            # Diagonal Gauss–Newton contribution of a single row move.
            # If f=pack(uu^T), the rotated-feature displacement has
            # squared norm 2(1-(u dot u')^2). ||wX|| gives that row's
            # effect on the reconstructed pair Gram. The omitted cross
            # terms are tested by exact finite acceptance below.
            a=rotation_amplitude(words.reshape(-1,n-1),edges)
            anorm=np.square(w@z).sum(axis=-1).reshape(-1,1)
            curvature=np.stack([4*anorm*(1-np.square(1-a*(1-np.cos((1<<j)*UNIT))))
                                for j in range(3)])
        short=choose(grad,words,ids,ps,args.mode,args.candidates,curvature,
                     max_windows=1 if args.mode.endswith("single") else 3) if grad is not None else []
        # Exact screening on current coefficients, no chemical gradient accepted on its own.
        ranked=[]
        for bit,col,mi,windows,active,surr in short:
            ww=words.copy().reshape(-1,n-1)
            ww[active,col]^=1<<bit
            ww=ww.reshape(r,b,n-1)
            groups=np.unique(np.flatnonzero(active)//b)
            uu=reconstruct_u_vectors(ww[groups].reshape(-1,n-1)/16,edges).reshape(len(groups),b,n)
            proposal=w[groups].transpose(0,2,1)@pair.feature(uu)
            diff=gram_move_delta(res,z[groups].reshape(-1,z.shape[-1]),proposal.reshape(-1,z.shape[-1]))
            ranked.append((diff,bit,col,mi,windows,active,groups,uu,ww,proposal,surr))
        ranked.sort(key=lambda t:t[0])
        chosen=None
        for diff,bit,col,mi,windows,active,groups,uu,ww,proposal,surr in ranked:
            if diff>=-1e-12:break
            new_tab=tab.copy()
            all_ids=np.arange(n+r*b)
            selector=masks_for(all_ids)[mi]&np.isin(all_ids>>L,windows)
            new_tab[selector,col]^=1<<bit
            new_u=u.copy();new_u[groups]=uu
            _,table=full(ww,w,new_u,new_tab,edges,n)
            resource=bill(table,shape)
            if resource["angle_T_pass"]>args.cap:continue
            for g,q in zip(groups,proposal,strict=True):
                res+=z[g].T@z[g]-q.T@q
                z[g]=q
            orbit=float(np.vdot(res,res))
            np.testing.assert_allclose(orbit,score0+diff,atol=2e-10)
            words,u,tab=ww,new_u,new_tab
            chosen=dict(bit=bit,column=col,low_parity=mi//2+1,one_or_zero=(1,0)[mi%2],
                        active_high_windows=windows,rows=int(active.sum()),squared_change=float(diff),
                        screening_score=surr,lookup=resource["angle_T_pass"])
            break
        # Identical grouped PSD sweep in every arm.
        for g in range(r):
            res+=z[g].T@z[g]
            _,wg,zg=fit_block(res,pair.feature(u[g]),c)
            old=2*np.sum((z[g]@res)*z[g])-np.square(z[g]@z[g].T).sum()
            new=2*np.sum((zg@res)*zg)-np.square(zg@zg.T).sum()
            if new>=old-1e-12:
                new_z=np.zeros_like(z[g]);new_z[:len(zg)]=zg
                w[g],z[g]=wg,new_z
            res-=z[g].T@z[g]
        err=float(np.linalg.norm(res))
        assert err<=np.sqrt(score0)+1e-9
        event=dict(iteration=iteration+1,E2_ha=err,move=chosen,exact_trials=len(ranked),
                   best_frozen_squared_change=float(ranked[0][0]) if ranked else None)
        out.append(event)
        print(json.dumps(event),flush=True)
    d,table=full(words,w,u,tab,edges,n)
    np.testing.assert_array_equal(table&7,tab)
    metrics=evaluate_words(d,table,edges,BITS)
    np.testing.assert_allclose(out[-1]["E2_ha"],metrics["error_2"],atol=2e-10)
    path=args.out;path.mkdir(parents=True,exist_ok=False)
    fn=path/"diagnostic.npz"
    np.savez_compressed(fn,u=u,w=w,bits=BITS,tree_edges=edges,words=words,actual=table,templates=tab,mask=7)
    info=bill(table,shape,compile=True)
    result=dict(scope="fixed FeMoCo exact-word chemistry/emitted lookup diagnostic only",mode=args.mode,
                seed_sha256=hashlib.sha256(args.archive.read_bytes()).hexdigest(),
                s14_sha256=hashlib.sha256(args.s14.read_bytes()).hexdigest(),
                archive_sha256=hashlib.sha256(fn.read_bytes()).hexdigest(),
                budget=args.cap,sweeps=args.sweeps,candidates=args.candidates,
                E2_ha=metrics["error_2"],trace=out,lookup=info)
    if args.check:
        folder=path/"circuit";folder.mkdir()
        np.savez_compressed(folder/"submission.npz",angle_words=table)
        check_info=bill(table,shape,compile=True,folder=folder)
        assert info==check_info
        check(folder,seed=69142)
        result["dirty_padding_exact"]="PASS all 9×4096×2"
    (path/"receipt.json").write_text(json.dumps(result,indent=2)+"\n")

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("s14",type=Path);a.add_argument("archive",type=Path);a.add_argument("out",type=Path)
    a.add_argument("--mode",choices=("weights","global","windowed","magnitude","curved","curved-single"),required=True)
    a.add_argument("--sweeps",type=int,default=3);a.add_argument("--candidates",type=int,default=24)
    a.add_argument("--cap",type=int,default=CAP);a.add_argument("--check",action="store_true")
    p=a.parse_args()
    t,pair,edges=read_target(p.s14)
    with np.load(p.archive,allow_pickle=False) as src:
        solve(p,t,pair,edges,src)

if __name__=="__main__":
    main()
