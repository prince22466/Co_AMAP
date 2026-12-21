"""Fixed FeMoCo b6: spectral atom homotopies under an exact lookup budget."""
import argparse, json
from pathlib import Path
import numpy as np
from angle_gauge import gauge_words
from address_reseed import spectral_bank
from dead_branch_completion import dead_mask
from early_templates import nearest_builder
from innovation import marginal_bank
from quantized_pursuit import read_target, fit_block, quantize
from unlock_sixth import bill, emit, official, orbit, sha

def geodesic(base, aim, fraction):
    """Shortest unoriented geodesic between normalized real orbital directions."""
    d = base @ aim.T
    sign = np.where(d < 0., -1., 1.)
    angle = np.arccos(np.clip(abs(d), 0., 1.))
    scl = np.sinc(angle/np.pi)
    prev = (1.-fraction)*np.sinc((1.-fraction)*angle/np.pi)/scl
    nxt = fraction*np.sinc(fraction*angle/np.pi)/scl
    return prev[...,None]*base[:,None,:]+(sign*nxt)[...,None]*aim[None,:,:]

def make_bank(old, u, res, pair, edges, project, ids, modes, seed, fractions):
    atoms, sketch=spectral_bank(res, pair, modes, 2, seed)
    # Share the same compact dictionary across all geodesic fractions. Include
    # local incumbent orbitals and positive residual orbitals; avoid sprinkling
    # many unrelated canonical axes in the trial table.
    atoms=np.concatenate((atoms[:-pair.n],u),axis=0)
    # Endpoint control receives the same number of slots in this screening,
    # including duplicate endpoints. The exact current words are always present.
    nt=len(atoms)*len(fractions)+1
    rows=np.repeat(ids,nt)
    vec=np.concatenate([geodesic(u,atoms,h) for h in fractions]+[u[:,None,:]],axis=1)
    words=gauge_words(quantize(vec.reshape(-1,pair.n),edges,6)[0],edges,6)[0]
    words=project(words,edges,6,[],rows)
    # For paths with exactly zero incoming parent amplitude, retain the already
    # compiled high branch and low bit. Locked bits 1..3 remain invariant.
    dead=dead_mask(words,edges,6)
    words=np.where(dead,np.repeat(old,nt,axis=0),words)
    words[nt-1::nt]=old
    v=orbit(words,edges)
    z=pair.feature(v)@sketch
    chosen=marginal_bank(v,z,len(old),nt,True)
    return words[chosen],v[chosen],len(rows)

def merit(z,res):
    return float(2*np.sum((z@res)*z)-np.square(z@z.T).sum())

def feasible(cards):
    return [x for x in cards if x["angle_width"]<=128 and x["angle_T_pass"]<=x["cap_at_lambda52"]]

def solve(args):
    with np.load(args.archive,allow_pickle=False) as dat:d=dict(dat)
    t,pair,edges=read_target(args.source)
    np.testing.assert_array_equal(edges,d["tree_edges"])
    n=pair.n
    a=d["actual"].copy(); w=d["w"].copy(); r,b,c=w.shape
    assert (int(d["bits"]),int(d["mask"]),r,b,c)==(6,14,27,23,12)
    start=a.copy()
    rows=a[n:].reshape(r,b,n-1)
    u=orbit(a[n:],edges).reshape(r,b,n)
    np.testing.assert_allclose(u,d["u"],rtol=0.,atol=5e-14)
    project=nearest_builder(a&14,6,14)
    z=w.transpose(0,2,1)@pair.feature(u)
    res=t.copy()
    for block in z:res-=block.T@block
    trace=[dict(error_2_ha=float(np.linalg.norm(res)),resources=bill(a,w.shape))]
    args.out.mkdir()
    visits=[]
    for s in range(args.sweeps):
        ns=0; reject=0; accept=0; proposals=0; accepted_window_moves=0
        for g in (range(r) if s%2==0 else reversed(range(r))):
            old=z[g].copy()
            res+=old.T@old
            stationary,ww,zz=fit_block(res,pair.feature(u[g]),c)
            assert stationary>=merit(old,res)-1e-10
            if args.arm!="weights":
                ids=n+g*b+np.arange(b)
                cand,v,screen=make_bank(rows[g],u[g],res,pair,edges,project,ids,args.modes,
                                        args.seed+g+s*r,(.20,.50,1.) if args.arm=="paths" else (1.,1.,1.))
                ns+=screen
                # One full group proposal then, if it hits the resource ceiling,
                # shrink to proposals wholly within one batch's 64-address window.
                line=(ids//64)
                chunks=[np.ones(b,dtype=bool)]
                if len(np.unique(line))>1:chunks.extend(line==h for h in np.unique(line))
                tested=[]
                for idx,keep in enumerate(chunks):
                    proposal=np.where(keep[:,None],cand,rows[g])
                    uv=np.where(keep[:,None],v,u[g])
                    if np.array_equal(proposal,rows[g]): continue
                    val,cw,cz=fit_block(res,pair.feature(uv),c)
                    proposals+=1
                    if val<=stationary+1e-12:continue
                    tested.append((val,idx,cw,cz,proposal,uv))
                    if idx==0:
                        full_trial=a.copy();full_trial[ids]=proposal
                        cards=bill(full_trial,w.shape)
                        if feasible(cards):break
                        reject+=1
                for val,idx,cw,cz,proposal,uv in sorted(tested,key=lambda p:(-p[0],p[1])):
                    ag=a.copy(); ag[ids]=proposal
                    cards=bill(ag,w.shape)
                    if not feasible(cards):
                        if idx:reject+=1
                        continue
                    nedit=int(np.count_nonzero(proposal!=rows[g]))
                    nlsb=int(np.count_nonzero((proposal^rows[g])&1))
                    visits.append(dict(sweep=s+1,group=int(g),edit_count=nedit,lsb_changes=nlsb,
                                       stationary_gain=stationary,geometry_gain=val,chunk=idx,cards=cards))
                    rows[g],u[g]=proposal,uv
                    ww,zz=cw,cz
                    accept+=1
                    accepted_window_moves+=bool(idx)
                    break
            w[g]=ww
            z[g].fill(0);z[g,:len(zz)]=zz
            res-=zz.T@zz
        e2=float(np.linalg.norm(res))
        assert e2<=trace[-1]["error_2_ha"]+2e-10
        point=dict(sweep=s+1,error_2_ha=e2,rows_screened=ns,exact_psd_trials=proposals,
                   accepted_groups=accept,accepted_window_moves=accepted_window_moves,
                   chemistry_improving_budget_rejections=reject,resources=bill(a,w.shape))
        trace.append(point); print(json.dumps(point),flush=True)
    np.testing.assert_array_equal(a[:n],start[:n])
    np.testing.assert_array_equal(a&14,start&14)
    e2,uu=official(a,w,pair,edges,b)
    np.testing.assert_allclose(uu,u,rtol=0.,atol=5e-14)
    np.testing.assert_allclose(e2,np.linalg.norm(res),atol=2e-10)
    final=trace[-1]["resources"]
    win=min(feasible(final),key=lambda x:x["proxy_lambda52"])
    cnt=emit(a,win,args.out/"exact",args.check)
    dst=args.out/"diagnostic.npz"
    np.savez_compressed(dst,u=uu,w=w,bits=6,words=rows,tree_edges=edges,
                        actual=a,templates=a&14,mask=14)
    rec=dict(scope="fixed FeMoCo E2 and exact emitted lookup, not a full score",arm=args.arm,
             source_sha256=sha(args.source),input_sha256=sha(args.archive),
             archive_sha256=sha(dst),seed=args.seed,sweeps=args.sweeps,modes=args.modes,
             trace=trace,accepted=visits,E2_ha=e2,winning_lookup=win,emitted_counts=cnt,
             dirty_word_check="PASS" if args.check else "not_run")
    (args.out/"receipt.json").write_text(json.dumps(rec,indent=2)+"\n")
    print("Final",args.arm,e2,win["angle_T_pass"],flush=True)

def test():
    rng=np.random.default_rng(85519)
    u=rng.normal(size=(5,7));u/=np.linalg.norm(u,axis=1)[:,None]
    v=rng.normal(size=(6,7));v/=np.linalg.norm(v,axis=1)[:,None]
    d=abs(u@v.T)
    for h in (0.,.20,.5,1.):
        x=geodesic(u,v,h)
        np.testing.assert_allclose(np.linalg.norm(x,axis=2),1.,atol=1e-14)
        np.testing.assert_allclose(np.einsum("ij,ikj->ik",u,x),np.cos(h*np.arccos(d)),atol=1e-14)
    print("PASS: normalized shortest unoriented geodesics match exact angular fraction.")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path);p.add_argument("--archive",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--arm",choices=("weights","paths","endpoint"),default="paths")
    p.add_argument("--sweeps",type=int,default=2);p.add_argument("--modes",type=int,default=13)
    p.add_argument("--seed",type=int,default=820269)
    p.add_argument("--check",action="store_true");p.add_argument("--test",action="store_true")
    args=p.parse_args()
    if args.test:test()
    else:solve(args)
