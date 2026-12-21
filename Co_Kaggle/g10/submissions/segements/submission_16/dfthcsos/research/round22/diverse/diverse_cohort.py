"""Two-row FeMoCo geometry moves using cross-block Ritz directions and diversity."""
import argparse
import json
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, svd
from scipy.optimize import linear_sum_assignment
from quantized_pursuit import read_target, quantize, fit_block
from core_response_assign import core_basis
from dead_branch_completion import dead_mask
from unlock_sixth import orbit, official, bill, emit, sha
from group_witness import witness
from native_completion import Model
from decoded_support import exact_support


def spectrum_basis(rows, tol=1e-10):
    _, s, v = svd(rows, full_matrices=False, check_finite=False)
    return v[s>tol].T


def physical_seeds(h, core, pair, width):
    """Dominant outside-side packed directions of residual times fixed core."""
    z = h@core
    z -= core@(core.T@z)
    vals, vec = eigh(z.T@z, subset_by_index=(core.shape[1]-width, core.shape[1]-1),
                     check_finite=False)
    good=vals>1e-14
    modes=(z@vec[:,good]/np.sqrt(vals[good])).T
    _, vecs=np.linalg.eigh(pair.unpack(modes))
    dense=np.concatenate((vecs[:,:,0],vecs[:,:,-1]),axis=0)
    # Exact final support may be sparser after word rounding; do not threshold
    # a decoded orbital. These truncations apply only to the proposals.
    o=np.argsort(np.abs(dense),axis=1)[:,::-1]
    result=[]
    for k in (2,3,4,5,7,10):
        picked=o[:,:k]
        y=np.zeros_like(dense)
        np.put_along_axis(y,picked,np.take_along_axis(dense,picked,axis=1),axis=1)
        y/=np.linalg.norm(y,axis=1)[:,None]
        result.append(y)
    return np.concatenate(result), vals[good][::-1].tolist()


def seeds_by_group(t, features, weights, pair, edges, width):
    x=weights.transpose(0,2,1)@features
    r,b,c=weights.shape
    flat=x.reshape(r*c,-1)
    resid=t-flat.T@flat
    seeds=[]
    for g in range(r):
        q=spectrum_basis(features[g])
        y, crossvals=physical_seeds(resid+x[g].T@x[g],q,pair,width)
        ys=np.concatenate((y,-y),axis=0)
        base_words, decoded=quantize(ys,edges,6)
        num=len(y)
        np.testing.assert_allclose(pair.feature(decoded[:num]),pair.feature(decoded[num:]),atol=2e-14)
        # Keep both exact gauge choices, deduplicate identical quadratic rows.
        _, ix=np.unique(np.round(pair.feature(decoded[:num]),13),axis=0,return_index=True)
        words=np.stack((base_words[ix],base_words[ix+num]),axis=1)
        seeds.append((words,pair.feature(decoded[ix]),crossvals))
    return seeds


def extras_for_slots(seed_words, original, edges):
    m=len(seed_words)
    costs=[]
    new=[]
    pop=np.array([i.bit_count() for i in range(64)])
    for old in original:
        ws=seed_words.copy()
        dead=dead_mask(ws.reshape(m*2,-1),edges,6).reshape(ws.shape)
        ws=np.where(dead,old,ws)
        cost=pop[ws^old].sum(axis=-1)
        j=cost.argmin(axis=1)
        ix=np.arange(m)
        costs.append(cost[ix,j])
        new.append(ws[ix,j])
    return np.stack(new),np.stack(costs)


def scores(h,c,m=None):
    vals, vs = eigh((h+h.T)*.5, check_finite=False, subset_by_index=(len(h)-c,len(h)-1))
    w=np.maximum(vals,0.)**2
    gain=float(w.sum())
    if m is None:
        return gain
    uniq=np.sum((m@vs)*vs,axis=0).clip(0,1)
    return gain,float(w@uniq),int(np.sum(vals>1.e-10))


def residual_basis(f,q):
    outside=f-(f@q)@q.T
    n2=np.einsum("ij,ij->i",outside,outside)
    good=n2>1.e-12
    return outside[good]/np.sqrt(n2[good,None]),good


def two_rows(h,cross,sub,nov,cols):
    """Compress retained rows plus two candidate surplus directions exactly."""
    i,j = cols
    qlen=len(h)
    ix=np.r_[np.arange(qlen), qlen+i,qlen+j]
    ij=sub[np.ix_(cols,cols)]
    raw=np.block([[h,cross[:,cols]],[cross[:,cols].T,ij]])
    return raw,nov[np.ix_(ix,ix)]


def options(tminus, other, f, x, pool, c, max_pairs, diversity, coverage=None):
    # Hold a projected-channel core; choose the two most replaceable rows jointly.
    protect=core_basis(f,x,len(f)-2)
    slots=np.setdiff1d(np.arange(len(f)),protect)
    q=spectrum_basis(f[protect])
    all_q=spectrum_basis(f)
    pall=spectrum_basis(other)
    qra=tminus@all_q
    novelty=lambda q: q.T@q-(pall.T@q).T@(pall.T@q)
    base=scores(all_q.T@qra,c,novelty(all_q))
    ftest=pool[1]
    v,good=residual_basis(ftest,q)
    ix=np.flatnonzero(good)
    rq=tminus@q
    h=q.T@rq
    vin=tminus@v.T
    cross=q.T@vin
    sub=v@vin
    vb=np.column_stack((q,v.T))
    nov=novelty(vb)
    g=v@v.T
    amt={}
    if coverage is not None:
        source_sq, initial_labels, local_labels, offer_labels, factor=coverage
        known=np.any(local_labels[protect],axis=0)
        anchored=source_sq[:,known].sum(axis=1)
        for k in ix:
            missing=(offer_labels[k]&~initial_labels)
            amt[k]=2.*float(anchored[missing].sum())
    opts=[]
    for i,j in combinations(range(len(v)),2):
        cos=g[i,j]
        sn=np.sqrt(max(0.,1.-cos**2))
        if sn<1.e-7:
            continue
        raw,nm=two_rows(h,cross,sub,nov,(i,j))
        transform=np.eye(len(raw))
        transform[-2,-1]=-cos/sn
        transform[-1,-1]=1./sn
        val=scores(transform.T@raw@transform,c,transform.T@nm@transform)
        dg=val[0]-base[0]
        dn=val[1]-base[1]
        if dg>2.e-10:
            cover=0.
            if coverage is not None:
                both = offer_labels[ix[i]] & offer_labels[ix[j]] & ~initial_labels
                cover=amt[ix[i]]+amt[ix[j]]-2.*float(anchored[both].sum())
            opts.append((dg+diversity*dn+(factor*cover if coverage else 0.),dg,dn,cover,int(ix[i]),int(ix[j])))
    return slots,base,sorted(opts,reverse=True)[:max_pairs]


def norm(t,x):
    return float(np.linalg.norm(t-x.T@x))


def pad(x,c):
    return np.pad(x,((0,c-len(x)),(0,0)))



def recover_dead(actual, edges):
    """Lower the cost on a previously admitted geometry before further fitting."""
    n=len(edges)+1
    dead=dead_mask(actual,edges,6)
    dead[:n]=False
    model=Model(actual,dead,8)
    for k in range(model.k):
        for i in range(48):
            model.step(k,i,4)
    words=model.words()
    np.testing.assert_array_equal(words[~dead],actual[~dead])
    np.testing.assert_allclose(orbit(words,edges),orbit(actual,edges),atol=2e-14)
    return words

def scan(a):
    t,pair,edges=read_target(a.source)
    with np.load(a.archive,allow_pickle=False) as d:
        old=d["actual"]; w0=d["w"]; n=pair.n
        np.testing.assert_array_equal(edges,d["tree_edges"])
        assert int(d["bits"])==6
    r,b,c=w0.shape
    ff=pair.feature(orbit(old[n:],edges)).reshape(r,b,-1)
    words0=old[n:].reshape(r,b,-1)
    pools=seeds_by_group(t,ff,w0,pair,edges,a.width)
    def lookup(w):
        return bill(w,w0.shape,js=(8,))[0]
    cap=lookup(old)["cap_at_lambda52"] + a.raw_t_slack
    if a.coverage_weight:
        oldlive=exact_support(old[n:],edges,6)
        pairlabel=lambda f:f[...,pair.i]&f[...,pair.j]
        labels0=np.any(pairlabel(oldlive),axis=0)
        source_sq=np.square(t)
        offered=[pairlabel(exact_support(q[:,0],edges,6)) for q,_,_ in pools]
    a.out.mkdir(parents=True,exist_ok=True)
    stats=dict(scope="fixed FeMoCo word-only chemistry and exact J8 lookup",
               source_sha256=sha(a.source),input_sha256=sha(a.archive),shape=w0.shape,
               initial_E2_Ha=norm(t,(w0.transpose(0,2,1)@ff).reshape(r*c,-1)),
               raw_T_cap=cap,raw_T_slack=a.raw_t_slack,seeds_by_group=[dict(words=len(q[0]),crossvals=q[2]) for q in pools],
               widths=a.width,max_billed_pairs=a.max_billed_pairs,recovery_limit=a.recoveries,coverage_weight=a.coverage_weight,cost_weight=a.cost_weight,arms={})
    for name,beta in zip(a.names,a.diversities,strict=True):
        words=words0.copy(); features=ff.copy(); w=w0.copy()
        x=w.transpose(0,2,1)@features
        flat=x.reshape(r*c,-1)
        resid=t-flat.T@flat
        history=[]
        recovered=0
        last_recovery=lookup(old)["angle_T_pass"]
        for g in range(r):
            tminus=resid+x[g].T@x[g]
            _,basew,basez=fit_block(tminus,features[g],c)
            row=dict(group=g,billed_pairs=0,cost_rejects=0,accepted=False)
            act=words.copy()
            wnew,znew=basew,pad(basez,c)
            if name!="frozen":
                other=np.delete(x,g,axis=0).reshape((r-1)*c,-1)
                coverage=None
                if a.coverage_weight:
                    labels=pairlabel(exact_support(words[g],edges,6))
                    coverage=(source_sq,labels0,labels,offered[g],a.coverage_weight)
                slots,base_merits,opts=options(tminus,other,features[g],x[g],pools[g],c,a.max_billed_pairs,beta,coverage)
                for attempt in range(2):
                    available,cost=extras_for_slots(pools[g][0],words[g,slots],edges)
                    row["positive_options"]=len(opts)
                    budgeted=[]
                    base_price=(lookup(np.concatenate((old[:n],words.reshape(r*b,-1))))["angle_T_pass"]
                                if a.cost_weight else 0)
                    for score,dg,dn,cov,i,j in opts:
                        ids=np.array([i,j])
                        _,perm=linear_sum_assignment(cost[:,ids])
                        choices=ids[perm]
                        reword=available[np.arange(2),choices]
                        if np.any(np.all(reword==words[g,slots],axis=1)):continue
                        trial=words.copy()
                        trial[g,slots]=reword
                        actual=np.concatenate((old[:n],trial.reshape(r*b,-1)))
                        card=lookup(actual)
                        row["billed_pairs"]+=1
                        if card["angle_T_pass"]>cap or card["angle_width"]>128:
                            row["cost_rejects"]+=1; continue
                        penalized=score-a.cost_weight*max(0.,card["angle_T_pass"]-base_price)
                        budgeted.append((penalized,score,dg,dn,cov,choices,reword,trial,card))
                        if not a.cost_weight:break
                    if budgeted:
                        merit,score,dg,dn,cov,choices,reword,trial,card=max(budgeted,key=lambda b:b[0])
                        pnew=features[g].copy(); pnew[slots]=pools[g][1][choices]
                        np.testing.assert_allclose(pnew[slots],pair.feature(orbit(reword,edges)),atol=3e-14)
                        _,wnew,zn=fit_block(tminus,pnew,c)
                        znew=pad(zn,c)
                        objective=lambda v:2*np.sum((v@tminus)*v)-np.square(v@v.T).sum()
                        realgain=objective(znew)-objective(basez)
                        np.testing.assert_allclose(realgain,dg,rtol=2.e-5,atol=5.e-9)
                        assert realgain>2.e-10
                        features[g]=pnew
                        act=trial
                        row.update(accepted=True, slots=slots.tolist(), pool_indices=choices.tolist(),
                                   gain_E2_squared=dg,gain_unique_energy=dn,composite=score,
                                   new_anchored_target_mass_Ha_squared=cov,
                                   J8T=card["angle_T_pass"],changed_angle_words=int(np.count_nonzero(reword!=words[g,slots])))
                    if row["accepted"] or not opts or attempt:break
                    price=lookup(np.concatenate((old[:n],words.reshape(r*b,-1))))["angle_T_pass"]
                    if recovered>=a.recoveries or price<last_recovery+12:break
                    reset=recover_dead(np.concatenate((old[:n],words.reshape(r*b,-1))),edges)
                    newp=lookup(reset)["angle_T_pass"]
                    assert newp<=price
                    recovered+=1
                    last_recovery=newp
                    row["dead_recovery"]=[price,newp]
                    words=reset[n:].reshape(r,b,-1)
                    act=words.copy()
                    if newp==price:break
            words=act
            w[g],x[g]=wnew,znew
            resid=tminus-znew.T@znew
            row["E2_Ha"]=float(np.linalg.norm(resid))
            history.append(row)
            print(name,row,flush=True)
        actual=np.concatenate((old[:n],words.reshape(r*b,-1)))
        e,u=official(actual,w,pair,edges,b)
        np.testing.assert_allclose(e,np.linalg.norm(resid),atol=8e-9,rtol=0.)
        rank=int(np.linalg.matrix_rank(x.reshape(r*c,-1),tol=1e-8))
        grouped=witness(t,pair.feature(u),a.witness_sweeps)
        ar=a.out/(name+".npz")
        np.savez_compressed(ar,actual=actual,u=u,w=w,bits=6,tree_edges=edges,words=words)
        receipt=dict(diversity_weight=beta,trace=history,E2_Ha=e,rank=rank,
                     floor_Ha=grouped["combined_floor_Ha"],bill=lookup(actual),sha256=sha(ar),
                     changed_orbitals=int(np.sum(np.abs(np.sum(u*orbit(old[n:],edges).reshape(r,b,n),axis=-1))<1-3e-14)))
        stats["arms"][name]=receipt
        print("FINAL",name,{k:v for k,v in receipt.items() if k!="trace"},flush=True)
        (a.out/"receipt.json").write_text(json.dumps(stats,indent=2)+"\n")
        if a.check and name!="frozen":
            receipt["exact_circuits"]=emit(actual,receipt["bill"],a.out/("exact-"+name),True)
            (a.out/"receipt.json").write_text(json.dumps(stats,indent=2)+"\n")


def test():
    rng=np.random.default_rng(42)
    x=rng.normal(size=(8,8))
    h=x.T@x
    q=np.linalg.qr(rng.normal(size=(8,3)))[0]
    vs=rng.normal(size=(8,2))
    vs -= q@(q.T@vs)
    vs/=np.linalg.norm(vs,axis=0)
    adj=np.column_stack((q,vs))
    p=np.linalg.qr(rng.normal(size=(8,3)))[0]
    vv=adj.T@adj-(p.T@adj).T@(p.T@adj)
    a,b=two_rows(q.T@h@q,q.T@h@vs,vs.T@h@vs,vv,(0,1))
    co=vs[:,0]@vs[:,1]
    l=np.eye(5)
    l[-2,-1]=-co/np.sqrt(1-co**2)
    l[-1,-1]=1/np.sqrt(1-co**2)
    u=adj@l
    np.testing.assert_allclose(u.T@u,np.eye(5),atol=2e-14)
    np.testing.assert_allclose(l.T@a@l,u.T@h@u,atol=2e-14)
    np.testing.assert_allclose(l.T@b@l,u.T@u-(p.T@u).T@(p.T@u),atol=2e-14)
    print("PASS joint candidate orthogonalized Ritz and outside-channel novelty")


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--test"]:
        test()
    else:
        p=argparse.ArgumentParser(description=__doc__)
        p.add_argument("source",type=Path);p.add_argument("archive",type=Path)
        p.add_argument("out",type=Path)
        p.add_argument("--width",type=int,default=3)
        p.add_argument("--diversities",type=float,nargs="+",default=[0.,0.,.5])
        p.add_argument("--names",nargs="+",default=["frozen","gain","diverse"])
        p.add_argument("--max-billed-pairs",type=int,default=18)
        p.add_argument("--witness-sweeps",type=int,default=10)
        p.add_argument("--recoveries",type=int,default=0)
        p.add_argument("--raw-t-slack",type=int,default=0,
                       help="Overbook raw static bill only; final verification remains mandatory")
        p.add_argument("--coverage-weight",type=float,default=0.)
        p.add_argument("--cost-weight",type=float,default=0.)
        p.add_argument("--check",action="store_true")
        scan(p.parse_args())
