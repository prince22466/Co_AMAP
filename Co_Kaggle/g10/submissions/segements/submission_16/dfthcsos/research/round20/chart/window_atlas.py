"""Refit exact FeMoCo b6 orbital geometry at invariant quotient-DFS cost."""
import argparse
import json
from pathlib import Path
import numpy as np
from quantized_pursuit import read_target, fit_block
from compact_integer import chart
from unlock_sixth import bill, emit, official, orbit, sha
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from group_witness import witness


def windows(first, length, low=6):
    span = 1 << low
    return range((first+span-1)//span, length//span)


def offsets(before, after, first, low=6):
    """Prove all XOR differences are pure high-address terms, preserving padding."""
    n = len(before)
    np.testing.assert_array_equal(before[:first], after[:first])
    diff = before ^ after
    span = 1 << low
    padrows = (1 << (n-1).bit_length()) - n
    diff = np.pad(diff, ((0,padrows),(0,0)))
    row = diff.reshape(-1, span, diff.shape[1])
    np.testing.assert_array_equal(row,np.broadcast_to(row[:,:1], row.shape))
    for j in (7, 8):
        d = batch_deltas(before,j)^batch_deltas(after,j)
        q = np.pad(d, ((0,0),(0,padrows),(0,0))).reshape(d.shape[0], -1, span, j)
        np.testing.assert_array_equal(q,np.broadcast_to(q[:,:,:1],q.shape))


def proposal_scores(t, pair, edges, actual, w, x, starts, offers, min_offset, max_offset, curvature, filter_dormant):
    n = pair.n
    a = actual[n:]
    u, tape = chart(a * (np.pi/32), edges, n, tape=True)
    z = x.reshape(w.shape[0]*w.shape[2], -1)
    r = t-z.T@z
    v = (-4*w@(z@r).reshape(x.shape)).reshape(len(a),-1)
    d = 2*np.einsum('ij,ijk->ik',u,pair.unpack(v),optimize=True)
    history, cs, sn = tape
    deriv, amp = np.empty_like(cs), np.empty_like(cs)
    for k in range(len(edges)-1,-1,-1):
        p,q=edges[k]
        dl,dr=d[:,p].copy(),d[:,q].copy()
        l,r=history[:,k,0],history[:,k,1]
        deriv[:,k]=-dl*r+dr*l
        amp[:,k]=dl*l+dr*r
        d[:,p]=dl*cs[:,k]+dr*sn[:,k]
        d[:,q]=-dl*sn[:,k]+dr*cs[:,k]
    mass = np.square(history).sum(axis=-1) * np.square(w).sum(axis=-1).reshape(len(a),1)
    dtheta = (np.bitwise_xor(np.arange(64)[:,None],np.arange(64)[None,:]) - np.arange(64)[:,None])*(np.pi/32)
    result=[]
    for h in starts:
        s=slice(64*h-n,64*(h+1)-n)
        dt=dtheta[a[s]]
        val=np.einsum('acm,ac->cm',np.sin(dt),deriv[s])+np.einsum('acm,ac->cm',np.cos(dt)-1.,amp[s])
        val+=curvature*np.einsum('acm,ac->cm',2*(1-np.cos(dt)),mass[s])
        if filter_dormant:
            val[np.max(np.square(history[s]).sum(axis=-1),axis=0)<1e-22]=np.inf
        val[:,:min_offset]=np.inf
        val[:,max_offset+1:]=np.inf
        picks=np.argsort(val,axis=None,kind='stable')
        skipped=set()
        for i in picks:
            if not np.isfinite(val.ravel()[i]): break
            col,edit=np.unravel_index(i,val.shape)
            if col in skipped: continue
            result.append((float(val[col,edit]),h,int(col),int(edit)))
            skipped.add(col)
            if len(skipped)==offers: break
    return sorted(result)


def compress(t, rows, b):
    # Numerical span of only old/candidate rows. Old x is contained in old rows.
    _,s,v=np.linalg.svd(rows.reshape(-1,rows.shape[-1]),full_matrices=False)
    q=v[s>max(1e-12,1e-11*s[0])].T
    return q, q.T@(t@q)


def trial(t, pair, x, f, u1, groups, cap):
    f1=pair.feature(u1)
    q, bb=compress(t, np.concatenate((f[groups],f1)),f.shape[1])
    xv=x[groups]@q
    q0, q1 = f[groups]@q, f1@q
    np.testing.assert_allclose(xv@q.T,x[groups],atol=2e-10)
    outputs=[]
    for coords, init in ((q0, xv), (q1, xv)):
        p=init.copy(); ww=None
        for direction in (range(len(groups)),reversed(range(len(groups)))):
            ww=[None]*len(groups)
            for i in direction:
                rr=bb.copy()
                for j in range(len(p)):
                    if j!=i: rr-=p[j].T @ p[j]
                _,v,z=fit_block(rr,coords[i],cap)
                ww[i]=v
                p[i].fill(0)
                p[i,:len(z)]=z
        rr=bb-np.concatenate(p).T@np.concatenate(p)
        outputs.append((float(np.vdot(rr,rr)),np.stack(ww),p@q.T))
    return outputs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('archive',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--attempts',type=int,default=10)
    p.add_argument('--sweeps',type=int,default=2)
    p.add_argument('--max-offset',type=int,default=63)
    p.add_argument('--min-offset',type=int,default=1)
    p.add_argument('--curvature',type=float,default=0.)
    p.add_argument('--filter-dormant',action='store_true')
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    t,pair,edges=read_target(a.source)
    with np.load(a.archive,allow_pickle=False) as dat:
        old,w=dat['actual'].copy(),dat['w'].copy()
        np.testing.assert_array_equal(edges,dat['tree_edges'])
        assert int(dat['bits'])==6
    n=pair.n
    r,b,c=w.shape
    actual=old.copy()
    u=orbit(actual[n:],edges).reshape(r,b,n)
    f=pair.feature(u)
    x=w.transpose(0,2,1)@f
    cw,cx=w.copy(),x.copy()
    start=float(np.linalg.norm(t-np.concatenate(x).T@np.concatenate(x)))
    sourcebill=bill(actual,(r,b,c))
    log=[]
    for i in range(a.sweeps):
        used=set()
        for st in range(a.attempts):
            offers=proposal_scores(t,pair,edges,actual,w,x,windows(n,len(actual)),4,a.min_offset,a.max_offset,a.curvature,a.filter_dormant)
            selected=next((v for v in offers if v[1:] not in used),None)
            if selected is None: break
            pred,h,col,edit=selected
            used.add((h,col,edit))
            te=actual.copy()
            te[64*h:64*(h+1),col]^=edit
            groups=np.unique((np.arange(64*h,64*(h+1))-n)//b)
            gs=(n+(groups[:,None]*b+np.arange(b)[None,:]))
            u1=orbit(te[gs].reshape(-1,len(edges)),edges).reshape(len(gs),b,n)
            affected=int(np.sum(np.abs(np.sum(u1*u[groups],axis=-1))<1-3e-14))
            if affected==0: continue
            zall=np.concatenate(x)
            residual=t-zall.T@zall
            base2=float(np.vdot(residual,residual))
            t0=residual+np.concatenate(x[groups]).T@np.concatenate(x[groups])
            control,cand=trial(t0,pair,x,f,u1,groups,c)
            # Guard against tiny coordinate-update loss on nearly dependent rows.
            if cand[0] < control[0]-1e-9:
                new2=base2+cand[0]-float(np.square(qres_projection(t0,x[groups],f[groups],pair.feature(u1))).sum())
                if new2<base2-1e-9:
                    actual=te;u[groups]=u1;f[groups]=pair.feature(u1);w[groups]=cand[1];x[groups]=cand[2]
                    accepted=True
                else:
                    accepted=False
            else:
                accepted=False
            # Matched frozen geometry visits exactly the same groups/sweeps each attempt.
            refit_global(t,cx,cw,pair.feature(orbit(old[n:],edges).reshape(r,b,n)),groups,c)
            # Model arm receives its own old-geometry fit on rejected attempts.
            if not accepted:
                refit_global(t,x,w,f,groups,c)
            err=np.linalg.norm(t-np.concatenate(x).T@np.concatenate(x))
            ce=np.linalg.norm(t-np.concatenate(cx).T@np.concatenate(cx))
            assert err<=np.sqrt(base2)+2e-9
            row=dict(pass_index=i+1,iter=st+1,high_window=h,angle=col,offset=edit,groups=groups.tolist(),
                     changed_projectors=affected,surrogate_delta_sq=pred,
                     candidate_minus_matched_local_E2_squared=cand[0]-control[0],
                     accepted=accepted,E2_Ha=float(err),control_Ha=float(ce))
            log.append(row)
            print(row,flush=True)
    offsets(old,actual,n)
    af=bill(actual,(r,b,c))
    assert af==sourcebill
    receipts={}
    for key,words,ww in [('overlay',actual,w),('frozen',old,cw)]:
        e,du=official(words,ww,pair,edges,b)
        target_err=np.linalg.norm(t-np.concatenate((ww.transpose(0,2,1)@pair.feature(du))).T
                                  @np.concatenate((ww.transpose(0,2,1)@pair.feature(du))))
        np.testing.assert_allclose(e,target_err,atol=2e-9,rtol=0.)
        dst=a.out/f'{key}.npz'
        np.savez_compressed(dst,bits=6,actual=words,u=du,w=ww,tree_edges=edges,
                            words=words[n:].reshape(r,b,-1))
        lower=witness(t,pair.feature(du),24)
        receipts[key]=dict(E2_Ha=e,archive_sha256=sha(dst),group_aware_bound_Ha=lower['combined_floor_Ha'],
                           group_blind_bound_Ha=lower['same_geometry_group_blind_floor_Ha'])
    result=dict(scope='fixed FeMoCo b6 E2 and ANGLE only, no full verifier score',shape=(r,b,c),
                source_sha256=sha(a.source),input_sha256=sha(a.archive),start_E2_Ha=start,
                passed_exact_pure_high_deltas=True,resource_cards=af,trial_log=log,products=receipts,
                offset_range=[a.min_offset,a.max_offset],curvature=a.curvature,filter_dormant=a.filter_dormant,
                changed_angle_words=int(np.count_nonzero(actual!=old)),num_accepted=sum(m['accepted'] for m in log))
    for item in [result]:
        (a.out/'receipt.json').write_text(json.dumps(item,indent=2)+'\n')
    card=next(x for x in af if x['J']==8)
    result['independent_exact_J8_batches']=emit(actual,card,a.out/'exact',a.check)
    result['dirty_undo_check']='PASS' if a.check else 'not run'
    (a.out/'receipt.json').write_text(json.dumps(result,indent=2)+'\n')
    print({k:v for k,v in result.items() if k!='trial_log'},flush=True)


def qres_projection(t,x,f,f1):
    q,b=compress(t,np.concatenate((f,f1)),f.shape[1])
    p=np.concatenate(x@q)
    return b-p.T@p


def refit_global(t,x,w,f,groups,c):
    res=t-np.concatenate(x).T@np.concatenate(x)
    for direction in (groups,reversed(groups)):
        for i in direction:
            old=x[i]
            rr=res+old.T@old
            gain,v,z=fit_block(rr,f[i],c)
            old_gain=2*np.sum((old@rr)*old)-np.square(old@old.T).sum()
            if gain > old_gain+1e-12:
                x[i].fill(0.)
                x[i,:len(z)]=z
                w[i]=v
                res=rr-z.T@z


if __name__=='__main__': main()
