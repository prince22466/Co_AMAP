"""Fixed FeMoCo b6: distribute existing orbital rows between incompatible groups."""
import argparse, json
from pathlib import Path
import numpy as np
from quantized_pursuit import read_target, fit_block
from unlock_sixth import bill, emit, official, orbit, sha

def basis(f):
    _,s,v=np.linalg.svd(f,full_matrices=False)
    return v[s>max(s[0]*2e-10,1e-14)].T

def matched_refit(coords,t,oldflat,c,order):
    """Fit both channels by exact local PSD updates in the common row span."""
    xs=list(oldflat)
    w=[None,None]
    for g in order:
        _,w[g],xs[g]=fit_block(t-xs[1-g].T@xs[1-g],coords[g],c)
    d=t-xs[0].T@xs[0]-xs[1].T@xs[1]
    return np.vdot(d,d).real,w,xs

def groupschedule(f,res):
    qs=[basis(fg) for fg in f]
    rqs=[res@q for q in qs]
    pairs=[]
    for j in range(len(f)):
        for i in range(j):
            qi,qj=qs[i],qs[j]
            # Cross-block coupling after removing the shared principal directions.
            a,s,bt=np.linalg.svd(qi.T@qj,full_matrices=True)
            count=int(np.sum(s>1.-1.e-10))
            xi=a[:,count:]; xj=bt[count:].T
            v=xi.T@(qi.T@rqs[j])@xj
            pairs.append((float(np.vdot(v,v)),i,j))
    chosen=[]; used=set()
    for val,i,j in sorted(pairs,reverse=True):
        if i not in used and j not in used:
            chosen.append((val,i,j));used.update((i,j))
    return chosen

def card_filter(cards):
    return [c for c in cards if c['angle_width']<=128 and c['angle_T_pass']<=c['cap_at_lambda52']]

def solve(a):
    t,pair,edges=read_target(a.source)
    with np.load(a.archive,allow_pickle=False) as dat:d=dict(dat)
    np.testing.assert_array_equal(edges,d['tree_edges'])
    actual=d['actual'].copy(); allw=d['w'].copy();n=pair.n
    r,b,c=allw.shape; assert int(d['bits'])==6
    uu=orbit(actual[n:],edges).reshape(r,b,n)
    np.testing.assert_allclose(uu,d['u'],atol=5e-14,rtol=0.)
    f=pair.feature(uu);z=list(allw.transpose(0,2,1)@f)
    res=t.copy()
    for x in z:res-=x.T@x
    schedule=groupschedule(f,res)
    visited=[]; moves=[]
    trace=[float(np.linalg.norm(res))]
    for sw in range(a.sweeps):
        for val,i,j in (schedule if sw%2==0 else reversed(schedule)):
            # Use new residual after removing both incumbent contributions.
            gg=[i,j]
            arr=np.array([np.arange(n+g*b,n+(g+1)*b) for g in gg])
            old=actual[arr].copy()
            res+=z[i].T@z[i]+z[j].T@z[j]
            q=basis(np.concatenate(f[gg]))
            tsmall=q.T@(res@q)
            coord=f[gg]@q
            oldx=[z[g]@q for g in gg]
            base,basew,basex=matched_refit(coord,tsmall,oldx,c,[0,1,0,1])
            move_info=None; selected_coords=coord; selected_words=old
            vbest,wbest,xbest=base,basew,basex
            screened=0; improvements=0; rejects=0
            if a.arm!='weights':
                e=tsmall-basex[0].T@basex[0]-basex[1].T@basex[1]
                proposals=[]
                # Search one-direction duplicates and equal-size exchange.
                # Score donor by the residual it opens while penalizing
                # outgoing rows that still couple strongly in their old group.
                for donor in (0,1):
                    recip=1-donor
                    qrec=basis(coord[recip])
                    # Eliminate near duplicates and existing span directions.
                    rows=coord[donor]-coord[donor]@qrec@qrec.T
                    own=coord[recip]@e@qrec
                    e_gain=np.square(rows@e@qrec).sum(axis=1)
                    ids=np.argsort(-e_gain,kind='stable')[:a.offers]
                    # Combine weak outgoing rows and rows with strong
                    # alternate interaction; exact PSD fit is the final criterion.
                    own_loss=np.square(own).sum(axis=1)
                    ids2=np.argsort(own_loss,kind='stable')[:a.offers]
                    for x in ids:
                        if np.linalg.norm(rows[x])<1e-8:continue
                        for y in ids2:
                            for swap in ((False,True) if a.arm=='mix' else ((False,) if a.arm=='copy' else (True,))):
                                fc=coord.copy(); wc=old.copy()
                                fc[recip,y]=coord[donor,x];wc[recip,y]=old[donor,x]
                                if swap:fc[donor,x]=coord[recip,y];wc[donor,x]=old[recip,y]
                                v,nw,nx=matched_refit(fc,tsmall,oldx,c,[0,1,0,1])
                                screened+=1
                                if v<base-1.e-10:
                                    proposals.append((v,donor,int(x),int(y),swap,fc,wc,nw,nx))
                improvements=len(proposals)
                for v,donor,x,y,swap,fc,wc,nw,nx in sorted(proposals,key=lambda x:x[0]):
                    actual[arr]=wc
                    cs=card_filter(bill(actual,allw.shape))
                    if not cs:
                        rejects+=1;actual[arr]=old;continue
                    selected_coords=fc;selected_words=wc
                    vbest,wbest,xbest=v,nw,nx
                    move_info=dict(sweep=sw+1,source_group=gg[donor],source_row=x,
                        dest_group=gg[1-donor],dest_row=y,swap=swap,improvement_ha_sq=base-v,
                        resource=min(cs,key=lambda x:x['proxy_lambda52']))
                    moves.append(move_info)
                    break
            actual[arr]=selected_words
            for index,g in enumerate(gg):
                uu[g]=orbit(actual[arr[index]],edges);f[g]=pair.feature(uu[g])
                allw[g]=wbest[index]
                z[g]=allw[g].T@f[g]
                np.testing.assert_allclose(z[g],xbest[index]@q.T,atol=2e-9,rtol=2e-9)
                res-=z[g].T@z[g]
            row=dict(sweep=sw+1,groups=gg,initial_offblock_sq=val,
                     E2_ha=float(np.linalg.norm(res)),screened=screened,
                     improving=improvements,budget_rejects=rejects,move=move_info)
            visited.append(row)
            print(a.arm,row,flush=True)
        trace.append(float(np.linalg.norm(res)))
        assert trace[-1]<=trace[-2]+1e-10
    np.testing.assert_array_equal(actual[:n],d['actual'][:n])
    e2,uv=official(actual,allw,pair,edges,b)
    np.testing.assert_allclose(e2,np.linalg.norm(res),atol=2e-9)
    np.testing.assert_allclose(uu,uv,atol=5e-14,rtol=0.)
    a.out.mkdir(parents=True,exist_ok=True)
    dst=a.out/'diagnostic.npz'
    np.savez_compressed(dst,bits=6,actual=actual,u=uv,w=allw,tree_edges=edges,words=actual[n:].reshape(r,b,-1))
    s=np.linalg.svd(np.concatenate(z),compute_uv=False)
    rank={str(tol):int((s>tol*s[0]).sum()) for tol in (1e-6,1e-9,1e-12)}
    cards=bill(actual,allw.shape)
    best=min(card_filter(cards),key=lambda p:p['proxy_lambda52'])
    counts=emit(actual,best,a.out/'exact',a.check)
    rec=dict(scope='fixed FeMoCo chemistry and lookup only; no full score',arm=a.arm,
        source_sha256=sha(a.source),input_sha256=sha(a.archive),archive_sha256=sha(dst),
        shape=[r,b,c],config=dict(sweeps=a.sweeps,offers=a.offers),trace=trace,E2_ha=e2,
        visited=visited,moves=moves,ranks=rank,winning_lookup=best,emitted_counts=counts,
        dirty_check='PASS' if a.check else 'not_run')
    (a.out/'receipt.json').write_text(json.dumps(rec,indent=2)+'\n')
    print('FINAL',a.arm,e2,best['angle_T_pass'],len(moves),rank,flush=True)

def test():
    # Orthogonal initial singleton groups cannot model a cross term. Copy one
    # row into a redundant slot in the other group; exact local PSD can.
    u=np.eye(2); t=np.array([[1.0,0.2],[0.2,1.0]])
    oldf=np.array([[u[0],u[0]],[u[1],u[1]]])
    old=[u[[0]],u[[1]]]
    base,_,_=matched_refit(oldf,t,old,2,[0,1,0,1])
    np.testing.assert_allclose(base,.08,rtol=0.,atol=5e-14)
    new=oldf.copy();new[0,1]=u[1]
    best,_,_=matched_refit(new,t,old,2,[0,1,0,1])
    assert best<.002
    print('PASS: cross-group copy closes the off-block toy residual')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path);p.add_argument('--archive',type=Path);p.add_argument('--out',type=Path)
    p.add_argument('--arm',choices=('weights','exchange','copy','mix'),default='mix')
    p.add_argument('--sweeps',type=int,default=2);p.add_argument('--offers',type=int,default=6)
    p.add_argument('--check',action='store_true');p.add_argument('--test',action='store_true')
    a=p.parse_args()
    if a.test:test()
    else:solve(a)
