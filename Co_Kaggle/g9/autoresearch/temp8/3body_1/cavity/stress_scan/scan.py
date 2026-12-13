"""Stratified S13 stress/curvature screen; finite offers never inferred from derivatives."""
from pathlib import Path
import math, json, time, sys, hashlib
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import linprog, nnls
from scipy.sparse import csr_matrix, eye, hstack, vstack
from spine import linear, curvature, block, constraints
from choose import align
from transfer import read, length
from test_modes import legal
from precision import polish
from transfer_patch import verify, serialize, group

EXCLUDED={5,11,12,20,28,29,30,37,38,39,41,42,43,54,55,65,68,69,70,71,72,83,84,86,87,88,89,90,94,106,138}
STRATA=[(5,54,8),(55,99,4),(100,139,6),(140,199,6)]
def frame_delta(base,n,L):
    d=np.zeros(1001);prev=0
    for t in range(int(33-L)):
        upto=min(1000,n+t*(2*math.floor(L)+t));ix=np.arange(prev+1,upto+1)
        d[ix]=np.maximum(0,(base[ix]-L-t)/np.sqrt(ix));prev=upto
    return float(d.sum())
def select(data):
    base=np.array([0]+[min(length(data[n]) if n in data else math.inf,1+math.isqrt(n-1)) for n in range(1,1001)])
    chosen=[]
    for a,b,k in STRATA:
        r=sorted([(frame_delta(base,n,base[n]-.01),n) for n in data if a<=n<=b and n not in EXCLUDED],reverse=True)
        chosen.extend(r[:k])
    return chosen

def scan(p,atol=1e-6,rtol=2e-7,alt=False):
    if alt:p=p[::-1].copy()
    n=len(p);L=length(p);m=constraints(p)
    g,J,terms=linear(p,L,m);active=g<atol
    A=J[active];h=m[3][active]
    opts={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9,'threads':1}
    r=linprog(np.r_[np.zeros(3*n),1],A_ub=csr_matrix(-np.c_[A,h]),b_ub=np.zeros(len(A)),bounds=[(-1.,1.)]*(3*n)+[(None,None)],method='highs',options=opts)
    assert r.success,r.message
    y=np.zeros(len(g));y[active]=-r.ineqlin.marginals
    H=curvature(p,m,terms,y);loaded=y>1e-7
    rec=dict(n=n,near_contact=atol,null_tolerance=rtol,reversed_tile_order=alt,first_dL=float(r.fun),active=int(active.sum()),loaded=int(loaded.sum()),rays=[],unprojected_positive_loaded=False)
    witnesses=[]
    if r.fun < -1e-5:
        rec['classification']='negative_first_order';return rec,[(float(r.fun),r.x[:-1].reshape(-1,3),np.zeros_like(p),'first_order')]
    for family,M in [('bilateral',A),('loaded',J[loaded])]:
        Z=null_space(M,rcond=rtol)
        rec[family+'_nullity']=int(Z.shape[1])
        if not Z.shape[1]:
            rec[family+'_top_eig']=None;continue
        eig,W=np.linalg.eigh(Z.T@H@Z)
        rec[family+'_top_eig']=float(eig[-1])
        if family=='loaded':rec['unprojected_positive_loaded']=bool(eig[-1]>1e-5)
        U=A@Z; norm=np.linalg.norm(U,axis=1);U=U[norm>max(rtol,1e-9)]/norm[norm>max(rtol,1e-9),None]
        # Up to three high-curvature eigenvectors. Still try a single near-null
        # direction when the tested space has no significant positive eigenvalue.
        q=min(3,max(1,int(np.count_nonzero(eig>1e-7))))
        for j in range(1,q+1):
            for sign in (+1,-1):
                u=sign*W[:,-j]
                projected=True
                support=None
                if family=='loaded' and len(U) and np.min(U@u)<-1e-8:
                    try:
                        lam,_=nnls(U.T,-u,maxiter=min(600,2*len(U)+10))
                    except (RuntimeError,np.linalg.LinAlgError,ValueError):
                        projected=False
                    else:u=u+U.T@lam
                origin_projection=(Z@u).reshape(-1,3)
                norm=max(abs(origin_projection[:,2]).max(),np.linalg.norm(origin_projection[:,:2],axis=1).max(),1e-20)
                vv=origin_projection/norm;f=A@vv.ravel()
                guard=max(2e-8,4*rtol)
                if family=='loaded' and (not projected or np.linalg.norm(u)<.04 or f.min() < -guard):
                    # Numerically independent fallback: maximize directional support
                    # over the *original-coordinate* feasible cone with an L-infinity
                    # box. Zero support excludes only a positive projection of this
                    # target on this finite contact branch, not other directions.
                    target=Z@(sign*W[:,-j]); dim=len(target)
                    sr=linprog(-target,A_ub=csr_matrix(-A),b_ub=np.zeros(len(A)),
                        A_eq=csr_matrix(J[loaded]),b_eq=np.zeros(loaded.sum()),
                        bounds=[(-1.,1.)]*dim,method='highs',options=opts)
                    if not sr.success:
                        rec['rays'].append(dict(family=family,j=j,sign=sign,status='support_unknown',code=sr.status));continue
                    support=-float(sr.fun)
                    if support<1e-6:
                        rec['rays'].append(dict(family=family,j=j,sign=sign,status='zero_directional_support',support=support));continue
                    # Minimize total absolute speed of a vector retaining 99.9%
                    # of optimal support so unrelated free rattlers are not added.
                    I=eye(dim,format='csr'); O=csr_matrix((len(A),dim))
                    Am=vstack([hstack([-csr_matrix(A),O]),hstack([I,-I]),hstack([-I,-I]),
                               csr_matrix(np.r_[-target,np.zeros(dim)][None,:])],format='csr')
                    eq=hstack([csr_matrix(J[loaded]),csr_matrix((loaded.sum(),dim))],format='csr')
                    sr2=linprog(np.r_[np.zeros(dim),np.ones(dim)],A_ub=Am,b_ub=np.r_[np.zeros(len(A)+2*dim),-.999*support],
                             A_eq=eq,b_eq=np.zeros(loaded.sum()),bounds=[(-1,1)]*dim+[(0,1)]*dim,
                             method='highs',options=opts)
                    if not sr2.success:
                        rec['rays'].append(dict(family=family,j=j,sign=sign,status='min_norm_unknown',code=sr2.status));continue
                    vv=sr2.x[:dim].reshape(-1,3); vv=vv/max(abs(vv[:,2]).max(),np.linalg.norm(vv[:,:2],axis=1).max(),1e-20)
                    f=A@vv.ravel()
                if f.min() < -guard:
                    rec['rays'].append(dict(family=family,j=j,sign=sign,status='first_slope_rejected',min_slope=float(f.min())));continue
                nd,nr,up=terms;i,jj,k,b=m[0].T;pair=jj>=0;va=vv[:,2]
                ak=np.where(pair,va[k],0.);dv=vv[i,:2]-np.where(pair[:,None],vv[jj,:2],0.)
                pp=-nd*ak**2+2*ak*np.sum(up*dv,axis=1)+nr*(va[b]-ak)**2
                stat=f<=max(2e-6,3*guard);full=np.flatnonzero(active)[stat]
                rr=linprog(np.r_[np.zeros(n*3),1],A_ub=csr_matrix(-np.c_[J[full],m[3][full]]),b_ub=pp[full],bounds=[(-16,16)]*(3*n)+[(-50,50)],method='highs',options=opts)
                if not rr.success:
                    rec['rays'].append(dict(family=family,j=j,sign=sign,status='corrector_unknown',code=rr.status));continue
                rec['rays'].append(dict(family=family,j=j,sign=sign,status='corrected',min_slope=float(f.min()),ddL=float(rr.fun),weighted_curvature=float(y@pp),surviving=int(stat.sum()),fallback_support=support))
                witnesses.append((float(rr.fun),vv,rr.x[:-1].reshape(-1,3),family))
    rec['best_corrected_ddL']=min((w[0] for w in witnesses),default=None)
    rec['classification']=('no_admissible_tested_ray' if not witnesses else 'negative_corrected' if rec['best_corrected_ddL'] < -1e-5 else 'no_tested_descent')
    if alt:witnesses=[(x,v[::-1].copy(),z[::-1].copy(),f) for x,v,z,f in witnesses]
    return rec,witnesses

def main(src,out):
    out.mkdir(exist_ok=True,parents=True)
    data=read(src,set(range(1,1001)))
    choices=select(data)
    q=block(3,np.pi/4); L=length(q);q=align(np.r_[q,[[.534,.534,0.],[L-.534,L-.534,0.]]])
    neg=align(np.array([[.5,.5,0],[.5,1.5,0],[1.5,.5,0],[1.5,1.5,0]]))
    pos,_=scan(q);zero,_=scan(neg)
    assert pos['best_corrected_ddL']<-.01 and zero['classification'] in ('no_admissible_tested_ray','no_tested_descent'),(pos,zero)
    neutral=np.array([(x+.5,y+.5,0) for x in range(4) for y in range(4) if x in (0,3) or y in (0,3)]+[(2.,2.,.13)])
    neutral_tests=[scan(neutral,a,r)[0] for a,r in [(1e-6,2e-7),(1e-7,1e-9)]]
    assert all(v['first_dL']==0 and abs(v['best_corrected_ddL'])<1e-8 and v['bilateral_nullity']==3 for v in neutral_tests)
    knob=block(3,np.pi/4-.1);side=length(knob)
    knob=align(np.r_[knob,[[.534,.534,0.],[side-.534,side-.534,0.]]])
    before=verify(serialize(q),len(q)); after=verify(serialize(knob),len(knob))
    from decimal import Decimal
    assert all(before[k]['reason']==after[k]['reason']=='ok' and Decimal(after[k]['side'])<Decimal(before[k]['side'])-Decimal('.02') for k in before)
    (out/'controls.json').write_text(json.dumps({'planted_positive':pos,'positive_finite_control':{'before':before,'after_finite_rotation_0p1_rad':after},'axis_tiled_square':zero,'frame_with_free_rattler':neutral_tests},indent=2))
    print('control:',pos['best_corrected_ddL'],zero['best_corrected_ddL'],'selected',choices,flush=True)
    report=[];possible=[];selected={}
    with (out/'scan.jsonl').open('w') as stream:
        for leverage,n in choices:
            print('scanning',n,flush=True);start=time.perf_counter();p=align(data[n]);rec,w=scan(p)
            rec['leverage_if_0p01_shorter']=leverage;rec['seconds']=time.perf_counter()-start
            strict,ws=scan(p,1e-7,1e-9)
            rec['stricter_repeat']=strict
            if rec['classification'] in ('negative_corrected','negative_first_order'):
                if strict['classification'] in ('negative_corrected','negative_first_order'):
                    alt,wa=scan(p,1e-7,1e-9,True);rec['reversed_branch']=alt
                    key=min(w[0] for w in ws);possible.append((key,n))
                    selected[n]=sorted(ws,key=lambda w:w[0])
            stream.write(json.dumps(rec)+'\n');stream.flush();report.append(rec)
            print(n,rec['classification'],rec.get('loaded_top_eig'),rec.get('best_corrected_ddL'),round(rec['seconds'],2),flush=True)
    finite=[]
    for _,n in sorted(possible)[:2]:
        p=align(data[n]);source=verify(group(src,n),n)
        for coeff,v,z,f in selected[n][:2]:
            for t in [.015,.05,.12]:
                measured,c=legal(p+t*v+.5*t*t*z,length(p))
                if c is None:
                    finite.append(dict(n=n,t=t,reason='no_legal_refit'));continue
                qs,_=polish(c,1e-10)
                best=None
                for candidate in [c,qs]:
                    if candidate is None:continue
                    bb=serialize(candidate);ck=verify(bb,n)
                    if all(x['reason']=='ok' for x in ck.values()):
                        quality=max(Decimal(x['side']) for x in ck.values())
                        if best is None or quality<best[0]:best=(quality,bb,ck)
                if best is None:continue
                quality,bb,ck=best;win=all(Decimal(ck[k]['side'])<Decimal(source[k]['side']) for k in ck)
                finite.append(dict(n=n,source=source,t=t,ddL=coeff,family=f,checks=ck,strict_gain=win))
                if win:(out/f'offer_{n}_{t}_{hashlib.sha256(bb).hexdigest()[:10]}.csv').write_bytes(bb)
    from collections import Counter
    result=dict(source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),selected=[n for _,n in choices],tested=len(report),corrected_signals=len(possible),apparent_positive_loaded=sum(r.get('unprojected_positive_loaded',False) for r in report),ray_status=dict(Counter(v['status'] for r in report for v in r['rays'])),strict_ray_status=dict(Counter(v['status'] for r in report for v in r['stricter_repeat']['rays'])),nominal_classifications=dict(Counter(r['classification'] for r in report)),strict_classifications=dict(Counter(r['stricter_repeat']['classification'] for r in report)),finite=finite,ranked_min_corrected=[(r['n'],r.get('best_corrected_ddL')) for r in sorted(report,key=lambda r:r.get('best_corrected_ddL') if r.get('best_corrected_ddL') is not None else float('inf'))],control_positive=pos['best_corrected_ddL'],control_axis=zero['best_corrected_ddL'])
    (out/'summary.json').write_text(json.dumps(result,indent=2));print('DONE',result,flush=True)
if __name__=='__main__':main(*map(Path,sys.argv[1:3]))
