"""Find a common continuous phase for a chosen full subset, or reject it."""
import argparse,json,math
from pathlib import Path
import numpy as np
from scipy.optimize import Bounds,LinearConstraint,linprog,milp
from scipy.sparse import coo_array,csr_array,vstack
from scipy.spatial import cKDTree
from ..ultra_318.strike import N,hv,sat_pairs,validate,axis_lower
from .phase import TRIPLE as BRIDGE,BOXES,make,matrix,interval,cut_at

GUARD=1.2e-7
SEARCH=3
LIMIT=2.8

def phase_subproblem(Q,G,L,B):
    h=hv(Q);nw=len(B);d=2*nw
    rr=B.reshape(d,2).copy()
    # Relaxed endpoints for validity of any conflict. Keep all selected
    # tiles as owners of these wall bounds when we emit a no-good cut.
    for i in range(len(Q)):
        g=G[i]
        rr[2*g:2*g+2,0]=np.maximum(rr[2*g:2*g+2,0],h[i]-Q[i,:2]-2*GUARD)
        rr[2*g:2*g+2,1]=np.minimum(rr[2*g:2*g+2,1],L-h[i]-Q[i,:2]+2*GUARD)
    if np.min(rr[:,1]-rr[:,0])<-3e-9:return dict(status='no_intersecting_wall_phase',conflict=True)
    rr[:,1]=np.maximum(rr[:,0],rr[:,1])
    lb=rr[:,0];ub=rr[:,1];mid=(lb+ub)*.5
    center=Q[:,:2]+mid.reshape(-1,2)[G]
    span=float(max(np.linalg.norm((ub-lb).reshape(-1,2),axis=1)))
    i,j=cKDTree(center).query_pairs(1.415+span,output_type='ndarray').T
    use=G[i]!=G[j];i,j=i[use],j[use]
    mandatory=[];choice=[]
    for a,b in zip(i,j):
        i0,i1=G[a],G[b]
        u0=Q[a,2];u1=Q[b,2]
        theta=np.r_[u0,u1,u0+np.pi/2,u1+np.pi/2]
        U=np.stack((np.cos(theta),np.sin(theta)),axis=1)
        U=np.r_[U,-U];_,mask=np.unique(U.round(10),axis=0,return_index=True);U=U[np.sort(mask)]
        norm=.5*(1+abs(math.cos(u1-u0))+abs(math.sin(u1-u0)))
        D=Q[b,:2]-Q[a,:2]
        A=np.zeros((len(U),d));A[:,2*i1:2*i1+2]=U;A[:,2*i0:2*i0+2]=-U
        rhs=norm-U@D
        lo=np.sum(np.where(A>=0,A*lb,A*ub),axis=1)
        hi=np.sum(np.where(A>=0,A*ub,A*lb),axis=1)
        if np.any(lo>rhs+15*GUARD):continue
        poss=hi>=rhs-4*GUARD
        if not np.any(poss):return dict(status='pair_conflict_under_joint_wall_phase',conflict=True)
        if np.sum(poss)==1:mandatory.append((A[poss][0],float(rhs[poss][0]-2*GUARD)))
        else:choice.append((A[poss],rhs[poss]-2*GUARD,lo[poss]))
    p,q=zip(*mandatory) if mandatory else ([],[])
    # Maximize the slack in mandatory *necessary* conditions. A negative
    # dual bound well outside the outward guard excludes the chosen subset.
    if len(mandatory):
        M=np.c_[-np.asarray(p),np.ones(len(p))]
        res=linprog(np.r_[np.zeros(d),-1.],A_ub=M,b_ub=-np.array(q),bounds=[*zip(lb,ub),(-1.,1.)],method='highs')
        if not res.success:raise RuntimeError(('phase wall LP',res.message))
        positive=np.maximum(0.,-np.asarray(res.ineqlin.marginals))
        need=np.r_[np.zeros(d),1.]-M.T@positive
        upper=float(positive@(-np.array(q))+np.sum(np.where(need>0,need*np.r_[ub,1.],need*np.r_[lb,-1.]))+5e-8)
        if upper<-2e-7:
            return dict(status='no_shared_phase_mandatory_faces',conflict=True,mandatory=len(mandatory),
                        ambiguous=len(choice),certified_upper_slack=upper)
    A=[];rhs_lo=[];rhs_hi=[];z=0
    def add(ids,vec,l=-np.inf,u=np.inf):
        A.append((ids,vec));rhs_lo.append(l);rhs_hi.append(u)
    ids=list(range(d))
    # Now enforce ordinary physical clearance for positive witnesses.
    # This stricter MIP is a construction attempt, not a cut oracle.
    for a,r in mandatory:add([*ids,d],[*a,-1.],r+3*GUARD)
    for k in range(d):
        add([k,d],[1.,-1.],lb[k]+3*GUARD)
        add([k,d],[-1.,-1.],-ub[k]+3*GUARD)
    for u,rhs,limits in choice:
        ix=[]
        for a,b,lo in zip(u,rhs,limits):
            z+=1;k=d+z;ix.append(k)
            b0=b+3*GUARD;M=max(1e-8,b0-lo+.034)
            add([*ids,d,k],[*a,-1.,-M],b0-M)
        add(ix,[1.]*len(ix),1.,1.)
    r0=[];c0=[];v0=[]
    for k,(I,W) in enumerate(A):
        r0.extend([k]*len(I));c0.extend(I);v0.extend(W)
    obj=np.r_[np.zeros(d),-1.,np.zeros(z)]
    op=milp(obj,integrality=np.r_[np.zeros(d+1),np.ones(z)],
            bounds=Bounds(np.r_[lb,-.08,np.zeros(z)],np.r_[ub,.032,np.ones(z)]),
            constraints=LinearConstraint(coo_array((v0,(r0,c0)),shape=(len(A),len(obj))).tocsc(),rhs_lo,rhs_hi),
            options=dict(time_limit=.7,mip_rel_gap=0.))
    if op.x is None:return dict(status='not_constructed',conflict=False,mandatory=len(mandatory),ambiguous=len(choice),solver_status=int(op.status))
    shift=op.x[:d].reshape(nw,2)
    q=Q.copy();q[:,:2]+=shift[G]
    a,b=cKDTree(q[:,:2]).query_pairs(1.415,output_type='ndarray').T
    gap=float(np.min(sat_pairs(q,q,a,b))) if len(a) else 1.
    wall=float(np.min(np.minimum(q[:,:2],L-q[:,:2])-hv(q)[:,None]))
    if min(gap,wall)<2e-8:return dict(status='phase_iterate_not_physical',conflict=False,mandatory=len(mandatory),ambiguous=len(choice),
                                     gap=gap,wall=wall,solver_status=int(op.status),shift=shift.tolist())
    return dict(status='compatible',conflict=False,mandatory=len(mandatory),ambiguous=len(choice),gap=gap,wall=wall,shift=shift.tolist()),q

def run(L,source,out):
    base=next(r for r in source if r['L']==L and r['mode']=='dual_45_m29')
    cuts=list(base['cut_log'][:base['records'][-1]['cuts']])
    P,G=make(L,BRIDGE)
    B=interval(.020,len(BRIDGE))
    hist=[];tabu=[];best=-1;winner=None
    for attempt in range(SEARCH):
        Q,K,idx,A,b,npair=matrix(P,G,L,B,cuts)
        NQ=len(Q);mapping={j:i for i,j in enumerate(idx)}
        if tabu:
            no=[];ri=[];bb=[]
            for ids in tabu:
                if not all(j in mapping for j in ids):continue
                ri.extend([len(bb)]*len(ids));no.extend([mapping[j] for j in ids]);bb.append(len(ids)-1)
            if bb:
                A=vstack([A,csr_array((np.ones(len(no)),(ri,no)),shape=(len(bb),NQ+1))]).tocsc()
                b=np.r_[b,bb]
        opt=milp(-np.ones(NQ+1),integrality=np.ones(NQ+1),bounds=Bounds(np.zeros(NQ+1),np.r_[np.ones(NQ),289]),
            constraints=LinearConstraint(A,-np.inf,b),options=dict(time_limit=LIMIT,mip_rel_gap=0.))
        upper=getattr(opt,'mip_dual_bound',None)
        r=dict(attempt=attempt,cuts=len(cuts),tabu=len(tabu),candidate_bank=NQ,robust_conflicts=npair,
                              status=int(opt.status),relaxed_count=None if opt.x is None else float(-opt.fun),
                              relaxed_upper=None if upper is None else float(-upper))
        if opt.x is None:
            hist.append(r);break
        j=np.flatnonzero(opt.x[:-1]>.5);master=idx[j]
        r['selected_tilt_count']=len(j);r['master_ids']=master.tolist()
        y=phase_subproblem(Q[j],K[j],L,B)
        if not isinstance(y,tuple):
            r['phase']=y
            if y['conflict']:tabu.append(master.copy())
            else:
                hist.append(r)
                print(L,attempt,r['relaxed_count'],y['status'],flush=True)
                break
        else:
            got,q=y;r['phase']=got
            trials=cut_at(q,L)
            v,_,network=trials[0]
            r['fixed_core_cap']=len(q)+v;r['strike_network']=network
            if r['fixed_core_cap']>best:best=r['fixed_core_cap'];winner=q
            for _,cut,_ in trials:cuts.append(cut)
        hist.append(r)
        print(L,attempt,r['relaxed_count'],r['phase']['status'],r.get('fixed_core_cap'),flush=True)
        if r.get('fixed_core_cap',0)>=N:break
    ret=dict(L=L,phase_box=B.tolist(),hist=hist,best_compatible_core_bound=None if winner is None else best)
    if winner is not None:
        p=axis_lower(winner,L)
        dst=out/f'{L:.5f}';dst.mkdir(exist_ok=True)
        v=validate(dst,p,len(p),L);v['path']=str(dst.name+'/'+v['file']);ret['checked_lower']=v
    return ret

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('bank',type=Path);a.add_argument('out',type=Path);args=a.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    source=json.loads(args.bank.read_text())
    out=[]
    for L in BOXES:
        out.append(run(L,source,args.out))
        (args.out/'report.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
