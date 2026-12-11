"""Rebuild conditional bank cuts with independent polygon intersections."""
import argparse,json,math
from pathlib import Path
import numpy as np
from scipy.optimize import linprog,milp,Bounds,LinearConstraint
from scipy.sparse import coo_array,csr_array
from scipy.spatial import cKDTree
from .strike import N,E,rack,verts,sat_pairs
from .cut_bank import certificate_cut

def chord_vertex(V,X,axis):
    X=np.asarray(X)
    u=V[None,:,:,axis];v=V[None,:,:,1-axis]
    U=np.roll(u,-1,axis=2);W=np.roll(v,-1,axis=2)
    d=(X[:,None,None]-u)/(U-u)
    tune=v+d*(W-v)
    good=(d>=0)&(d<=1)
    lo=np.where(good,tune,math.inf).min(axis=2)
    hi=np.where(good,tune,-math.inf).max(axis=2)
    return np.maximum(0.,hi-lo)

def marker_vertex(V,X,Y):
    Q=np.array(np.meshgrid(X,Y,indexing='ij')).reshape(2,-1).T
    if not len(Q):return np.zeros(len(V),dtype=int)
    D=Q[:,None,None,:]-V[None,:,:,:]
    ed=(np.roll(V,-1,axis=1)-V)[None,:,:,:]
    c=ed[...,0]*D[...,1]-ed[...,1]*D[...,0]
    return np.all(c< -2*E,axis=2).sum(axis=0)

def verify(row):
    L=row['L'];P=np.r_[*(rack(L,a,p,s) for a,p,s in row['bank'])]
    V=verts(P);n=len(P)
    ij=cKDTree(P[:,:2]).query_pairs(1.415,output_type='ndarray')
    i,j=ij.T;keep=sat_pairs(P,P,i,j)<-1e-8;i,j=i[keep],j[keep]
    rr=list(np.repeat(np.arange(len(i)),2));cc=list(np.column_stack((i,j)).ravel());bb=[1.]*len(i)
    val=[1.]*len(rr)
    c=np.ones(n+1);up=np.r_[np.ones(n),289.]
    proofs=[];err=0.
    # Only use cuts available at the final completed solver row, not newly
    # found cuts that were not yet needed to close it.
    for r in row['cut_log'][:row['records'][-1]['cuts']]:
        X=np.asarray(r['X']);Y=np.asarray(r['Y']);R=np.asarray(r['Rx'],bool);C=np.asarray(r['Cy'],bool)
        assert np.all(np.diff(np.r_[0.,X,L])<1.0) and np.all(np.diff(np.r_[0.,Y,L])<1.)
        assert np.all(np.diff(np.r_[0.,X,L])>0) and np.all(np.diff(np.r_[0.,Y,L])>0)
        coef0,ch=certificate_cut(P,L,X,Y,R,C)
        raw=chord_vertex(V,X[~R],0).sum(axis=0)+chord_vertex(V,Y[C],1).sum(axis=0)+marker_vertex(V,X[R],Y[~C])
        raw_safe=np.maximum(0.,raw-2.2e-7*(int((~R).sum())+int(C.sum())))
        right=float((int((~R).sum())+int(C.sum()))*L+int(R.sum())*int((~C).sum())+2.2e-7)
        err=max(err,float(np.max(abs(coef0-np.maximum(0.,raw-2e-7*(int((~R).sum())+int(C.sum())))))))
        if err>1e-7 or abs(right-ch)>2.1e-8:raise AssertionError((row['mode'],err,right,ch))
        z=np.flatnonzero(raw_safe>1e-12);k=len(bb)
        rr.extend([k]*(len(z)+1));cc.extend([*z,n]);val.extend([*raw_safe[z],1.]);bb.append(right)
        proofs.append(dict(name=r['label'],x_lines=len(X),y_lines=len(Y),max_gap=max(np.diff(np.r_[0.,X,L]).max(),np.diff(np.r_[0.,Y,L]).max())))
    rr.extend([len(bb)]*(n+1));cc.extend(range(n+1));val.extend([1.]*(n+1));bb.append(L*L+2e-7)
    A=coo_array((val,(rr,cc)),shape=(len(bb),n+1)).tocsc()
    bound=Bounds(np.zeros(n+1),up)
    lp=linprog(-c,A_ub=A,b_ub=bb,bounds=list(zip(bound.lb,bound.ub)),method='highs')
    assert lp.success
    lam=np.maximum(0.,-np.asarray(lp.ineqlin.marginals))
    # Independently check the claimed upper using any nonnegative multipliers:
    # c^T x <= lambda^T b + upper^T max(c-A^T lambda,0).
    loss=np.maximum(0.,c-A.T@lam)
    shown=float(lam@bb+loss@up+1e-6)
    out=dict(L=L,mode=row['mode'],candidates=n,cuts=len(proofs),source_coefficient_error=err,original_cuts=proofs,
            analytic_lp_upper=shown,lp_dual_certificate=[(int(i),float(lam[i])) for i in np.flatnonzero(lam)],
            lp_slack_explicit_bounds=float(loss@up))
    if shown>=N:
        actual=milp(np.zeros(n+1),integrality=np.ones(n+1),bounds=bound,
            constraints=[LinearConstraint(A,-np.inf,bb),LinearConstraint(c[None,:],N,np.inf)],
            options=dict(time_limit=8,mip_rel_gap=0.))
        out['target_feasibility']=dict(status=int(actual.status),message=actual.message,found=actual.x is not None)
    return out

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('bank',type=Path);a.add_argument('out',type=Path);args=a.parse_args()
    saved=[]
    for r in json.loads(args.bank.read_text()):
        x=verify(r);saved.append(x);print(r['L'],r['mode'],x['analytic_lp_upper'],x.get('target_feasibility'),flush=True)
        args.out.write_text(json.dumps(saved,indent=2)+'\n')
if __name__=='__main__':main()
