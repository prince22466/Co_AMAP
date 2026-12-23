"""Backward seven-bit orbital row selection for the pinned FeMoCo S21 instance."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.linalg import qr, solve_triangular, eigh
from dfthcsos.verify import load_inputs, heuristic_costs
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors


def get_target(model):
    n = model.num_orbitals
    p, q = np.tril_indices(n)
    scale = np.where(p == q, 1., np.sqrt(2.))
    target = model.ref["tei"][p[:, None], q[:, None], p[None, :], q[None, :]] * scale[:, None]*scale[None, :]
    i, s = (p == q).astype(float), model.S[p, q]*scale
    target += .5*(np.outer(i,s)+np.outer(s,i))
    return target,p,q,scale


def span(P, target):
    q,r = qr(P.T, mode='economic', check_finite=False)
    m=q.T@target@q
    err=float(np.linalg.norm(target-q@m@q.T))
    return q,r,m,err


def screen(P, target, limits):
    R,B,D = P.shape
    sel = np.ones(R*B,dtype=bool)
    ids=np.arange(R*B)
    out={}
    flat=P.reshape(-1,D)
    for count in limits:
        active=ids[sel]
        qq,rr,mm,last=span(flat[sel], target)
        inv=solve_triangular(rr,np.eye(rr.shape[0]),check_finite=False)
        H=inv@inv.T
        Z=inv@mm@inv.T
        A=inv@mm
        V=A@A.T
        errsq=last**2
        # Cholesky-Schur rank-one downdates of Gram inverse H and moments Z, V.
        for _ in range(len(active)-R*count):
            h=np.maximum(np.diag(H),1e-30)
            loss=(2*np.diag(V)/h)-(np.diag(Z)/h)**2
            remaining=sel.reshape(R,B).sum(1)
            eligible=(remaining[active//B]>count) & sel[active]
            idx=np.argmin(np.where(eligible,loss,np.inf))
            assert eligible[idx]
            if loss[idx]<-1e-9: raise ValueError(f'negative incremental loss {loss[idx]}')
            errsq+=loss[idx]
            v=np.sqrt(h[idx]); x=H[:,idx]/v; z=Z[:,idx]/v; y=V[:,idx]/v
            s=z[idx]/v; t=y[idx]/v
            xx=np.outer(x,x); xz=np.outer(x,z); xy=np.outer(x,y)
            V+=-xy-xy.T-np.outer(z,z)+s*(xz+xz.T)+(t-s*s)*xx
            Z+=-xz-xz.T+s*xx
            H-=xx
            sel[active[idx]]=False
        if not np.all(sel.reshape(R,B).sum(1)==count): raise RuntimeError('unequal groups')
        qq,rr,mm,actual=span(flat[sel],target)
        if abs(actual**2-errsq)>1e-7: raise ArithmeticError((actual,errsq))
        out[count]=(sel.copy(),actual,float(np.sqrt(errsq)))
        print('B',count,'independent floored E2',actual,flush=True)
    return out


def psd_refit(P,target,w,sweeps):
    r,b,d=P.shape; c=w.shape[-1]
    # QR per group whitens each orbital projector frame.
    frames=[]; moments=[]
    for i in range(r):
        q,rr=qr(P[i].T,mode='economic',check_finite=False)
        frames.append(q.T); a=rr@w[i]; moments.append(a@a.T)
    f=np.array(frames); mom=np.array(moments)
    xt=f.reshape(r*b,d)@f.reshape(r*b,d).T
    xt=xt.reshape(r,b,r,b).transpose(0,2,1,3)
    proj=f@target@f.transpose(0,2,1)
    for i in range(r):
        for j in range(r):
            if i!=j: proj[i]-=xt[i,j]@mom[j]@xt[j,i]
    for _ in range(sweeps):
        for i in range(r):
            ev,e=eigh(proj[i],subset_by_index=[b-c,b-1],driver='evr',check_finite=False)
            new=(e*np.maximum(ev,0))@e.T
            delta=new-mom[i]; mom[i]=new
            for j in range(r):
                if i!=j: proj[j]-=xt[j,i]@delta@xt[i,j]
    est=np.sum(f.transpose(0,2,1)@(mom@f),axis=0)
    return float(np.linalg.norm(est-target))


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--input',required=True,type=Path)
    a.add_argument('--out',required=True,type=Path)
    a.add_argument('--reference-receipt',required=True,type=Path)
    a.add_argument('--anchor-receipt',required=True,type=Path)
    a.add_argument('--local-words',type=Path)
    a.add_argument('--sweeps',type=int,default=5)
    a=a.parse_args()
    model=load_inputs(a.input)
    with np.load(a.input,allow_pickle=False) as g:
        w=g['W']; edges=g['tree_edges']; words=g['angle_words']
    R,B,C=w.shape
    assert (R,B,C)==(9,127,45)
    target,p,q,scale=get_target(model)
    r= reconstruct_u_vectors(words / 64.,edges)
    r/=np.linalg.norm(r,axis=1,keepdims=True)
    P=(r[76:,p]*r[76:,q]*scale).reshape(R,B,-1)
    base=json.loads(a.reference_receipt.read_text()); anc=json.loads(a.anchor_receipt.read_text())
    assert base['status']==anc['status']=='PASS'
    cap=base['score']/15
    results=screen(P,target,[127,126,125,124,120,112,111,105,95,79])
    summary=[]
    for b,(sel,err,pred) in results.items():
        h=heuristic_costs(76,R,b,C,7)
        Q=h['qubits']+35
        assert h['temporary_qubits']>=128-35-(76+R*b-1).bit_length()
        lookup=(cap/(anc['lambda_eff']*Q)-h['toffoli'])/2
        record={'B':b,'E2_unrestricted_span_floor_ha':err,'downdate_predicted_floor_ha':pred,'Q':Q,'heuristic_T':h['toffoli'],'lookup_budget_per_pass_fixed_lambda':lookup}
        if b in [127,126,125,111,95]:
            Pk=P.reshape(-1,P.shape[-1])[sel].reshape(R,b,-1)
            wk=w.reshape(-1,C)[sel].reshape(R,b,C)
            record['grouped_psd_E2_ha']=psd_refit(Pk,target,wk,a.sweeps)
        summary.append(record)
    result={'tested_family':'greedy seven-bit orbital row subsets at nine groups and 45 channels; no angle retuning or unrestricted claim','conditional_budget':'same effective lambda as R04; actual lookup cost and new normalization unverified', 'sweeps':a.sweeps,'shapes':summary}
    a.out.write_text(json.dumps(result,indent=2)+'\n')
    if a.local_words:
        np.savez(a.local_words,**{'keep_'+str(b):v[0] for b,v in results.items()})
    print(json.dumps(result,indent=2))
if __name__=='__main__': main()
