"""Exact conditioning of the *preconditioning factors* captured from original
sequential filter. Preserve zeros and never recondition old marginals for means.
"""
import numpy as np
from scipy.special import logsumexp

def normalize(a):
    a=np.asarray(a,float);assert np.isfinite(a).all() and (a>=0).all() and (a.sum(-1)>0).all()
    return a/a.sum(-1,keepdims=True)
def law(p,N):
    """Batched conditional marginals and log sum probability, shared exact N.
    Each prefix or suffix is renormalized for numerical stability; zeros physical.
    """
    p=normalize(p);T,R,C=p.shape;assert C==N+1
    if N==0:return np.ones_like(p),np.zeros(T)
    pre=np.zeros((T,R+1,C));suf=np.zeros_like(pre);pre[:,0,0]=1;suf[:,R,0]=1
    norm=np.zeros(T)
    for i in range(R):
        j=R-i-1
        for k in range(C):
            pre[:,i+1,k:]+=pre[:,i,:C-k]*p[:,i,k,None]
            suf[:,j,k:]+=suf[:,j+1,:C-k]*p[:,j,k,None]
        a=pre[:,i+1].sum(-1);b=suf[:,j].sum(-1)
        if (a<=0).any() or (b<=0).any():raise ValueError('infeasible factor support')
        pre[:,i+1]/=a[:,None];suf[:,j]/=b[:,None];norm+=np.log(a)
    out=np.zeros_like(p)
    for k in range(C):
        rev=C-k
        out[:,:,k]=p[:,:,k]*np.einsum('tri,tri->tr',pre[:,:R,:rev],suf[:,1:,:rev][:,:,::-1])
    if (out.sum(-1)<=0).any() or (pre[:,-1,N]<=0).any():raise ValueError('zero total probability')
    out/=out.sum(-1,keepdims=True)
    total=out@np.arange(C)
    if not np.allclose(total.sum(1),N,atol=2e-7,rtol=0):raise RuntimeError('conditional mean sum mismatch')
    return out,norm+np.log(pre[:,-1,N])
def tilted(a,delta):
    # Clip only correction, not the physical support of original factors.
    a=normalize(a);z=np.where(a>0,np.log(np.maximum(a,1e-300)),-np.inf)+np.clip(delta,-1.5,1.5)
    z-=logsumexp(z,axis=-1,keepdims=True);return np.exp(z)
def map_same_total(p,N):
    """Joint product MAP under current total N, exact truncated max-sum DP."""
    T,R,C=p.shape;assert C==N+1
    dp=np.full((T,C),-np.inf);dp[:,0]=0;back=np.zeros((T,R,C),np.int16)
    l=np.where(p>0,np.log(np.maximum(p,1e-300)),-np.inf)
    for i in range(R):
        nxt=np.full_like(dp,-np.inf)
        for k in range(C):
            v=dp[:,:C-k]+l[:,i,k,None];better=v>nxt[:,k:]
            nxt[:,k:]=np.where(better,v,nxt[:,k:]);back[:,i,k:]=np.where(better,k,back[:,i,k:])
        dp=nxt
    if not np.isfinite(dp[:,N]).all():raise ValueError('MAP support infeasible')
    idx=np.arange(T);s=np.full(T,N,int);out=np.empty((T,R),np.int16)
    for i in range(R-1,-1,-1):
        a=back[idx,i,s];out[:,i]=a;s-=a
    assert not s.any();return out
