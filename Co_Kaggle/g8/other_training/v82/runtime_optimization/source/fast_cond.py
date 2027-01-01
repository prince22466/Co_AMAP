"""Equivalent aggregate conditioning: preserve tilt and all prefix/suffix
products, compute only required coefficients of final convolution."""
import numpy as np
def fast_cond(self,mass,N):
    n,k=mass.shape;N=int(N)
    if N<0 or N>n*(k-1):return None
    if N==0:
        p=np.zeros_like(mass);p[:,0]=1;return p
    logv=np.arange(k);l=-20.;h=20.
    for _ in range(18):
        z=(l+h)/2;v=mass*np.exp(np.clip(z*logv,-80,80));v/=np.maximum(v.sum(1,keepdims=True),1e-300)
        if (v@logv).sum()<N:l=z
        else:h=z
    a=np.zeros((n+1,N+1));b=a.copy();a[0,0]=1.;b[n,0]=1.
    for i in range(n):
        z=np.convolve(a[i],v[i])[:N+1];a[i+1]=z/max(z.sum(),1e-300)
    for i in range(n-1,-1,-1):
        z=np.convolve(b[i+1],v[i])[:N+1];b[i]=z/max(z.sum(),1e-300)
    out=np.zeros_like(v);width=min(k,N+1)
    # Same coefficient band identity already used by V76. Short grids
    # keep the reference path exactly; long grids omit only unused products.
    if N+1<128 or 3*width>=N+1:
        for i in range(n):
            z=np.convolve(a[i],b[i+1])[:N+1]
            out[i,:width]=v[i,:width]*z[N-np.arange(width)]
    else:
        padded=np.zeros(N+width)
        for i in range(n):
            padded[width-1:]=a[i]
            band=np.correlate(padded,b[i+1][::-1],'valid')[::-1]
            out[i,:width]=v[i,:width]*band
    s=out.sum(1,keepdims=True)
    return None if (s<=1e-250).any() else out/s
