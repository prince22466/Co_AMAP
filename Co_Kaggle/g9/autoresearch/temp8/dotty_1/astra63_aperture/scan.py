"""Lower support of opposite Ferrers banks along a fixed d=x-y ray."""
import numpy as np
def bounds(D,A,W,profile=(6,5,4,3,2,1)):
    D,A=np.broadcast_arrays(np.asarray(D),np.asarray(A))
    c,s=np.cos(A),np.sin(A)
    q=c+abs(s); h=np.where(A>=0,c-s,-c-s)
    k=q+np.abs(D)
    for i,b in enumerate(profile,1):
        if b:
            r=D-(i-b)
            k=np.maximum(k,i+b+np.minimum(q-abs(r),(1-h*r)/q))
    return k

