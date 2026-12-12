"""Integer outer cover: near-parallel staggered refill of 96 specified seats."""
import sys,json,hashlib
from pathlib import Path
from decimal import Decimal
import numpy as np
from autoresearch.common.geometry import groups
from .geometry import W,A,R

S=10**6
N=512
HW=6289392                       # outward W/2 in units of 1/S
STEP=10000                       # u bins .01
PITCH=990000                     # inter-slat and within-slat minimum
RELAX=48000                      # signed directional relaxation
L=np.arange(-9*S,9*S,STEP,dtype=np.int64)[:,None]
U=L+STEP

def ceil(z,b):return -((-z)//b)

def cover(X,Y,i):
    m=2*N;j=2*i+1
    C=m*m-j*j; F=2*j*m; D=m*m+j*j
    assert C*C+F*F==D*D and C>0 and F>0
    H=(S//2)*(C+F)-RELAX*D
    r=H+D*(S//2)
    I=C*X+F*Y;J=C*Y-F*X
    lo=np.maximum((C*L-HW*D+H)//F,(H-HW*D-F*U)//C).ravel()
    hi=np.minimum(ceil(C*U-H+HW*D,F),ceil(HW*D-H-F*L,C)).ravel()
    # Keep only candidate blockers which span each whole u bin.
    ii,jj=np.nonzero((L*D>I-r)&(U*D<I+r))
    x=X[jj];y=Y[jj];v=J[jj];a=L[ii,0];b=U[ii,0]
    lower=np.maximum.reduce([ceil(C*b-x*D-r,F),ceil(y*D-F*a-r,C),ceil(v-r,D)])
    upper=np.minimum.reduce([(C*a-x*D+r)//F,(y*D-F*b+r)//C,(v+r)//D])
    keep=(lower<upper)&(upper>lo[ii])&(lower<hi[ii])
    ii=ii[keep];lower=lower[keep];upper=upper[keep]
    order=np.lexsort((lower,ii));ii=ii[order]
    counts=np.bincount(ii,minlength=len(lo))
    status=np.zeros(len(lo),np.int64);head=lo.copy()
    offsets=np.cumsum(counts)-counts
    # Greedy earliest support in the complement of open intervals.
    for t in range(int(counts.max())):
        p=np.flatnonzero(counts>t);k=order[offsets[p]+t]
        x=lower[k];z=upper[k]
        add=np.maximum(0,(np.minimum(x,hi[p])-head[p])//PITCH+1)
        status[p]+=add
        head[p]=np.maximum(head[p]+add*PITCH,z)
    status+=np.maximum(0,(hi-head)//PITCH+1)
    jump=PITCH//STEP
    dp=[0]*jump
    for b in status: dp.append(max(dp[-1],dp[-jump]+int(b)))
    return dp[-1]

def main(root):
    p=next((root/'rewrite').glob('*.csv'))
    [(n,d)]=list(groups(p))
    assert n==144 and np.array_equal(np.array(d,float),R)
    w=Decimal(str(W))/2
    Z=np.asarray([[int((Decimal(t)-w)*S) for t in row[:2]] for row in d[-96:]],dtype=np.int64)
    assert np.max(abs(Z))<6*S and np.array_equal(np.array(d[-96:],float),A)
    # All products in the directional bounds are < 2^50, well below int64.
    out=dict(csv_sha=hashlib.sha256(p.read_bytes()).hexdigest(),box=W,
             angular_cells_each=N,bin_width=STEP/S,slat_reference_spacing=PITCH/S,
             seat_motion=.005,seat_angle_degrees=.5,tilt_angle_degrees=.5,
             slat_u_tolerance=.01,relaxation=RELAX/S,by_reflection=[])
    for sign in [1,-1]:
        C=[cover(Z[:,0],sign*Z[:,1],i) for i in range(N)]
        print(sign,min(C),max(C),np.bincount(C)[42:],flush=True)
        out['by_reflection'].append(dict(sign=sign,capacity=C))
    top=max(max(x['capacity']) for x in out['by_reflection'])
    assert top==48
    out.update(upper_refill=top,total_upper=96+top,required=146)
    if len(sys.argv)>1:(root/'cap.json').write_text(json.dumps(out,indent=2)+'\n')
    print('upper',top,top+96)
if __name__=='__main__':main(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent)
