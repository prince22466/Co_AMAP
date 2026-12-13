"""Upper/actual upright complements of a single analytically constructed core."""
import argparse,hashlib,itertools,json,math
from pathlib import Path
import numpy as np
from scipy.sparse import csr_array
from scipy.sparse.csgraph import maximum_flow
from ..ultra_318.strike import verts,intra,V20
from .core import H,SEP,M,family,place,audit_control
E=2.e-8
def sha(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()

def cross(P,z,axis):
    out=[];k=1-axis
    for p in P:
        c,s=math.cos(p[2]),math.sin(p[2]);R=[[c,s],[-s,c]]
        d=z-p[axis];lo=-math.inf;hi=math.inf
        for n in R:
            x=(-.5-n[axis]*d)/n[k];y=(.5-n[axis]*d)/n[k]
            lo=max(lo,min(x,y));hi=min(hi,max(x,y))
        if hi>lo:out.append((lo+p[k],hi+p[k]))
    return out

def merge(S):
    U=[]
    for a,b in sorted(S):
        if not U or a>U[-1][1]:U.append([a,b])
        else:U[-1][1]=max(U[-1][1],b)
    return U

def free(S,L,R):
    last=L;U=[]
    for a,b in S:
        lo=max(L,a);hi=min(R,b)
        if hi<=lo:continue
        if lo>last:U.append((last,lo))
        last=max(hi,last)
    if last<R:U.append((last,R))
    return U

def flow_core(X,L):
    P=(L-6*H)*.5
    lines=[P+j*H for j in range(7)]
    gaps=[]
    for axis in (0,1):
        G=[]
        for z in lines:
            spans=[(a+E,b-E) for a,b in cross(X,z,axis) if b-a>2*E]
            for a,b in free(merge(spans),0,L):
                c=math.floor(b-a+E)
                if c>0:G.append((z,a,b,c))
        gaps.append(G)
    A,B=gaps
    N=len(A)+len(B)+2;Q=np.zeros((N,N),np.int32)
    for i,(x,a,b,c) in enumerate(A):
        Q[0,i+1]=c
        for j,(y,l,r,k) in enumerate(B):
            if a-E<=y<=b+E and l-E<=x<=r+E:Q[i+1,1+len(A)+j]=1
    for j,(_,_,_,c) in enumerate(B):Q[1+len(A)+j,-1]=c
    F0=maximum_flow(csr_array(Q),0,N-1)
    Y=Q-F0.flow.toarray();S={0};T={0}
    while T:
        T={b for a in T for b in np.flatnonzero(Y[a]>0)}-S;S|=T
    assert (N-1) not in S
    cut=sum(Q[a,b] for a in S for b in range(N) if b not in S)
    assert cut==F0.flow_value
    return dict(lines=lines,gaps=gaps,max_upright=int(cut),cut=sorted(map(int,S)))

def integer_row(Y,z,L,axis):
    S=[]
    for a in Y:
        c,s=np.cos(a[2]),np.sin(a[2]);U=np.array([[1.,0.],[0.,1.],[c,s],[-s,c]])
        v=(1+abs(c)+abs(s))*.5
        K=1-axis;dx=z-a[axis]
        low,high=-math.inf,math.inf
        for n in U:
            if abs(n[K])<1e-14:
                if abs(n[axis]*dx)>=v:low=1;high=0;break
            else:
                x=(-v-n[axis]*dx)/n[K];y=(v-n[axis]*dx)/n[K]
                low=max(low,min(x,y));high=min(high,max(x,y))
        if high>=low:S.append((low+a[K]-2e-6,high+a[K]+2e-6))
    A=free(merge(S),.5+2e-6,L-.5-2e-6)
    R=[];last=-math.inf
    for lo,hi in A:
        k=max(lo,last+1+2e-6)
        while k<=hi:
            R.append(k);last=k;k+=1+2e-6
    return R

def row_fill(X,L):
    best=[]
    for a in (0,1):
        for d in np.linspace(.500002,L-.500002-6*(1+2e-6),33):
            T=[]
            for j in range(7):
                z=d+j*(1+2e-6)
                for w in integer_row(X,z,L,a):
                    T.append((z,w,0.) if a==0 else (w,z,0.))
            if len(T)>len(best):
                Z=np.r_[X,T]
                if intra(Z)>2e-8 and verts(Z).min()>0 and verts(Z).max()<L:best=T
    return np.r_[X,best]

def main():
    arg=argparse.ArgumentParser(description=__doc__);arg.add_argument('folder',type=Path);d=arg.parse_args().folder
    assert sha('autoresearch/common/official_v20.ipynb')==V20
    Q=family(36,1)[0];od=d/'physical';data=[]
    for L in (7.99995,7.980):
        X=place(Q['P'],L);F=flow_core(X,L);Z=row_fill(X,L)
        d0=od/f'{L:.5f}'
        C=audit_control(d0/'tilted_core',X,L);A=audit_control(d0/'row_fill',Z,L)
        data.append(dict(L=L,flow=F,physical_core=C,matched_row_fill=A))
        print(L,F['max_upright'],len(Z),A['side'],flush=True)
    t=math.radians(40);u=.18;L=7.98;p=(L-H)/2
    P=np.array([(0,0,t),(H+u,u,t),(-u,H+u,t),(-H-u,-u,t),(u,-H-u,t)])+[p,p,0.]
    (d/'phase.json').write_text(json.dumps(dict(H=H,angular_degrees=36,v20=V20,phase_inset=M,
                     seed=Q,checks=data,isolated_hub=audit_control(od/'isolated_40',P,L)),indent=2)+'\n')

if __name__=='__main__':main()
