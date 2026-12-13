"""Necessary deletion lower bounds for n182 monotone separable strip profiles."""
import argparse,csv,hashlib,itertools,json,math
from pathlib import Path
import numpy as np
from ..ultra_318.strike import V20,verts
from ..ultra_58_crop.crop import BASE

W=13.970918;L=12.977053;D=W-L;N=182;EPS=1e-8;G0=4.e-6
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def load():
    with open('submission_13.csv') as f:
        header=next(f)
        only=[l for l in f if l.split(',',2)[1]=='182']
        rows=sorted(csv.DictReader([header,*only]),key=lambda r:int(r['square_id']))
    assert [int(r['square_id']) for r in rows]==list(range(N))
    a=np.array([[float(r[k]) for k in ('x','y','angle')] for r in rows]);a[:,:2]+=W/2
    v=verts(a);assert v.min()>0 and v.max()<W
    return a

def axis_range(x,y,a,b,w):
    # For 0<=u'<=1, its mass in [x,y] is at least the available
    # intersection minus the total unspent width, and at most the intersection.
    A=np.maximum(0,np.minimum(y,a+w)-np.maximum(x,a))
    B=np.maximum(0,np.minimum(y,b+w)-np.maximum(x,b))
    # endpoint minimum, exact interior maximum at an endpoint or alignment break.
    T=np.clip(x,a,b)
    C=np.maximum(0,np.minimum(y,T+w)-np.maximum(x,T))
    return np.maximum(0,np.minimum(A,B)-(w-D+G0)),np.maximum.reduce((A,B,C))

def clique_pack(bad,forbidden):
    rest=[set() for _ in range(N)]
    F=set(forbidden)
    for i,j in bad:
        if i not in F and j not in F:rest[i].add(j);rest[j].add(i)
    S={i for i in range(N) if rest[i]}
    best=[]
    for arm in (0,1,2):
        X=S.copy();Z=[]
        while X:
            i=min(X,key=lambda a:(len(rest[a]&X),a if arm!=1 else -a)) if arm!=2 else min(X)
            C=[i];Y=rest[i]&X
            while Y:
                j=min(Y,key=lambda a:(-len(rest[a]&Y),a if arm!=1 else -a))
                C.append(j);Y&=rest[j]
            X.difference_update(C)
            if len(C)>1:Z.append(sorted(C))
        if sum(len(x)-1 for x in Z)>sum(len(x)-1 for x in best):best=Z
    return best

def exact_cover(arcs,forbidden):
    from functools import lru_cache
    F=set(forbidden);G=[0]*N
    for i,j in arcs:
        if i not in F and j not in F:
            G[i]|=1<<j;G[j]|=1<<i
    def bits(S):
        while S:
            k=(S&-S).bit_length()-1
            yield k;S&=S-1
    @lru_cache(None)
    def f(S):
        N0=[(G[i]&S,i) for i in bits(S)]
        N1=[(x,i) for x,i in N0 if x]
        if len(N1)!=len(N0):return f(sum(1<<i for x,i in N1))
        if not N1:return 0
        for x,i in N1:
            if x.bit_count()==1:return 1+f(S^x)
        V=1<<N1[0][1];D0=V
        while D0:
            U=0
            for i in bits(D0):U|=G[i]&S
            D0=U&~V;V|=D0
        if V!=S:return f(V)+f(S^V)
        g,i=max(N1,key=lambda t:(t[0].bit_count(),-t[1]));b=1<<i
        return min(1+f(S^b),g.bit_count()+f(S^(b|g)))
    z=f(sum(1<<i for i in range(N) if G[i]))
    return len(F)+z,f.cache_info().currsize

class Model:
    def __init__(self):
        Q=load();self.Q=Q
        I,J=np.triu_indices(N,1)
        V=Q[J,:2]-Q[I,:2]
        K=np.all(np.maximum(0,np.abs(V)-D)<math.sqrt(2)+EPS,axis=1)
        self.I=I[K];self.J=J[K];self.V=V[K]
        self.Z0=np.minimum(Q[self.I,:2],Q[self.J,:2]);self.Z1=np.maximum(Q[self.I,:2],Q[self.J,:2])
        U=Q[self.I,2];V=Q[self.J,2]
        A=np.stack((U,U+math.pi/2,V,V+math.pi/2),axis=1)
        shape=np.sign(self.V)[:,None,:]
        self.A=np.stack((np.cos(A),np.sin(A)),axis=2)*shape
        self.T=np.stack((-np.sin(A),np.cos(A)),axis=2)*shape
        self.angle=V-U
        self.H=.5*(1+np.abs(np.cos(V-U))+np.abs(np.sin(V-U)))
        self.wall=(np.abs(np.cos(Q[:,2]))+np.abs(np.sin(Q[:,2])))*.5
        self.cache={}

    def xchart(self,axis,a,b,w):
        k=axis,a,b,w
        if k not in self.cache:
            P,R=axis_range(self.Z0[:,axis],self.Z1[:,axis],a,b,w)
            c=self.Z1[:,axis]-self.Z0[:,axis]
            h0,h1=axis_range(0,self.Q[:,axis],a,b,w)
            self.cache[k]=(np.maximum(0,c-R),c-P,self.Q[:,axis]-h1,self.Q[:,axis]-h0)
        return self.cache[k]

    def chart(self,box,width,mode,th=0.):
        a,b,c,d=box
        X=self.xchart(0,a,b,width);Y=self.xchart(1,c,d,width)
        if mode=='fixed':
            def pro(A):
                U=np.array([X[0],Y[0]]).T[:,None,:]*A
                V=np.array([X[1],Y[1]]).T[:,None,:]*A
                return np.maximum(abs(np.minimum(U,V).sum(axis=2)),abs(np.maximum(U,V).sum(axis=2)))
            M=pro(self.A)
            if th:
                M+=math.sin(th)*pro(self.T)
                ts=self.angle
                f=lambda t:.5*(1+np.abs(np.cos(t))+np.abs(np.sin(t)))
                hpair=np.minimum(f(ts-2*th),f(ts+2*th))
                hpair[np.ceil((ts-2*th)/(math.pi/2))<=np.floor((ts+2*th)/(math.pi/2))]=1.
                h=np.maximum(.5,self.wall-math.sqrt(2)/2*th)
            else:
                hpair=self.H;h=self.wall
            bad=M.max(axis=1)<hpair-EPS
        else:
            bad=(np.hypot(X[1],Y[1])<1-EPS);h=.5
        lims=np.array([X[3],L-X[2],Y[3],L-Y[2]])
        wall_forbid=np.flatnonzero(np.min(lims,axis=0)+G0<h-EPS)
        arcs=list(zip(self.I[bad].tolist(),self.J[bad].tolist()))
        f=wall_forbid.tolist()
        J=clique_pack(arcs,f)
        B=len(f)+sum(len(k)-1 for k in J)
        z=dict(box=box,bound=B,forbidden=f,cliques=J,bad_edges=len(arcs))
        if B<27:
            e,c=exact_cover(arcs,f)
            if e>B:z.update(bound=e,cover_states=c,cover_arcs=arcs)
        return z

def run(M,w,mode,theta=0.,step=.33,refine=2):
    K=W-w
    edge=np.linspace(0,K,math.ceil(K/step)+1).tolist()
    edge=[round(t,13) for t in edge];edge[-1]=round(K,13)
    R=[]
    def chart(a,b,c,d,depth):
        Z=M.chart([a,b,c,d],w,mode,math.radians(theta))
        if Z['bound']<27 and depth<refine:
            if b-a>=d-c:
                p=round((a+b)/2,13)
                return [0,p,chart(a,p,c,d,depth+1),chart(p,b,c,d,depth+1)]
            p=round((c+d)/2,13)
            return [1,p,chart(a,b,c,p,depth+1),chart(a,b,p,d,depth+1)]
        R.append(Z)
        return Z
    S=[chart(edge[i],edge[i+1],edge[j],edge[j+1],0) for i,j in
       itertools.product(range(len(edge)-1),repeat=2)]
    z=min(T['bound'] for T in R)
    return dict(width=w,mode=mode,theta=theta,split_edges=edge,cases=S,minimum=z,
                leaves=len(R),fewest=sum(T['bound']==z for T in R))

def main():
    arg=argparse.ArgumentParser(description=__doc__);arg.add_argument('folder',type=Path);d=arg.parse_args().folder
    assert sha('submission_13.csv')==BASE and sha('autoresearch/common/official_v20.ipynb')==V20
    M=Model();S=[]
    for w,mode,theta,r in [(1.,'fixed',0.,0),(1.025,'fixed',0.,2),(1.1,'fixed',0.,2),(1.,'fixed',.10,2),(1.,'fixed',.25,2),(1.,'all',0.,2)]:
        z=run(M,w,mode,theta,.33,r);S.append(z)
        print(w,mode,theta,z['minimum'],z['fewest'],z['leaves'],flush=True)
    (d/'bound.json').write_text(json.dumps(dict(W=W,L=L,source_guard=G0,baseline_sha=BASE,v20=V20,cases=S),separators=(',',':'))+'\n')

if __name__=='__main__':main()
