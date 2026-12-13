"""Directed fixed-point recheck of all archived n182 continuous-strip cuts."""
import argparse,csv,hashlib,itertools,json,math
from decimal import Decimal as D,getcontext
from functools import lru_cache
from pathlib import Path
import mpmath as mp
getcontext().prec=85
mp.mp.dps=75;I=mp.iv;I.dps=55
S=10**36
E=10**64 # 1e-8 in products scaled by S^2
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def dec(t):
    x=D(str(t))*S; n=int(x);assert x==n
    return n
def J(x):return I.mpf(str(x))
def lo(x):return mp.mp.make_mpf(x._mpi_[0])
def hi(x):return mp.mp.make_mpf(x._mpi_[1])
def lower(x):return int(mp.floor(lo(x*S)))
def upper(x):return int(mp.ceil(hi(x*S)))
def normbounds(a):
    c,s=I.cos(a),I.sin(a)
    return ((lower(c),upper(c)),(lower(s),upper(s)))

def cover(E,F):
    # Independent exact graph branch: each conflict must drop either
    # endpoint; reduce leaves and complete one connected component at a time.
    G={tuple(sorted(e)) for e in E if not set(e)&F}
    @lru_cache(None)
    def f(A):
        if not A:return 0
        Q={}
        for i,j in A:
            Q.setdefault(i,set()).add(j);Q.setdefault(j,set()).add(i)
        def remove(z):return tuple(t for t in A if z not in t)
        for t,V in Q.items():
            if len(V)==1:return 1+f(remove(next(iter(V))))
        k=max(Q,key=lambda u:len(Q[u]))
        H={k};T={k}
        while T:
            T=set.union(*(Q[i] for i in T))-H;H|=T
        if len(H)<len(Q):
            return f(tuple(t for t in A if t[0] in H))+f(tuple(t for t in A if t[0] not in H))
        j=max(Q[k],key=lambda u:len(Q[u]))
        return 1+min(f(remove(k)),f(remove(j)))
    return len(F)+f(tuple(sorted(G)))

class Auditor:
    def __init__(self,C,z):
        with open('submission_13.csv') as f:
            h=next(f);R=[x for x in f if x.split(',',2)[1]=='182']
        T=sorted(csv.DictReader([h,*R]),key=lambda x:int(x['square_id']))
        assert [int(r['square_id']) for r in T]==list(range(182))
        self.w=dec(z['width']);self.W=dec(C['W']);self.L=dec(C['L']);self.d=self.W-self.L;self.g=dec(C['source_guard'])
        self.P=[tuple(dec(t[k])+self.W//2 for k in ('x','y')) for t in T]
        self.A=[J(t['angle']) for t in T]
        self.mode=z['mode'];self.ang=I.pi*J(z['theta'])/180
        self.sin=upper(I.sin(self.ang))
        self.axis={}
        self.observed=0;self.strongest=-1;self.margin=None
        self.ext=[];lo_wall=[self.W,self.W];hi_wall=[self.W,self.W]
        for i,p in enumerate(self.P):
            a=self.A[i]
            h=(abs(I.cos(a))+abs(I.sin(a)))/2
            assert min(p)>=upper(h) and max(p)+upper(h)<=self.W
            for k in (0,1):
                lo_wall[k]=min(lo_wall[k],p[k]-lower(h))
                hi_wall[k]=min(hi_wall[k],self.W-p[k]-lower(h))
            v=lower(h-I.sqrt(2)*self.ang/2)
            self.ext.append(S//2 if self.mode=='all' else max(S//2,v))
        assert all(lo_wall[k]+hi_wall[k]<=self.g for k in (0,1))
        self.wall_count=self.pair_count=self.exact_calls=0

    @lru_cache(None)
    def interval(self,x,y,a,b):
        # Intersection length of fixed [x,y] and moving [t,t+w]. Unimodal:
        # check the endpoints and the projection of x onto [a,b].
        def overlap(t):return max(0,min(y,t+self.w)-max(x,t))
        p,q=overlap(a),overlap(b)
        return max(0,min(p,q)-(self.w-self.d+self.g)),max(p,q,overlap(min(b,max(a,x))))

    def vector_range(self,i,j,box):
        out=[]
        for axis in (0,1):
            x=self.P[i][axis];y=self.P[j][axis]
            h,l=sorted((x,y));z0,z1=self.interval(h,l,*box[2*axis:2*axis+2])
            p,q=max(0,l-h-z1),l-h-z0
            assert q>=p
            out.append((p,q) if y>=x else (-q,-p))
        return out

    @lru_cache(None)
    def pair_geom(self,i,j):
        a,b=self.A[i],self.A[j];delta=b-a
        H=lambda t:(1+abs(I.cos(t))+abs(I.sin(t)))/2
        if not self.sin:h=lower(H(delta))
        else:
            p,q=delta-2*self.ang,delta+2*self.ang
            r,t=p/(I.pi/2),q/(I.pi/2)
            h=S if mp.ceil(lo(r))<=mp.floor(hi(t)) else min(lower(H(p)),lower(H(q)))
        o=[a,a+I.pi/2,b,b+I.pi/2]
        return h,[normbounds(t) for t in o],[normbounds(t+I.pi/2) for t in o]

    def edge(self,i,j,box):
        r=self.vector_range(i,j,box)
        if self.mode=='all':
            M=sum(max(abs(p),abs(q))**2 for p,q in r)
            margin=(S-E//S)**2-M
        else:
            h,A,T=self.pair_geom(i,j)
            def projection(u):
                ab=[(min(v),max(v)) for v in ([p*a,p*b,q*a,q*b] for (p,q),(a,b) in zip(r,u))]
                return max(abs(sum(x[0] for x in ab)),abs(sum(x[1] for x in ab)))
            m=max(projection(a)+(self.sin*projection(t)+S-1)//S for a,t in zip(A,T))
            margin=h*S-m-E
        assert margin>0,(i,j,box,self.mode,margin)
        self.pair_count+=1
        self.margin=margin if self.margin is None else min(self.margin,margin)

    def verify(self,z,box,sealed):
        assert tuple(dec(a) for a in z['box'])==box
        F=set(z['forbidden']);assert len(F)==len(z['forbidden']) and all(0<=i<182 for i in F)
        for i in F:
            cap=[]
            for a,x in enumerate(self.P[i]):
                p,q=self.interval(0,x,*box[2*a:2*a+2]);cap.extend((x-p,self.L-x+q))
            assert min(cap)+self.g<self.ext[i]-E//S,(i,box,cap,self.ext[i])
            self.wall_count+=1
        H=F.copy();selected=set();lb=len(F)
        for C in z['cliques']:
            assert len(C)>1 and len(set(C))==len(C) and not H.intersection(C)
            H.update(C);lb+=len(C)-1
            selected.update((i,j) for i,j in itertools.combinations(sorted(C),2))
        if 'cover_arcs' in z:
            E0={tuple(a) for a in z['cover_arcs']};assert len(E0)==len(z['cover_arcs'])
            assert all(0<=i<j<182 for i,j in E0) and selected<=E0
            selected=E0;lb=cover(E0,F);self.exact_calls+=1
        assert lb==z['bound']
        for i,j in sorted(selected):self.edge(i,j,box)
        self.observed+=1
        sealed.append(lb)

def main():
    arg=argparse.ArgumentParser(description=__doc__);arg.add_argument('folder',type=Path);d=arg.parse_args().folder
    p=d/'bound.json';C=json.loads(p.read_bytes())
    sb=Path('submission_13.csv');nb=Path('autoresearch/common/official_v20.ipynb')
    assert C['baseline_sha']==sha(sb)=='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616'
    assert C['v20']==sha(nb)=='62a7f4f2d525a07643bfbee5dea1413e5829172b624046086824140e4b398703'
    out=[]
    for z in C['cases']:
        A=Auditor(C,z);X=list(map(dec,z['split_edges']))
        assert X[0]==0 and X[-1]==A.W-A.w and all(u<v for u,v in zip(X,X[1:]))
        V=[];areas=[0,0]
        def walk(data,box):
            if isinstance(data,dict):
                A.verify(data,box,V)
                a=(box[1]-box[0])*(box[3]-box[2])
                areas[0]+=a
                if data['bound']<27:areas[1]+=a
                return
            which,p,z0,z1=data;i=2*which;p=dec(p);assert which in (0,1) and box[i]<p<box[i+1]
            L=list(box);H=list(box);L[i+1]=p;H[i]=p
            walk(z0,tuple(L));walk(z1,tuple(H))
        X0=list(itertools.product(zip(X,X[1:]),repeat=2))
        assert len(X0)==len(z['cases'])
        for ((a,b),(c,e)),x in zip(X0,z['cases']):walk(x,(a,b,c,e))
        assert len(V)==A.observed==z['leaves'] and min(V)==z['minimum'] and V.count(min(V))==z['fewest']
        assert areas[0]==(A.W-A.w)**2
        out.append(dict(width=z['width'],mode=z['mode'],theta=z['theta'],minimum=min(V),charts=len(V),
                        maximum_retained=182-min(V),directed_arc_checks=A.pair_count,wall_checks=A.wall_count,
                        uncertain_charts_for_156=sum(x<27 for x in V),
                        uncertain_start_area_fraction=str(D(areas[1])/D(areas[0])),
                        revisit_exact_graph=A.exact_calls,least_raw_guard_scaled2=str(A.margin)))
        print(out[-1],flush=True)
    (d/'audit.json').write_text(json.dumps(dict(primary_sha=sha(p),precise_scale=S,source_count_only=182,cases=out),indent=2)+'\n')

if __name__=='__main__':main()
