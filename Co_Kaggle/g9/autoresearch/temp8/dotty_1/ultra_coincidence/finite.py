"""Exact translated finite crop of rational interdigitated half-lattices."""
import argparse,bisect,collections,hashlib,json,math
from fractions import Fraction as F
from pathlib import Path
from .seam import phase
PAD=F(1,50000)
S13='82b14f99d588757569c19df1f50dab70fbea953817cec546c862c59aeefcaac8'
BASE='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616'
LVAL=('20.40','20.72','24.40','24.72','28.40','28.72','30.40','30.72')
def supp(Q):p,q,d=Q;return F(abs(p)+abs(q),2*d)
class Tree:
    def __init__(self,S):
        self.S=sorted(set(S));self.idx={v:i for i,v in enumerate(self.S)}
        self.n=1<<(len(self.S)-1).bit_length();self.M=[0]*(2*self.n);self.A=self.M.copy()
    def add(self,u,v,d):
        a=self.idx[u];b=self.idx[v]
        def rec(i,l,h):
            if a<=l and h<=b:self.M[i]+=d;self.A[i]+=d;return
            k=(l+h)//2
            if a<=k:rec(i*2,l,k)
            if b>k:rec(i*2+1,k+1,h)
            self.M[i]=self.A[i]+max(self.M[i*2],self.M[i*2+1])
        rec(1,0,self.n-1)
    def where(self):
        i=1
        while i<self.n:
            i*=2
            if self.M[i+1]>self.M[i]:i+=1
        return self.S[min(i-self.n,len(self.S)-1)]
def xints(x0,d,h,L,D):
    a=h-x0;b=L-h-x0
    for z in range(math.ceil((a-D)/d),math.floor(b/d)+1):
        l=max(F(0),a-d*z);r=min(D,b-d*z)
        if l<=r:yield l,r,x0+d*z
def tiles(Q,upper,L,h,s,D,yl,yr):
    d=Q[2];w=supp(Q)
    out=[]
    for n in range(math.ceil((L+h)*d)+1):
        k=n if upper else -n
        y0=F(k,d)+(h/2 if upper else -h/2)
        a=max(yl,w-y0);b=min(yr,L-w-y0)
        if a>b:continue
        x0=phase(Q,k)+(0 if upper else s)
        for l,r,x in xints(x0,d,w,L,D):
            out.append((l,r,a,b,x,y0))
    return out
def wind(A,B,h,s,L):
    D=F(math.lcm(A[2],B[2]));yl=L/4;yr=3*L/4
    M=[tiles(A,True,L,h,s,D,yl,yr),tiles(B,False,L,h,s,D,yl,yr)]
    events=collections.defaultdict(lambda:[[],[]]);X=[0,D]
    for C in M:
        for a,b,c,d,_,_ in C:
            X.extend((a,b));events[c][0].append((a,b));events[d][1].append((a,b))
    U=Tree(X);best=0;tx=ty=0
    for y,(add,remove) in sorted(events.items()):
        for a,b in add:U.add(a,b,1)
        if U.M[1]>best:best=U.M[1];tx=U.where();ty=y
        for a,b in remove:U.add(a,b,-1)
    sets=[[([x+tx,y+ty]) for a,b,c,d,x,y in C if a<=tx<=b and c<=ty<=d] for C in M]
    assert sum(map(len,sets))==best and tx>=0 and yl<=ty<=yr
    return best,tx,ty,sets
def grid_profile(Q,L):
    d=Q[2];w=supp(Q);bound=max(0,math.floor((L-2*w)*d)+1)
    rows=[]
    for j in range(bound):rows.append([(a,b) for a,b,x in xints(phase(Q,j),d,w,L,d)])
    T=Tree([0,d]+[x for row in rows for z in row for x in z])
    C=[0]
    for M in rows:
        for a,b in M:T.add(a,b,1)
        C.append(T.M[1])
    return C
def separated(A,B,L,CA,CB):
    ya=L/4;yb=3*L/4;hA=supp(A);hB=supp(B);dA=A[2];dB=B[2]
    X=sorted({ya,yb}|{h for i in range(len(CA)) if ya<=(h:=L-2*hA-F(i,dA))<=yb}|
                    {h for i in range(len(CB)) if ya<=(h:=2*hB+F(i,dB))<=yb})
    return max((CA[max(0,math.floor((L-z-2*hA)*dA)+1)]
                +CB[max(0,math.floor((z-2*hB)*dB)+1)],z) for z in X)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('d',type=Path);o=p.parse_args();d=o.d
    assert hashlib.sha256(Path('submission_13.csv').read_bytes()).hexdigest()==BASE
    s=Path('dotty_1/ultra_wedge_transfer/s13_details.csv')
    if not s.exists():s=d/'s13_details.csv'
    assert hashlib.sha256(s.read_bytes()).hexdigest()==S13
    import csv
    widths={int(a['n']):min(math.ceil(math.sqrt(int(a['n']))),float(a['L']) if float(a['L'])>0 else math.inf) for a in csv.DictReader(s.open())}
    profiles=json.loads((d/'seams.json').read_text())
    rows=[];memo={}
    for x in LVAL+('5.80','6.20','7.20'):
        L=F(x)-PAD
        owned=max(n for n,t in widths.items() if t<=float(x))
        for j,q in enumerate(profiles):
            if j<3:continue
            A=tuple(q['A']);B=tuple(q['B'])
            # The widest common-period pairs are included only where
            # near-sized shared-period controls can be compared.
            if q['physical_period']>30 and float(x)<20:continue
            h=F(q['h']['exact']);s=F(q['phase']['exact'])
            keyA=(A,L);keyB=(B,L)
            if keyA not in memo:memo[keyA]=grid_profile(A,L)
            if keyB not in memo:memo[keyB]=grid_profile(B,L)
            sep,y0=separated(A,B,L,memo[keyA],memo[keyB])
            n,tx,ty,P=wind(A,B,h,s,L)
            r=dict(j=j,L=x,count=n,counts=list(map(len,P)),tx=str(tx),ty=str(ty),straight=sep,straight_y=str(y0),
                   owned_capacity=owned,own_side=widths[n])
            assert n>0
            rows.append(r)
        print(x,'best',max(r['count'] for r in rows if r['L']==x),'best shared gain',
              max(r['count']-r['straight'] for r in rows if r['L']==x),'owned',owned,flush=True)
        (d/'finite.json').write_text(json.dumps(rows,separators=(',',':'))+'\n')
if __name__=='__main__':main()
