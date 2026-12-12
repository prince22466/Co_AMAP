"""Five rectangles: guarded nominal-integer waste certificates, no donor search."""
import argparse,csv,hashlib,itertools,json,math
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from ..ultra_318.strike import V20,validate,verts
from ..ultra_58_crossweave.receipt import audit as v20_audit
SIDES='82b14f99d588757569c19df1f50dab70fbea953817cec546c862c59aeefcaac8'
S13=Path(__file__).parent.parent / 'ultra_coincidence' / 's13_details.csv'

def sha(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def frontier(s):
    out=[]
    for a,b in sorted(set(s)):
        if not out or b<out[-1][1]:out.append((a,b))
    return out

def guillotine(rect):
    V=1<<len(rect);D=[[] for _ in range(V)]
    for k,(w,h) in enumerate(rect):D[1<<k]=sorted({(w,h),(h,w)})
    for s in range(1,V):
        if D[s]:continue
        L=[]; t=(s-1)&s
        while t:
            q=s^t
            if t<q:
                for (a,b),(x,y) in itertools.product(D[t],D[q]):
                    L+=((a+x,max(b,y)),(max(a,x),b+y))
            t=(t-1)&s
        D[s]=frontier(L)
    return min(max(x,y) for x,y in D[-1]),D[-1]

def holes(r,c,m=5):
    return max(0,r,c,r+c-(m+1))

def ceiling(K,eta,tickets,m=5):
    # tickets=(a,b,count,sx,sy); sx/sy are optimism for the net squeeze
    # AFTER guard. Remaining <=m−len(tickets) ordinary modules have no credit.
    # Work either 0,1,2 special rectangles; no library or position enumeration.
    assert 0<eta<1 and 0<=len(tickets)<=2<=m
    if sum(max(0,t[3],t[4]) for t in tickets)>=1+eta:return None
    if not tickets:return (K-1)**2,[] # all upright
    intr=sum(a*b-n for a,b,n,x,y in tickets)
    assert all(0<=n<=a*b for a,b,n,x,y in tickets)
    opts=[]
    def orient(t):a,b,n,u,v=t;return sorted({(a,b,n,u,v),(b,a,n,v,u)})
    def qualified(D,S,overlap):
        I=[w for w,s in zip(D,S) if s>=eta]
        if I:return min(K,sum(I))
        return min(D) if len(D)==2 and sum(S)>=eta and overlap else 0
    for C in itertools.product(*(orient(t) for t in tickets)):
        if any(max(a,b)>K for a,b,n,u,v in C):continue
        for direction in ['x','y'] if len(C)==2 else ['single']:
            A=[t[0] for t in C];B=[t[1] for t in C]
            X=[max(0,t[3]) for t in C];Y=[max(0,t[4]) for t in C]
            if direction=='x' and sum(A)-sum(X)>K-eta:continue
            if direction=='y' and sum(B)-sum(Y)>K-eta:continue
            qx=qualified(B,X,direction!='y')
            qy=qualified(A,Y,direction!='x')
            gap=holes(K-qx,K-qy,m)
            opts.append((K*K-intr-gap,direction,qx,qy,gap,A,B))
    return ((max(z[0] for z in opts) if opts else None),opts)

def weak_cert(K,N,ticket):
    a,b,n=ticket
    budget=K*K-N;intr=a*b-n
    R=budget-intr
    return dict(total_budget=budget,first_defect=intr,holes_budget_upper=R,
                partner_min_nominal_side=K-R,
                min_nominal_sum=K-R+min(a,b),
                rejected=R<0 or R<min(a,b))

def grid(x,y,w,h):
    return [(x+i+.5,y+j+.5,0.) for i,j in itertools.product(range(w),range(h))]

def no_cut(rect):
    for axis in (0,1):
        intervals=[(r[axis],r[axis]+r[axis+2]) for r in rect]
        a,b=min(x for x,y in intervals),max(y for x,y in intervals)
        assert not any(a<t<b and not any(l<t<h for l,h in intervals) and any(h<=t for l,h in intervals) and any(l>=t for l,h in intervals)
                       for t in {z for i in intervals for z in i})

def five_grid(t):
    # Five unlike axis-aligned envelopes. This is not a packing made
    # of tilted grain racks: every small tile is a literal upright unit.
    r=[(0,0,t,3*t),(t,0,4*t,t),(2*t,t,3*t,4*t),(0,3*t,2*t,2*t),(t,t,t,2*t)]
    v=np.array(sum([grid(*z) for z in r],[]))
    return r,v,5*t

def squeezed():
    d=2+math.sqrt(.5)
    R=[(0,0,1,4),(1,0,5,2),(1+d,2,3,4),(0,2+d,3,2),(1,2,d,d)]
    v=sum([grid(*z) for z in R[:-1]],[])
    c=(1+d/2,2+d/2,math.pi/4)
    v+=list(itertools.product([1.5,1+d-.5],[2.5,2+d-.5],[0.]))+[c]
    assert len(v)==37
    return R,np.array(v),4+d

def physical(P,L,path):
    path.mkdir(exist_ok=True,parents=True)
    s=1+8.e-6;Q=P.copy();Q[:,:2]=Q[:,:2]*s+2e-6
    capa=L*s+4e-6
    v=validate(path,Q,len(Q),capa)
    f=path/v['file'];return dict(file=v['file'],bound=capa,sha=sha(f),**v20_audit(f,capa))

def private_scalar_ledger():
    assert sha(S13)==SIDES
    base={int(r['n']):F(r['L']) for r in csv.DictReader(open(S13))}
    documented=[(17,16,257),(22,21,443),(18,17,290),(19,18,325),(21,20,401),(22,21,442)]
    rows=[]
    for k in range(15,32):
        best=max(n for n,v in base.items() if v and v<F(k)-F(1,10**6))
        eta=F(1,50)
        options=[]
        for a,b,c in documented:
            if k<max(a,b):continue
            # Shape-generic upper even granting enough squeeze in both directions.
            d=a*b-c;H=holes(k-b,k-a)
            optimistic=k*k-d-H
            assert optimistic==ceiling(k,eta,[(a,b,c,eta,eta)])[0]
            options.append(dict(ticket=[a,b,c],one_ticket_upper=optimistic,
                                above_owned_strict=optimistic-best,
                                weak_plus_one_gate=weak_cert(k,best+1,(a,b,c))))
        rows.append(dict(k=k,owned_strict=best,first_extra=best+1,
                         s13_extra_width=str(base.get(best+1,F(0))), options=options))
    return rows

def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument('folder',type=Path);d=q.parse_args().folder
    assert sha('autoresearch/common/official_v20.ipynb')==V20
    C={}
    for t in (1,2,4):
        R,P,L=five_grid(t);no_cut(R)
        S,T=guillotine([z[2:] for z in R])
        assert S==6*t and len(P)==25*t*t
        name=f'grid_{t}';C[name]=dict(raw_bound=L,slicing=str(S),slicing_front=[list(map(str,w)) for w in T],frames=R,
                                   **physical(P,L,d/'controls'/name))
    R,P,L=squeezed();no_cut(R)
    d0=F(2707106781186547,10**15);d1=F(2707106781186548,10**15)
    assert (d0-2)**2<F(1,2)<(d1-2)**2
    dims=[z[2:] for z in R[:-1]]
    f0,g0=guillotine(dims+[(d0,d0)])
    f1,g1=guillotine(dims+[(d1,d1)])
    assert f0==f1==7
    name='one_squeezed';B=physical(P,L,d/'controls'/name)
    C[name]=dict(raw_bound=L,slicing='7',frames=R,d_bracket=list(map(str,(d0,d1))),**B)
    S={int(t['k']):t for t in private_scalar_ledger()}
    out=dict(v20=V20,scalar_sha=sha(S13),controls=C,ledger=S,
             eta_target='1/50',
             source='https://github.com/TheSnakeFang/squarepack-certs/blob/6e26525/note/fang-2026-n2-n-1.md#4-further-rectangles')
    assert S[23]['owned_strict']==510 and S[30]['owned_strict']==877
    print({k:S[k] for k in (23,30)},flush=True)
    print('positive geometry (guarded v20)',[(k,v['n'],v['side'],v['slicing']) for k,v in C.items()],flush=True)
    (d/'proof.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':main()
