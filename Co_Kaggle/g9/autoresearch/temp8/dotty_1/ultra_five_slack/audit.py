"""Independent exact slicing, module support, and pinned score-ledger checks."""
import argparse,csv,hashlib,itertools,json,math
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
import mpmath as mp
from ..ultra_58_crossweave.receipt import audit as v20_audit
I=mp.iv;I.dps=42
mp.mp.dps=50
def J(x):
    y=F(str(x));return I.mpf(y.numerator)/y.denominator
def lo(x):return mp.mp.make_mpf(x._mpi_[0])
def hi(x):return mp.mp.make_mpf(x._mpi_[1])
def sha(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()

def exact_guillotine(rect):
    @lru_cache(None)
    def legal(ids):
        if len(ids)==1:
            w,h=rect[ids[0]]
            return {(w,h),(h,w)}
        res=set()
        for k in range(1,len(ids)):
            for others in itertools.combinations(ids[1:],k-1):
                u=(ids[0],)+others;v=tuple(i for i in ids if i not in u)
                for (a,b),(c,d) in itertools.product(legal(u),legal(v)):
                    res.add((a+c,max(b,d)));res.add((max(a,c),b+d))
        return res
    finals=legal(tuple(range(len(rect))))
    return min(max(w,h) for w,h in finals),len(finals)

def squeeze_frames(d):
    return [(0,0,1,4),(1,0,5,2),(1+d,2,3,4),(0,2+d,3,2),(1,2,d,d)]

def frames_ok(R,S,L,U):
    # Every pair has the same separative physical axis/order at both exact
    # endpoints of an irrational bracket, so it holds throughout the bracket.
    assert len(R)==len(S)==5
    def sep(R,i,j):
        return {(a,s) for a in range(2) for s in (-1,1) if
                (R[i][a]+R[i][a+2]<=R[j][a] if s<0 else R[j][a]+R[j][a+2]<=R[i][a])}
    for i,j in itertools.combinations(range(5),2):assert sep(R,i,j)&sep(S,i,j)
    for x,k in ((R,L),(S,U)):
        assert all(t[0]>=0 and t[1]>=0 and t[0]+t[2]<=k and t[1]+t[3]<=k for t in x)
    for a in range(2):
        def overlap(R,i,j):
            x,y=R[i][a],R[j][a]
            return max(x,y)<min(x+R[i][a+2],y+R[j][a+2])
        X={0}
        while True:
            Z=X|{j for i in X for j in range(5) if overlap(R,i,j) and overlap(S,i,j)}
            if Z==X:break
            X=Z
        assert X==set(range(5)) # no straight first cut can split the five envelopes

def verify_members(path,R,expected):
    A=J('1.000008');B=J('.000002')
    U=[(x*A+B,y*A+B,(x+w)*A+B,(y+h)*A+B) for x,y,w,h in R]
    counts=[0]*5;guard=mp.inf
    for z in csv.DictReader(open(path)):
        x,y,a=[J(z[k]) for k in ('x','y','angle')]
        h=(abs(I.cos(a))+abs(I.sin(a)))/2
        V=[min(lo(x-h-l),lo(y-h-b),lo(r-x-h),lo(t-y-h)) for l,b,r,t in U]
        q=[i for i,s in enumerate(V) if s>=mp.mpf('.00000398')]
        assert len(q)==1,(z,V)
        counts[q[0]]+=1;guard=min(guard,V[q[0]])
    assert counts==expected
    return dict(counts=counts,least_transport_clearance=mp.nstr(guard,20))

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('folder',type=Path);d=parser.parse_args().folder
    p=d/'proof.json';Z=json.loads(p.read_bytes())
    nb=Path('autoresearch/common/official_v20.ipynb');sd=Path(__file__).parent.parent / 'ultra_coincidence' / 's13_details.csv'
    assert Z['scalar_sha']==sha(sd)=='82b14f99d588757569c19df1f50dab70fbea953817cec546c862c59aeefcaac8'
    assert Z['v20']==sha(nb)=='62a7f4f2d525a07643bfbee5dea1413e5829172b624046086824140e4b398703'
    sides={int(r['n']):F(r['L']) for r in csv.DictReader(open(sd))}
    T={}
    for name,q in Z['controls'].items():
        f=d/'controls'/name/q['file'];assert sha(f)==q['sha']
        A=v20_audit(f,q['bound']);assert json.loads(json.dumps(A['routes']))==q['routes']
        if name.startswith('grid_'):
            t=int(name.split('_')[1]);rect=q['frames'];side=5*t
            frames_ok(rect,rect,side,side)
            s,c=exact_guillotine([b[2:] for b in rect]);assert s==6*t==F(q['slicing'])
            R=[tuple(J(z) for z in r) for r in rect]
            dig=verify_members(f,R,[3*t*t,4*t*t,12*t*t,4*t*t,2*t*t])
            match=dict(slicing=str(s),layout_choices=c)
        else:
            p0,p1=map(F,q['d_bracket']);assert (p0-2)**2<F(1,2)<(p1-2)**2
            R0=squeeze_frames(p0);R1=squeeze_frames(p1);frames_ok(R0,R1,4+p0,4+p1)
            M=[exact_guillotine([t[2:] for t in R]) for R in (R0,R1)]
            assert M[0][0]==M[1][0]==F(q['slicing'])==7
            R=[tuple(x if hasattr(x,'_mpi_') else J(x) for x in a) for a in squeeze_frames(J(2)+I.sqrt(J('1/2')))]
            dig=verify_members(f,R,[4,10,12,6,5])
            match=dict(slicing='7',layout_choices=M[0][1],s13_same_count_width=str(float(sides[37])))
        T[name]=dict(**dig,**match,v20_side=A['side'],file_sha=sha(f))
    gaps=[]
    for key,S in Z['ledger'].items():
        k=int(key)
        t=max(n for n,v in sides.items() if v and v<F(k)-F(1,10**6))
        assert t==S['owned_strict'] and S['first_extra']==t+1
        for P in S['options']:
            a,b,n=P['ticket'];res=k*k-(max(k-a,k-b,2*k-a-b-6))-(a*b-n)
            assert res==P['one_ticket_upper'] and res<=t
            R=k*k-t-1-(a*b-n)
            assert R==P['weak_plus_one_gate']['holes_budget_upper'] and R<min(a,b)
            gaps.append((k,a,b,res-t))
    O=dict(proof_sha=sha(p),v20=Z['v20'],scalar_sha=sha(sd),controls=T,one_module_denials=len(gaps),
           weak_plus_one_denials=len(gaps))
    (d/'audit.json').write_text(json.dumps(O,indent=2)+'\n')
    print(O,flush=True)

if __name__=='__main__':main()
