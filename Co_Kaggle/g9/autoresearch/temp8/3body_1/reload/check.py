"""Finite two-bearing fixture. No input other than FROZEN.md; no optimizer."""
from functools import total_ordering
from hashlib import sha256
from itertools import combinations
from math import comb
from pathlib import Path
import json, sys, time

PIN="484d63bf51e7cbcafda81348c6053dfa3db235bbac4f4e8f0f0ee74fcbb850d5"
DATA={
    "cal":("UDDU DUUD", (0,2)),
    "A":("UDDU DUUD DUDU UUDD",(0,4,2,6)),
    "B":("UUDD UUUU UDUU UUUU",(0,0,2,4)),
    "C":("UUUU UUUU UUUU UUUU",(0,2,0,2)),
    "D":("DDDD DDUD UUUU DUUU",(0,10,4,12)),
}
BAYS=((0,0),(0,1),(1,1),(1,2),(2,2))
ARMS=('mixed','single','random','oracle')

@total_ordering
class Q:
    """(a+b sqrt(2))/8 with integer coordinates; exact order."""
    __slots__=('a','b')
    def __init__(self,a,b=0): self.a,self.b=a,b
    def __add__(self,p): return Q(self.a+p.a,self.b+p.b)
    def __sub__(self,p): return Q(self.a-p.a,self.b-p.b)
    def __eq__(self,p): return self.a==p.a and self.b==p.b
    def __lt__(self,p):
        a,b=self.a-p.a,self.b-p.b
        if b==0: return a<0
        if b>0: return a<0 and a*a>2*b*b
        return a<0 or a*a<2*b*b
    def __abs__(self):return self if self>=ZERO else Q(-self.a,-self.b)
    def store(self):return [self.a,self.b]

ZERO=Q(0)
HALF=Q(4)
UNIT=Q(8)
R={'U':HALF,'D':Q(0,4)}
WIDTH={'U':UNIT,'D':Q(0,8)}
W=Q(80,16)
RES=W-Q(10)
CENTER=Q(36)
LINE=(Q(6),Q(20))
NAMES=('H0','H1','V0','V1','Rx','Ry')
def cap(j):return Q(16-8*j,8*j)
assert WIDTH['D']<=cap(0)<cap(1)<cap(2)<Q(24)

def load(k,slack,word,mask):
    ends=[W-Q(a) for a in slack]+[RES,RES]
    for i in mask:
        ends[i//4]=ends[i//4]-WIDTH[word[i]]
    return ends

def choose(name,k,slack,word,arm):
    """No bay parameters are inputs to these three selectors."""
    ids=range(4*k)
    if arm=='random':
        take=sorted(ids,key=lambda i:sha256(f'reload1/{name}/{i}'.encode()).digest())[:k]
        return take,[]
    picked,trace=[],[]
    family=lambda i:i//(2*k)
    names=(NAMES if k==4 else ('H0','V0','Rx','Ry'))
    for step in range(k):
        ends=load(k,slack,word,picked)
        L=max(ends)
        active=[names[j] for j,x in enumerate(ends) if x==L]
        pool=[i for i in ids if i not in picked]
        used={family(i) for i in picked}
        if arm=='single' and picked:
            pool=[i for i in pool if family(i) in used]
        elif arm=='mixed' and step==k-1 and len(used)==1:
            pool=[i for i in pool if family(i) not in used]
        # All positive weights have denominator len(active), common in this step.
        key=lambda i:(WIDTH[word[i]] if ends[i//4]==L else ZERO,
                      ends[i//4],WIDTH[word[i]],-i)
        x=max(pool,key=key)
        picked.append(x)
        trace.append(dict(load=L.store(),equal_dual=active,eligible_positive=ends[x//4]==L))
    assert len({family(i) for i in picked})==(1 if arm=='single' else 2)
    return picked,trace

def seat(mask,word,levels):
    m=tuple(sorted(mask))
    for pair in combinations(m,2):
        groups=(pair,) if len(m)==2 else (pair,tuple(i for i in m if i not in pair))
        if all(sum((WIDTH[word[i]] for i in q),ZERO)<=cap(j) for q,j in zip(groups,levels)):
            return groups
    return None

def oracle(k,slack,word):
    # Evaluate all masks once per geometry; same mask set in each bay condition.
    byD=[None]*(k+1)
    count=0
    for m in combinations(range(4*k),k):
        count+=1
        L=max(load(k,slack,word,m))
        d=sum(word[i]=='D' for i in m)
        if byD[d] is None or (L,m)<byD[d]:byD[d]=(L,m)
    assert count==comb(4*k,k)
    return byD,count

def physical(k,slack,word,levels,mask,seated):
    """Build the endpoints and audit true support on an independent SAT basis."""
    positions={}
    def add(id,x,y,kind='U'):
        assert id not in positions
        positions[id]=(x,y,kind)
    add('origin',HALF,HALF)
    add('Rx',RES-HALF,CENTER)
    add('Ry',CENTER,RES-HALF)
    for r in range(k):
        start=W-Q(slack[r])-sum((WIDTH[w] for w in word[4*r:4*r+4]),ZERO)
        transverse=LINE[r%(k//2)]
        def in_train(i,pos,kind):
            if r<k//2: add(i,pos,transverse,kind)
            else: add(i,transverse,pos,kind)
        in_train('post'+str(r),start-HALF,'U')
        z=start
        for i in range(4*r,4*r+4):
            if i in mask:continue
            w=word[i]
            in_train(i,z+R[w],w)
            z=z+WIDTH[w]
    for b,j in enumerate(levels):
        y=Q(36+14*b)
        add('L'+str(b),CENTER-HALF,y)
        add('R'+str(b),CENTER+cap(j)+HALF,y)
        if seated is not None:
            z=CENTER
            for i in seated[b]:
                w=word[i]
                add(i,z+R[w],y,w)
                z=z+WIDTH[w]
            assert z<=CENTER+cap(j)
    expected=set(range(4*k))-(set(mask) if seated is None else set())
    assert {i for i in positions if isinstance(i,int)}==expected
    assert all(positions[i][2]==word[i] for i in expected)
    assert len(positions)==len(expected)+3+k+2*len(levels)
    L=max(load(k,slack,word,mask))
    walls=[]
    for x,y,w in positions.values():
        half=R[w]
        walls.extend([x-half,y-half,L-x-half,L-y-half])
    assert min(walls)>=ZERO and min(min(L-x-R[w],L-y-R[w]) for x,y,w in positions.values())==ZERO
    touches=0
    for (x,y,w),(u,v,z) in combinations(positions.values(),2):
        dx,dy=x-u,y-v
        # Projection axes (1,0),(0,1) for U; (1,1),(1,-1) for D.
        # D radius sqrt(2)/2 on all four, U radius 1/2 or 1.
        gaps=[]
        if 'U' in (w,z): gaps.append(max(abs(dx),abs(dy))-R[w]-R[z])
        if 'D' in (w,z):
            gaps.append(max(abs(dx+dy),abs(dx-dy))-(UNIT if w=='U' else R[w])-(UNIT if z=='U' else R[z]))
        g=max(gaps)
        assert g>=ZERO
        touches+=g==ZERO
    return [len(positions),comb(len(positions),2),touches,len(walls),walls.count(ZERO)]

def family(name):
    words,slack=DATA[name]
    word=words.replace(' ','')
    k=len(slack)
    selections={arm:choose(name,k,slack,word,arm) for arm in ARMS[:-1]}
    best,count=oracle(k,slack,word)
    cases=[]
    for levels in (((0,),(1,),(2,)) if k==2 else BAYS):
        original=physical(k,slack,word,levels,[],None)
        Lstar,ideal=min(v for v in best[:sum(levels)+1] if v is not None)
        data={}
        for arm in ARMS:
            mask=ideal if arm=='oracle' else selections[arm][0]
            L=max(load(k,slack,word,mask))
            d=sum(word[i]=='D' for i in mask)
            before=physical(k,slack,word,levels,mask,None)
            allocation=seat(mask,word,levels)
            ok=allocation is not None
            assert ok==(d<=sum(levels))
            after=physical(k,slack,word,levels,mask,allocation) if ok else None
            assert not ok or after[0]==original[0]
            if arm=='oracle':assert ok and L==Lstar
            data[arm]=dict(mask=mask,diamonds=d,delete=L.store(),deletion_gain=(W-L).store(),
                           reinsert=ok,bay_ids=allocation,real_gain=((W-L) if ok else ZERO).store(),
                           deleted_audit=before,returned_audit=after)
        cases.append(dict(levels=levels,source_audit=original,arms=data))
    return dict(words=words,slack_eighths=slack,enumerated=count,
                policy_trace=selections,cases=cases)

def totals(held):
    out={}
    for arm in ARMS:
        data=[v['arms'][arm] for group in held.values() for v in group['cases']]
        assert len(data)==20
        predicted=[r for r in data if Q(*r['deletion_gain'])>ZERO]
        out[arm]=dict(positive_deletions=len(predicted),reinsertions=sum(r['reinsert'] for r in data),
            false_positive=sum(not r['reinsert'] for r in predicted),
            positive_returns=sum(r['reinsert'] for r in predicted),
            delete_total=sum((Q(*r['deletion_gain'])for r in data),ZERO).store(),
            realized_total=sum((Q(*r['real_gain'])for r in data),ZERO).store())
    return out

if __name__=='__main__':
    assert sha256(Path(__file__).with_name('FROZEN.md').read_bytes()).hexdigest()==PIN
    cal=family('cal')
    assert [c['arms']['mixed']['reinsert'] for c in cal['cases']]==[False,False,True]
    assert all(c['arms']['mixed']['diamonds']==2 and Q(*c['arms']['mixed']['deletion_gain'])>ZERO for c in cal['cases'])
    held={s:family(s) for s in 'ABCD'}
    score=totals(held)
    sufficient=(score['mixed']['false_positive']==0 and
                all(Q(*score['mixed']['realized_total'])>Q(*score[b]['realized_total']) for b in ['single','random']))
    print(json.dumps(dict(precommit=PIN,calibration=cal,held=held,totals=score,sufficient=sufficient),
                     sort_keys=True,separators=(',',':')))
    print('process_cpu_s',time.process_time(),file=sys.stderr)
