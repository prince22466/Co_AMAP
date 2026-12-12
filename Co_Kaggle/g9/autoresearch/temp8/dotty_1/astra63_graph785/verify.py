"""Integer proof replay. No scientific packages or numerical solver required."""
import math,sys,hashlib,time,csv,json
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
from itertools import combinations
BS=next(p for p in (Path('submission_13.csv'), Path('submissions/submission_13.csv')) if p.is_file())
SOURCE='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616'
assert hashlib.sha256(BS.read_bytes()).hexdigest()==SOURCE
raw=[]
for r in csv.DictReader(BS.open()):
    if r['n']=='785':
        assert int(r['square_id'])==len(raw)
        raw.append(tuple(r[k]for k in ('x','y','angle')))
    if len(raw)==785:break

assert len(raw)==785
S=10**12
D=F("28.509161605565245")
W=int(F("27.5091626")*S)
ERR=10000  # 1e-8 extra outward margin (in addition to stated guards)
def cs(angle):
    # Taylor rational trig, exact input, degree 16, remaining term <1e-18.
    x=F(angle);assert abs(x)<F(1,2)
    assert F(1,2)**17/math.factorial(17)<F(1,10**18)
    a=F(1);c=F(0);s=F(0)
    for k in range(17):
        b=a*(-1)**(k//2)
        if k%2:s+=b
        else:c+=b
        a*=x/(k+1)
    return round(c*S),round(s*S)
U=[cs(a[2])for a in raw]
C=[tuple(round(F(a)*S) for a in row[:2])for row in raw]
H=[(abs(c)+abs(s))//2 for c,s in U]
O=[min(x[j]-h for x,h in zip(C,H))for j in (0,1)]
M=[max(x[j]+h for x,h in zip(C,H))for j in (0,1)]
assert all(abs((b-a)-S*D)<10 for a,b in zip(O,M))
V=[(x-O[0]-(r%2)*S,y-O[1]-(r//2)*S) for x,y in C for r in range(4)]
assert all(max(abs(x),abs(y))<30*S for x,y in V)
def overrun(l,free):
    x,y=V[l]; h=S//2 if free else H[l//4]
    return h-min(x,y,W-x,W-y)
def depth(i,j):
    x,y=V[i];z,w=V[j];dx=z-x;dy=w-y
    a,b=U[i//4];c,d=U[j//4]
    P=max(abs(a*dx+b*dy),abs(a*dy-b*dx),abs(c*dx+d*dy),abs(c*dy-d*dx))
    return (S*S+abs(a*c+b*d)+abs(a*d-b*c))//2-P
def audit(out,name,wall,sat,den=1):
    free=sat==None;data=(out/(name+'.txt')).read_text().splitlines();seen=Counter()
    counts=Counter();dups=0;mx=0;least=2*S*S;twice=0
    for line in data:
        w,*grp=map(int,line.split())
        assert 0<w<=den and len(set(grp))==len(grp) and all(0<=i<len(V)for i in grp)
        assert len(grp)in (3,4)
        counts[f'{w}/{den} x {len(grp)}']+=1
        for i in grp:seen[i]+=w
        for i,j in combinations(grp,2):
            if i//4==j//4:dups+=1;continue
            u,v=V[i];x,y=V[j];dis=(u-x)**2+(v-y)**2
            mx=max(mx,dis);lo=depth(i,j);least=min(least,lo)
            if free:assert dis<(S-2*wall-ERR)**2
            else:assert lo>S*(sat+ERR)
        twice+=w
    omitted=[l for l in range(len(V)) if not seen[l]]
    first=min(overrun(l,free)for l in omitted)
    assert first>wall+ERR
    assert min(seen.values())>=den and twice//den==729
    if den==1:assert len(seen)==2916 and max(seen.values())==1 and dups==0
    return dict(name=name,guard_wall=wall/S,guard_sat=sat/S if not free else None,
       covered=len(seen),not_covered=len(omitted),first_omitted_overrun=first/S,
       rows=dict(counts),duplicate_label_pairs=dups,min_nominal_penetration=least/(S*S),
       max_nominal_pair_distance=math.sqrt(mx)/S,integer_weight_sum=twice,denominator=den,
       cap=twice//den,sha256=hashlib.sha256((out/(name+'.txt')).read_bytes()).hexdigest())
def verify(out,write=False):
    a=[audit(out,'partition',180000000000,180000000000),
       audit(out,'half',180000000000,250000000000,2),
       audit(out,'disk',1500000000,None)]
    ans=dict(source=SOURCE,corner=[v/S for v in O],audits=a)
    f=out/'proof.json';s=json.dumps(ans,indent=2,sort_keys=True)+'\n'
    if write:f.write_text(s)
    else:assert f.read_text()==s
    print(s)
if __name__=='__main__':verify(Path(sys.argv[1]))

