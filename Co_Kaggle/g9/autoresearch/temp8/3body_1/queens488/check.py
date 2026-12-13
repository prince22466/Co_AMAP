"""One fixed analytic 4-queens chart; exact rational SAT and line sections."""
from fractions import Fraction as F
from itertools import combinations
import json

h=F(4,7)
L,W=7+h,22+h
sites=[(0,5),(5,15),(10,0),(15,10)]
# Same analytical tooth generator as cross123; no layout is read.
uv=[(F(33,10)-F(4,21),F(123,70)),
    (F(33,10),F(53,70)), (F(43,10)-F(4,21),F(137,70)),
    (F(43,10),F(67,70)), (F(43,10),-F(3,70)),
    (F(53,10)-F(4,21),F(79,35)), (F(53,10),F(44,35)),
    (F(33,10),-F(17,70))]
P=[(L-(4*u-3*v)/5,(3*u+4*v)/5) for u,v in uv]
Q=[(x+i,y+j) for i,j in sites for x,y in P+[(L-a,L-b) for a,b in P]]
assert len(Q)==64
for x,y in Q:
    assert min(x,y,W-x,W-y)>=F(7,10)
for (x,y),(X,Y) in combinations(Q,2):
    a,b=x-X,y-Y
    assert max(abs(3*b-4*a),abs(3*a+4*b))>=5

report=[]
p=F(3,5)
assert h<p<1
for k in range(22):
    x=k+p
    obs=[]
    for X,Y in Q:
        z=x-X
        lo=Y+max((4*z-F(5,2))/3,(-F(5,2)-3*z)/4)
        hi=Y+min((4*z+F(5,2))/3,(F(5,2)-3*z)/4)
        if lo<hi: obs.append((lo,hi))
    I=[]
    for a,b in sorted(obs):
        if not I or I[-1][1]<a: I.append([a,b])
        else: I[-1][1]=max(I[-1][1],b)
    gaps=[r-l for l,r in zip([F(0)]+[b for a,b in I],[a for a,b in I]+[W])]
    assert all(g>=0 for g in gaps)
    floors=[g//1 for g in gaps]
    report.append(dict(x=str(x),sections=[list(map(str,t)) for t in I],
                       gaps=list(map(str,gaps)),floors=floors,cap=sum(floors)))
caps=[line['cap'] for line in report]
assert caps==[22,20,18,19,18,20,19,18,19,18,20,20,18,19,18,20,19,18,19,18,20,22]
assert all(report[k]['gaps'][1]=='39/4' for k in (6,16))
assert sum(caps)==422
print(json.dumps(dict(width=str(W),tilted=64,walls=256,pairs=2016,
                      lines=report,upright_upper=sum(caps),total_upper=64+sum(caps)),
                 sort_keys=True,indent=2))
