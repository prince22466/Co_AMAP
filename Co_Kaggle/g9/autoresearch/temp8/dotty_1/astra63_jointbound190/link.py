from system190 import *
import subprocess,os,resource,time
from pathlib import Path
src=Path(__file__).resolve().parent
def idx(x,y):return 139*(x+69)+y+69
def image(z,k):
    x,y=z
    if k&1:x=-x
    if k&2:y=-y
    return (y,x) if k&4 else (x,y)
def pairs(s):return ' '.join(map(str,s))
def prep(M,U,E,tab,scale=True,closing=()):
    L=[pairs(G[0].ravel())]
    B=[]
    for j in range(9,142):
        Z=E[j]
        W={int(i):int(v)for i,v in tab[str(j)].items()}
        diff=843598253-sum(int(G[0][x+69,y+69])for x,y in Z)
        lift=sum(W.values())
        assert lift>=diff
        for k in range(8):
            S=sorted(image(z,k)for z in Z)
            B.append(S)
            L.append(pairs([len(Z),len(W)]+[idx(x,y)for x,y in S]))
            for i,v in W.items():
                assert 0<=i<139*139 and i%2==0
                x,y=image((i//139-69,i%139-69),k)
                L.append(f'{idx(x,y)} {v*(diff+len(W))//lift if scale and lift>=diff+len(W) else v}')
    if closing:
        assert len(closing)==17
    L.append(str(len(closing)))
    for C,Y in closing:
        L.append(pairs([len(C),len(Y)]+list(C)))
        for key,val in Y.items():
            n=int(key);assert 0<=n<139*139 and n%2==0 and type(val)is int
            L.append(f'{n} {val}')
    for C in (M,U):
        L.append(str(len(C)))
        for Z in C:
            h=10000 if C is M else (63*49 if len(Z)==49 else 3275 if max(x for x,y in Z)==9 else 3157)
            L.append(pairs([len(Z),h]+[a for z in Z for a in z]))
    for Z in seeds():L.append(pairs(idx(x,y)for x,y in Z))
    return ('\n'.join(L)+'\n').encode(),B

