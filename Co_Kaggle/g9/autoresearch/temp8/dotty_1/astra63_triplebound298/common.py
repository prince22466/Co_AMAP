import sys
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/"astra63_recoverbound298"))
from checkpairs import *
def authorities():
 S=[set(p['roles'])for p in proof['packets']]
 for i,stage in enumerate(extra['stages']):
    for p in stage:
        S.append(test_block(i,p)[0])
 return S
def survive(S):
 surviving=[]
 for i in range(299):
    sub=[p for p in S if i not in p]
    for j in range(i+1,299):
        u=set.intersection(*(p for p in sub if j not in p))
        surviving.extend((i,j,k)for k in u if k>j)
 return sorted(surviving)
def features(S):
 return [tuple(int(i in p)for p in S)for i in range(299)]
def batches():
 S=authorities();T=survive(S)
 A=[tuple(sorted(set(t)-{127}))for t in T if 127 in t]
 B=[tuple(sorted((i,x,y)))for i in [127,126]for x,y in A]
 return B

def selected():
    S=authorities();F=features(S)
    same=[i for i in range(299)if F[i]==F[127] and i!=127]
    assert len(same)==14
    def dst(i):return sum((Q[i][k]-Q[127][k]).l**2 for k in (0,1))
    assert min(same,key=dst)==126
    T=survive(S)
    B=batches()
    assert len(B)==len(set(B))==30 and set(B)<=set(T)
    return B,T

