import numpy as np
from pathlib import Path
from math import isqrt
import json
def stamps():
    # strict interior integer labels on the tenth lattice
    axis=[]
    for i in range(-6,7):
        for p in (-1,0,1):
            axis.append([x for x in range(10*i-10,10*i+11)if abs(2*x-20*i-9*p)<10])
    for xs in axis:
        for ys in axis:
            yield [(x,y)for x in xs for y in ys]
    for s in (-1,1):
        tooth=[(x,y)for x in range(-7,8)for y in range(-7,8)
               if max(abs(4*x+3*s*y),abs(4*y-3*s*x))<25]
        for i in range(-31,32):
            for j in range(-31,32):
                yield [(2*i+x,2*j+y)for x,y in tooth]
    def lo(k):
        return isqrt(50*k*k)if k>=0 else -isqrt(50*k*k)-1
    def support(k):
        return range(lo(k-1)+1,-lo(-k-1))
    for i in range(-8,9):
        for j in range(-8,9):
            if (i+j)%2:continue
            yield [((x+y)//2,(x-y)//2)for x in support(i+j)for y in support(i-j)if (x+y)%2==0]
def index(x,y):
    a,b=sorted((abs(x),abs(y)))
    assert b<=70
    return b*(b+1)//2+a
def mult():
    return [1 if x==0 else 4 if not y or x==y else 8 for x in range(71)for y in range(x+1)]
def find():
    from scipy.sparse import csr_matrix
    from scipy.optimize import linprog
    sets=sorted({tuple(sorted(index(x,y)for x,y in cells))for cells in stamps()})
    obj=mult()
    I,J=zip(*((i,j)for i,slot in enumerate(sets)for j in slot))
    mat=csr_matrix((np.ones(len(I),np.int64),(I,J)),shape=(len(sets),len(obj)))
    sol=linprog(obj,-mat,-np.ones(len(sets)),bounds=(0,None),method='highs-ipm',options={'threads':1})
    assert sol.success
    y=np.maximum(0,np.ceil(sol.x*1.e7)).astype(np.int64)
    y=np.ceil(y*1.e7/int((mat@y).min())).astype(np.int64)
    assert (mat@y).min()>=10_000_000
    return y.tolist()
def check(y):
    assert len(y)==len(mult()) and all(type(v)==int and 0<=v<=10_000_000 for v in y)
    total=sum(i*j for i,j in zip(y,mult()))
    masses=[sum(y[index(*p)]for p in slot)for slot in stamps()]
    assert len(masses)==9604 and total<185*min(masses)
    return dict(total=total,count=len(masses),minimum=min(masses),upper=total//min(masses))
if __name__=='__main__':
    import sys
    f=Path(__file__).with_name('finite_weights.json')
    if '--discover'in sys.argv:
        y=find()
        check(y)
        f.write_text(json.dumps(y,separators=(',',':'))+'\n')
    print(check(json.loads(f.read_text())))

