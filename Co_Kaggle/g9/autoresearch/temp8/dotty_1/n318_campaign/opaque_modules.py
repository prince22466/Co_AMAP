"""Upper certificate for arbitrary packing of opaque, owned square modules.

Pick integerized widths a_i rounded down and integerized profits
b_i rounded up from sqrt(n_i). Any one-dimensional chain of box modules
fits in the discrete capacity and has profit <= B by unbounded knapsack.
In each axis order the pairwise disjoint original intervals; the directed
precedence graph is acyclic and every chain was width-feasible. Assign each
interval a new start equal to maximum preceding chain profit and width b_i.
All original disjointness relationships are preserved. Apply independently to
both axes: any legal original packing of opaque modules yields disjoint boxes
of area b_i^2 in B^2. Therefore total unit count <= floor((B / scale)^2).
Modules are allowed any translations and quarter turns, no arbitrary-angle
outer boxes, cross-module interleaving, or material beyond this owned bank.
Modules with n<=floor(side)^2 can be replaced inside the same box by
as many upright unit squares without making the packing any harder.
"""
from argparse import ArgumentParser
import csv, hashlib, json, math
from decimal import Decimal
from pathlib import Path
import numpy as np

PIN='82b14f99d588757569c19df1f50dab70fbea953817cec546c862c59aeefcaac8'
UNIT=10**7

def bounds(modules,w,scale,strict):
    C=capacity(w,scale,strict)
    a=np.array([int(s*scale) for n,s in modules],dtype='int64')
    n=np.array([n for n,s in modules],dtype='int64')
    b=np.array([math.isqrt(int(k)*UNIT**2-1)+1 for k in n],dtype='int64')
    # Unbounded integer knapsack. Within each residue mod width, use the
    # cumulative maximum of the old DP minus the value of the residue index.
    D=np.zeros(C+1,dtype='int64')
    path=[D.copy()]
    for size,profit in zip(a,b):
        if size>C: raise AssertionError('prefilter')
        full,tail=divmod(C+1,size)
        j=np.arange(full+bool(tail),dtype='int64')[:,None]*profit
        P=np.full((len(j),size),-10**13,dtype='int64')
        P.ravel()[:C+1]=D
        D=(np.maximum.accumulate(P-j,axis=0)+j).ravel()[:C+1].copy()
        path.append(D)
    high=int(D[C])
    used=[]
    k=C
    for i in reversed(range(len(n))):
        q=0
        while k>=a[i] and path[i+1][k]==b[i]+path[i+1][k-a[i]]:
            q+=1; k-=a[i]
        if q:used.append(dict(n=int(n[i]),copies=q,side=str(modules[i][1])))
        assert path[i+1][k]==path[i][k]
    assert sum((math.isqrt(p['n']*UNIT**2-1)+1)*p['copies'] for p in used)==high
    assert sum(int(Decimal(p['side'])*scale)*p['copies'] for p in used)<=C
    return dict(width=str(w),strict_width=strict,discretization=scale,modules=len(n),capacity=C,chain_profit_upper=high,
                count_upper=high**2//UNIT**2,maximizing_relaxed_chain=used,
                certificate='two-axis precedence graph re-embedding')

def capacity(w,scale,strict):
    k=w*scale
    return math.ceil(k)-1 if strict else int(k)

def naive(modules,w,scale,strict):
    C=capacity(w,scale,strict)
    D=[0]*(C+1)
    pairs=[(int(s*scale),math.isqrt(n*UNIT**2-1)+1) for n,s in modules]
    for k in range(1,C+1):
        D[k]=max((p+D[k-a] for a,p in pairs if a<=k),default=0)
    return D[-1]

def main():
    parser=ArgumentParser(description=__doc__);parser.add_argument('sides',type=Path);z=parser.parse_args()
    assert hashlib.sha256(z.sides.read_bytes()).hexdigest()==PIN
    with z.sides.open(newline='') as fh:
        M=[(int(row['n']),Decimal(row['L'])) for row in csv.DictReader(fh)]
    out=[]
    for w,strict in ((Decimal('18'),True),(Decimal('17.9844'),False)):
        modules=[(1,Decimal(1))]+[(n,s) for n,s in M if 1<s and (s<w if strict else s<=w) and n>int(s)**2]
        for scale in (10**2,10**3,10**4):
            q=bounds(modules,w,scale,strict)
            if scale<=1000:
                assert q['chain_profit_upper']==naive(modules,w,scale,strict)
                q['reference_recurrence_match']=True
            out.append(q)
    print(json.dumps(dict(baseline_side_receipt_sha256=PIN,results=out),indent=2))
if __name__=='__main__':main()
