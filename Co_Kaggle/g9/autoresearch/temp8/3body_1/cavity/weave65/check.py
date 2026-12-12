"""Recompute the finite n65 gate from the declaration and integer witnesses.
Reads no incumbent, other packing, generated mask coordinates or solver output
besides proofs.json and the two literal control CSVs. No LP solver required.
"""
import csv
import hashlib
import io
import json
import math
import sys
from collections import Counter
from decimal import Decimal
from itertools import combinations
from pathlib import Path

import mpmath as mp
import pandas as pd
from autoresearch.common.metric_v20 import evaluate_single_puzzle

iv=mp.iv
iv.dps=50
N=65
D=10**8
ROOT=math.isqrt(N*D**2)+1
assert (ROOT-1)**2<N*D**2<ROOT**2
W=(ROOT*905454+99999)//100000
MOVE=(ROOT+1)//2
assert W*100000>=ROOT*905454 and 2*MOVE>=ROOT
assert MOVE<5*D and W<74*D and MOVE+(W-73*D+1)//2<5*D
# Thus all scaled points have |coordinate| <= 32+MOVE/D <37.
# Since both extrema +/-32 exist on either axis and half-width for any
# center is <= (W-9D)/(2D), |free box center| <5.
A=(8,1)
B=(7,-4)


def group():
    """Close each x label under a quarter turn and paired ordinate swap."""
    unseen={a for a in range(65) if (-8*a)%65!=(18*a)%65}
    out=[]
    while unseen:
        b={min(unseen)}
        while True:
            c=b|{(f*x)%65 for x in b for f in (-8,18)}
            if b==c:break
            b=c
        assert b<=unseen
        unseen-=b
        out.append(sorted(x-65 if x>32 else x for x in b))
    assert sorted(map(len,out))==[4]+[8]*6
    return out


def make(m):
    chosen=set(x for j,o in enumerate(group()) if m&(1<<j) for x in o)
    table=[]
    for x in range(-32,33):
        a,b=((x*r)%65 for r in (-8,18))
        bit=x in chosen if a!=b else len(chosen)>26
        y=b if bit else a
        u=B if bit else A
        table.append((x,y if y<=32 else y-65,u))
    assert {(-y,x,u) for x,y,u in table}==set(table)
    assert sorted(y for x,y,u in table)==list(range(-32,33))
    return table


def axes(u):
    return [u,(-u[1],u[0])]


def dot(u,v):
    return u[0]*v[0]+u[1]*v[1]


def verify_gate(record):
    pts=make(record['word'])
    conflict=set()
    deficits=Counter()
    # Row index -> (list of integer coefficients with column labels, RHS*D).
    # Construct the SAT support from the two individual rotated squares,
    # not from a fixed 65/78 threshold lookup.
    constraints=[]
    for i,j in combinations(range(N),2):
        x,y,u=pts[i];a,b,v=pts[j]
        d=x-a,y-b
        normals=axes(u)+axes(v)
        r=max(normals,key=lambda n:abs(dot(n,d)))
        p,q=r if dot(r,d)>0 else (-r[0],-r[1])
        support=sum(abs(dot(r,t)) for t in normals)
        assert support%2==0
        missing=support//2-abs(dot(r,d))
        if missing>0:
            assert u!=v and missing%13==0
            conflict.add((i,j))
            deficits[missing//13]+=1
        constraints.append(([(2*i,p),(2*i+1,q),(2*j,-p),(2*j+1,-q)],support//2*D))
    assert len(constraints)==2080 and len(conflict)==record['conflicts']
    assert [deficits[k] for k in range(1,5)]==record['deficit_counts']
    assert max(deficits)==record['max_penetration_fifths']
    # Each matching pair forces a deletion. Cover deletes enough sites,
    # proving the exact capacity before any shift or bearing change.
    occupied=set()
    for i,j in record['matching']:
        assert tuple(sorted((i,j))) in conflict and not ({i,j}&occupied)
        occupied|={i,j}
    C=set(record['cover'])
    assert C<=set(range(N)) and all(i in C or j in C for i,j in conflict)
    assert len(occupied)==2*len(C) and N-len(C)==record['native_max']
    # Bound rows include the arbitrarily translated side-W square. Outward
    # rounding deliberately relaxes both the translation and the wall tests.
    for i,(x,y,u) in enumerate(pts):
        for k,pos in enumerate((x,y)):
            span=sum(abs(t[k]) for t in axes(u))*D
            wall=(W-span+1)//2
            for sign in (-1,1):
                constraints.append(([(2*i+k,sign)],D*pos*sign-MOVE))
                constraints.append(([(2*i+k,sign),(130+k,-sign)],-wall))
    assert len(constraints)==2600
    z=[0]*132
    total=0
    cert=record['obstruction']
    for ix,w in cert['terms']:
        assert type(w)==int and w>0 and type(ix)==int and 0<=ix<len(constraints)
        row,rhs=constraints[ix]
        total+=w*rhs
        for col,val in row:z[col]+=w*val
    upper=D*(37*sum(map(abs,z[:130]))+5*sum(map(abs,z[130:])))
    assert total-upper==cert['strict_excess']>0
    return tuple((x,y) for x,y,u in pts)


def verify_control(data,mask,control):
    table=make(mask)
    sides={}
    lows={}
    for route in ['raw','round_trip','default']:
        src=data if route=='raw' else pd.read_csv(io.StringIO(data),
            float_precision='round_trip' if route=='round_trip' else None).to_csv(index=False)
        rows=list(csv.DictReader(io.StringIO(src)))
        assert [int(r['square_id']) for r in rows]==list(range(65))
        _,_,side,why=evaluate_single_puzzle(65,rows)
        assert why=='ok'
        sides[route]=side
        expected=(Decimal(73 if not mask else 75)+Decimal('0.0000064'))/Decimal(65).sqrt()
        assert abs(Decimal(side)-expected)<Decimal('1e-13')
        resolved=[]
        for r,(x,y,u) in zip(rows,table):
            a,b,t=(iv.mpf(r[k]) for k in ('x','y','angle'))
            c,s=iv.cos(t),iv.sin(t)
            assert abs(a-iv.mpf(x)*iv.mpf('1.0000001')/iv.sqrt(65))<iv.mpf('1e-14')
            assert abs(b-iv.mpf(y)*iv.mpf('1.0000001')/iv.sqrt(65))<iv.mpf('1e-14')
            assert abs(c-u[0]/iv.sqrt(65))<iv.mpf('1e-14')
            assert abs(s-u[1]/iv.sqrt(65))<iv.mpf('1e-14')
            resolved.append((a,b,((c,s),(-s,c))))
        # It suffices to prove a separating direction per pair. Even if
        # the two decimal angles differ infinitesimally, use actual supports.
        minimum=iv.mpf(10)
        for (x,y,uv),(X,Y,UV) in combinations(resolved,2):
            directions=uv+UV
            best=max((abs(dot(n,(x-X,y-Y)))-
                      sum(abs(dot(n,j)) for j in directions)/2).a for n in uv)
            minimum=min(minimum,best)
        assert minimum>iv.mpf('0.00000009999')
        lows[route]=int((minimum*10**13).a)
    assert sides==control['sides']
    return dict(sides=sides,sha256=hashlib.sha256(data.encode()).hexdigest(),
                min_SAT_lower_times_1e13=lows)


def run(root):
    data=(root/'proofs.json').read_bytes()
    obj=json.loads(data)
    assert obj['blocks']==group() and obj['open_masks']==[]
    assert [x['file'] for x in obj['controls']]==['A.csv','B.csv']
    controls={x['file']:verify_control((root/x['file']).read_text(),m,x)
              for m,x in zip((0,127),obj['controls'])}
    rr=obj['rows']
    assert [r['word'] for r in rr]==list(range(1,127))
    unique={verify_gate(r) for r in rr}
    assert len(unique)==126
    count=Counter(r['native_max'] for r in rr)
    worst=Counter(r['max_penetration_fifths'] for r in rr)
    obs=[r['obstruction'] for r in rr]
    result=dict(sha256=hashlib.sha256(data).hexdigest(),
                controls=controls,words=len(unique),pair_tests=len(rr)*2080,
                max_legal_native=dict(sorted(count.items())),
                highest_count_masks=[r['word'] for r in rr if r['native_max']==max(count)],
                clash_count_range=[min(r['conflicts'] for r in rr),max(r['conflicts'] for r in rr)],
                maximum_penetration_fifths=dict(sorted(worst.items())),
                certified_violations=len(obs),
                witness_terms_range=[min(len(o['terms']) for o in obs),max(len(o['terms']) for o in obs)],
                min_strict_excess=min(o['strict_excess'] for o in obs),
                open_masks=0,nonlinear_runs=0)
    print(json.dumps(result,indent=2))


if __name__=='__main__':run(Path(sys.argv[1]))
