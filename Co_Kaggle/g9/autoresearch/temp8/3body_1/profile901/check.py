"""Static combination of archived support inequalities; no LP or pose input."""
from collections import defaultdict
from fractions import Fraction as F
import hashlib, itertools, json
from pathlib import Path

assert __debug__
data = Path('edges.json').read_bytes()
assert hashlib.sha256(data).hexdigest() == '5027082b4a1f8bf529e96faffd7dd55d43acdefe3b8eb0c7124458b1a80d5430'
bank = json.loads(data, parse_float=F)
D = F(87518088190033857185567920154848056, 10**27)
P,Q,E,R = F('.0040001'),F('.0020001'),F('.0000001'),F('.125')
def neg(u):return tuple(-x for x in u)
def row(e,z,b):return {e['tiles'][0]:z,e['tiles'][1]:neg(z)},b
def combine(rows,weights):
    co=defaultdict(lambda:[0,0]);rhs=F(0)
    for (a,b),w in zip(rows,weights):
        for k,z in a.items():
            for j in (0,1):co[k][j]+=w*z[j]
        rhs+=w*b
    return sum(abs(x) for z in co.values() for x in z),rhs

def dirs(e,i):
    a,b=tuple(e['old']),tuple(e['new'])
    return [neg(a),b] if i==e['tiles'][0] else [a,neg(b)]
def cone(v):
    # There is an open semicircle iff one of the vectors starts a
    # closed-at-start/open-at-end counterclockwise pi arc containing all.
    return any(all(a*y-b*x>0 or (a*y==b*x and a*x+b*y>0)
                   for x,y in v)for a,b in v)

def profile(edges,shared):
    rows=[];upper=[]
    for e in edges:
        u,v=e['old'],e['new']
        assert e['opt']==1
        g,h=e['gap0'],e['gap1']
        rows += [row(e,v,-h-Q),row(e,neg(u),g-P)]
        turn = v==[-u[1],u[0]] or v==[u[1],-u[0]]
        upper.append([row(e,neg(u),P-g),
                      row(e,[y-x for x,y in zip(u,v)],h-g+(E if turn else P))])
    # Equal-weight subsets, not optimized combinations.
    travel=F(0)
    for mask in itertools.product((0,1),repeat=4):
        norm,rhs=combine(rows,mask)
        if norm:travel=max(travel,rhs/norm)
        else:assert rhs<=0
    ratios=[]
    for pair in itertools.product(*upper):
        norm,b=combine(pair,[e['root_load'] for e in edges])
        ratios.append((R*norm+b)/D)
    common=set(edges[0]['tiles']) & set(edges[1]['tiles'])
    if shared is None:
        assert not common
        helps=all(cone(dirs(e,e['tiles'][0])) for e in edges)
    else:
        assert common=={shared}
        helps=cone(sum((dirs(e,shared) for e in edges),[]))
    return {'ids':[e['id']for e in edges], 'travel_lower':round(float(travel),9),
            'root_ratio_upper':round(float(min(ratios)),9),
            'travel_fails':travel>R,'root_fails':min(ratios)<1,'translation_cone':helps}

pairs=[]
for item in bank:
    i=item['shared_tile']
    pairs.append(dict(tile=i,distance=float(item['matching_distance']),
                      shared=profile(item['treatment'],i),matched=profile(item['control'],None)))
assert len(pairs)==10
for arm in ('shared','matched'):
    assert [r['tile']for r in pairs if r[arm]['travel_fails'] or r[arm]['root_fails']]==[11,283,802]
    assert all(r[arm]['translation_cone']==(arm=='matched') for r in pairs)
print(json.dumps(pairs,indent=2))
