"""The fixed chamber and independent polygon audit (no target layouts)."""
import math
from itertools import combinations
import json

DELTA=.89999
W=5+DELTA
X,Y=W-2,W-3
PAD=1.0000003
TOL=2e-12
BASE=5.933833462676933
def need(test,text):
    if not test: raise ValueError(text)

def initial(key):
    # Units sorted lexicographically by centers; last entry is the small square.
    r=DELTA
    if key=='A':
        z=[(i+.5,j+.5,0.) for i in [0.,1+r] for j in [0.,1+r]]
        z.extend([(2.5+r,.5,0.),(2.5+r,1.5,0.),
                  (1+r/2,1+1.5*r-1/math.sqrt(2),math.pi/4)])
        small=(1+r/2,r/2,0.)
        e=r
    elif key=='B':
        c,s=.8,.6
        theta=math.atan2(s,c)
        z=[(.5,.5,0.),(.5,Y-.5,0.),(X-.5,.5,0.)]
        U,V=.7*r-.1,.7*r-.2
        for u,v in [(U,-V),(1-U,1-V)]:
            for t in (1,-1):
                z.append((X/2+t*(c*u-s*v),Y/2+t*(s*u+c*v),theta))
        e=(1.4-.6*r)/1.12
        small=(X-.7*e,Y/2+1-.5*r-.1*e,theta)
    else:
        raise KeyError(key)
    return [(*p,1.) for p in sorted(z)]+[(*small,e)]

def full(p):
    return [(*q[:3],1.) for q in p]

def assemble(p):
    # x+y=W reflection reverses bearing sign modulo pi/2.
    mate=[(W-y,W-x,-theta,k) for x,y,theta,k in p]
    outer=[(.5+i,W-3+.5+j,0.,1.) for i in range(3) for j in range(3)]
    outer.extend([(W-2+.5+i,.5+j,0.,1.) for i in range(2) for j in range(2)])
    return list(p)+mate+outer

def pad(p):
    return [(PAD*(x-W/2),PAD*(y-W/2),a,s) for x,y,a,s in p]

def corners(q):
    x,y,a,s=q
    z=complex(x,y)
    return [z+complex(u,v)*complex(math.cos(a),math.sin(a))*s*.5
            for u,v in ((-1,-1),(1,-1),(1,1),(-1,1))]

def pair(a,b):
    # All edge directions from the literal polygons; for squares these
    # are also the normal directions. No optimizer constraints used.
    def gap(d):
        d=d/abs(d)
        i=[(v*d.conjugate()).real for v in a]
        j=[(v*d.conjugate()).real for v in b]
        return max(min(i)-max(j),min(j)-max(i))
    return max(gap(p[i+1]-p[i]) for p in (a,b) for i in (0,1))

def audit(p,kind):
    need(kind in ('chamber','composed','padded'),'audit kind')
    need(len(p)==(8 if kind=='chamber' else 29),'unit count')
    poly=[corners(z) for z in p]
    A=[v.real for u in poly for v in u]
    B=[v.imag for u in poly for v in u]
    bounds=((-PAD*W/2,)*2+(PAD*W/2,)*2 if kind=='padded' else
           (0.,0.,X,Y) if kind=='chamber' else (0.,0.,W,W))
    walls=[min(A)-bounds[0],min(B)-bounds[1],bounds[2]-max(A),bounds[3]-max(B)]
    if kind=='chamber': walls.append(W-max(a+b for a,b in zip(A,B)))
    gaps={(i,j):pair(poly[i],poly[j]) for i,j in combinations(range(len(p)),2)}
    worst=min(gaps,key=gaps.get)
    return dict(pairs=len(gaps),minimum_pair=gaps[worst],worst_pair=list(worst),
                spans=[max(A)-min(A),max(B)-min(B)],wall_margins=walls,
                min_margin=min(gaps[worst],*walls))

def breach(p):
    # A's original bottom-row labels, in order (before enlargement).
    orig=initial('A')
    ids=sorted((i for i,z in enumerate(orig) if z[1]<.51),key=lambda i:orig[i][0])
    need(len(ids)==4,'row')
    z=[]
    for i,j in zip(ids,ids[1:]):
        a,b=corners(p[i]),corners(p[j])
        z.append(dict(i=i,j=j,signed_horizontal_breach=max(v.real for v in a)-min(v.real for v in b),
                      true_SAT=pair(a,b)))
    return z

def controls():
    out={}
    for key in ('A','B'):
        z=initial(key)
        r={'small_side':z[7][3],
           'chamber':audit(z,'chamber'),'composed':audit(assemble(z),'composed'),
           'full_start':audit(full(z),'chamber')}
        need(r['chamber']['min_margin']>=-TOL and r['composed']['min_margin']>=-TOL,
             f'control {key}: {r}')
        out[key]=r
    return out

if __name__=='__main__':
    print(json.dumps(controls(),indent=2,sort_keys=True))
