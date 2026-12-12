"""Arithmetic pressure bypass check; no solve for any new move."""
from .first import *
from fractions import Fraction as F
from functools import lru_cache

SCALE=10**11
MARGIN=1000 # 1e-8 per signed support
def rounded(x):return round(F(str(float(x)))*SCALE)

@lru_cache(None)
def axis(i):
    # Reconstruct a unit direction from the normalized pinned angle by rational
    # Taylor expansion. Terms through 24 have remainder < 1e-23 for |a|<.8.
    a=F(str(A[i,2]));assert abs(a)<F(4,5)
    v=[F(0),F(0)];t=F(1)
    for k in range(25):
        v[k%2]+=t*(-1)**(k//2)
        t=t*a/(k+1)
    return tuple(round(x*SCALE)for x in v)
def wall(i):
    c,s=axis(i);return (abs(c)+abs(s))//2
def support(k,j):
    a,b=axis(p[k]);c,d=axis(q[k])
    h=(SCALE*SCALE+abs(a*c+b*d)+abs(a*d-b*c))//(2*SCALE)
    vx,vy=[(a,b),(-b,a),(c,d),(-d,c)][j]
    if vx*ax[k,j,0]+vy*ax[k,j,1]<0:vx,vy=-vx,-vy
    assert abs(vx/SCALE-ax[k,j,0])+abs(vy/SCALE-ax[k,j,1])<2e-10
    assert abs(h/SCALE-lens[k])<2e-10
    return vx,vy,h

def contact(u,v):
    return edges.index(tuple(sorted((u,v))))
def path(ids,rwall=False):
    K0=[]
    for a,b in zip(ids,ids[1:]):
        k=contact(a,b);n=1 if a<b else -1
        assert support(k,owner[k])==(n*SCALE,0,SCALE)
        K0.append(k)
    if rwall:
        assert 2*wall(ids[-1])==SCALE
        K0.append(K+2*N+2*ids[-1])
    return K0
def rewrites():
    return [(path(a,w),path(b,w))for a,b,w in
        [([148,158,166,175],[148,157,165,175],False),
         ([184,196,228],[184,195,228],False),
         ([206,191,202,216],[206,225,209,217],True)]]

def bound(loads,move,omitted,rewrite,margin,local):
    # All coefficients (including the selected dual multipliers) now integers.
    # Row form sum center terms + (width coefficient)*W >= demand.
    weights=dict(loads);kind='direct'
    if omitted is not None:
        for old,new in rewrite:
            if omitted in old:
                v=min(weights.get(k,0)for k in old)
                for k in old:weights[k]-=v
                for k in new:weights[k]=weights.get(k,0)+v
                kind='reroute'
                break
        weights[omitted]=0
    k,j=move
    den=rhs=0;residual=[[0,0]for a in range(N)]
    for t,weight in sorted(weights.items()):
        if not weight:continue
        assert weight>0
        if t==K+8*N or t<K:
            fixture=t>=K
            b=k if fixture else t
            nx,ny,h=support(b,j if b==k and not fixture else owner[b])
            if fixture:nx,ny,h=-nx,-ny,margin-h
            rhs+=weight*(h-MARGIN)
            for a,n in enumerate((nx,ny)):
                residual[p[b]][a]-=weight*n;residual[q[b]][a]+=weight*n
        else:
            assert K<=t<K+4*N
            sign=(t-K)//(2*N)
            i,a=divmod((t-K)%(2*N),2)
            residual[i][a]+=weight*SCALE*(1-2*sign)
            den+=weight*SCALE*sign
            rhs+=weight*(wall(i)-MARGIN)
    assert den>0
    charge=0
    for i,rs in enumerate(residual):
        for a,v in enumerate(rs):
            if local:
                t=rounded(A[i,a])
                radius=85*SCALE//100+1
                lo=max(0,t-radius);hi=min(16*SCALE,t+radius)
            else:lo=0;hi=16*SCALE
            charge+=v*(hi if v>0 else lo)
    # Downward truncate; if W>16 these below-16 conclusions already follow.
    floor=((rhs*SCALE-charge)*10**9)//(den*SCALE)
    assert floor<16*10**9
    return floor,kind

def check(out,source):
    r=json.loads((source/'selection.json').read_text())
    assert sha(source/'selection.json')=='fe8c52cc8f946a63bdf7ab1a080012b87d70bcf79cb56576f2fa38d6b6f44116'
    move=[contact(35,148),1]
    # One replay of the first unchanged optimum supplies multipliers only;
    # neither a second action nor its LP is constructed here.
    z=mlp([move],CLEAR);assert z.success
    loads=[(int(k),rounded(v))for k,v in enumerate(-z.ineqlin.marginals)if rounded(v)>0]
    repl=rewrites()
    report=dict(weights=loads,rewrites=repl,results=[])
    for item in r['menu']:
        k=item['k'];assert k!=move[0]
        wide,kind=bound(loads,move,k,repl,0,False)
        local,_=bound(loads,move,k,repl,0,True)
        strict,_=bound(loads,move,k,repl,SCALE//100,True)
        report['results'].append(dict(edge=named(k),test=kind,wide=wide,local=local,strict=strict))
    print('floor units 1e-9; no exclusion if <= incumbent')
    for key in ['wide','local','strict']:
        rr=report['results'];ok=[x for x in rr if x[key]>15804555000]
        print(key,len(ok),'min',min(x[key]for x in ok),'unresolved',[x['edge']for x in rr if x not in ok])
    print('selected', [x for x in rr if x['edge']in [[148,158],[191,209]]])
    out.mkdir(exist_ok=True,parents=True)
    print('bypass receipt',dump(out/'bypass.json',report),'CPU',process_time()-tick)
if __name__=='__main__':
    root=Path(__file__).parent
    check(Path(sys.argv[1])if len(sys.argv)>1 else root,root)

