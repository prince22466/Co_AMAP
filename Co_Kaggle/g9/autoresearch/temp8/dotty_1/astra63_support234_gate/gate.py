"""Role-cover enumeration and a free-angle local gate, not a fitter."""
from ..astra63_support234.support import *
from collections import Counter
from itertools import product
import io
r=pt('.014')
w=pt('15.79972')
requested=pt('15.799554977481999')
# Include the original bounded-angle extension by inscribing and scaling.
e=pt('.000010')
assert sm(requested*(1+e),w)
assert sm(pt('.0137')+e*pt('1.415')*requested,r)
assert sm(e*pt('1.415')*requested,'.0003')
LL,lower_receipt=lower(w,r)
HH=[upper(c,w,r)[0]for c in endrows]+[bypass(w,r)[0],switched(w,r)[0]]
cases=LL+HH
roles=sorted(set.union(*cases))
assert len(roles)==143 and len(cases)==83
# Compare the parent proof rather than blindly trusting a saved bit mask.
old=Path(__file__).resolve().parents[1]/'astra63_support234'/'trial'/'proof.json'
assert old.read_text()==json.dumps(prove(),sort_keys=True,indent=2)+'\n'
assert LL==lower(pt('15.799555'),r)[0]
assert HH==[upper(c,pt('15.799555'),r)[0]for c in endrows]+[
    bypass(pt('15.799555'),r)[0],switched(pt('15.799555'),r)[0]]
M={i:sum((i not in q)<<k for k,q in enumerate(cases))for i in roles}
def covers(choices):
    mask=(1<<len(cases))-1
    for i in choices:mask&=M[i]
    return not mask
assert not any(covers(t)for t in combinations(roles,2))
trips=[t for t in combinations(roles,3)if covers(t)]
assert len(trips)==1392
corner={203,205,226}
def key(t):
    s=corner.intersection(t)
    assert len(s)==1
    return next(iter(s))
families=Counter(key(t)for t in trips)
assert all(families[i]==464 for i in corner)
pairs={i:sorted(tuple(j for j in t if j!=i)for t in trips if key(t)==i)for i in corner}
assert pairs[203]==pairs[205]==pairs[226]
assert not any(set(t)&{6,7,192,212}for t in trips)
# For each combo, find an intact prefix W/O the changed corner. Keep
# both scheduled target endpoints and the actual proof IDs for replay.
c,s=U[0],V[0]
prefix=[]
for i,top,bot in BLADES:
    core,_,_,ug=blade(i,top,bot,r,w)
    for z in onward(i+5):
        n=path(z[:-1],U,r)
        floor=dot(U,P[i])-r+ug+n
        prefix.append((core|set(z[:-1]),z[-2],floor))
assert len(prefix)==39
phase=[]
for t in trips:
    paths=[]
    for j in [6,7]:
        eligible=[k for k,(q,u,_)in enumerate(prefix)if j==u and q.isdisjoint(t)]
        assert eligible
        paths.append(eligible[0])
    phase.append((*t,key(t),*paths))
# Prefix U floors force #6,#7. When #203 itself is retained it has
# to sit at least another unit ahead of either. When #205 alone changes,
# this also controls #226's maximum ordinate via its mixed separation.
for j in [6,7]:force(j,203,U,r)
force(203,226,U,r)
for k in [212,192]:path([k,205,226],Y,r)
floor=I(min(f.l for q,j,f in prefix))
bound={j:floor+int(j==203)-dot(U,P[j])for j in [203,6,7]}
yb=((w-pt('.5'))*c-(floor+1+margin(203,226)))/s
assert sm(yb,'2.49747')
assert all(big(v,'-.0032')for v in bound.values())
# Centers represented homogeneously as (a,b,t): coordinates (a,b)/(K*t).
def clip(poly,h):
    if not poly:return []
    A,B,C=h
    x0,y0,z0=poly[-1];d0=A*x0+B*y0-C*z0
    q=[]
    for x,y,z in poly:
        d=A*x+B*y-C*z
        if d*d0<0:
            s=abs(d0);t=abs(d)
            a,b,c=s*x+t*x0,s*y+t*y0,s*z+t*z0
            k=math.gcd(a,b,c)
            q.append((a//k,b//k,c//k))
        if d>=0:q.append((x,y,z))
        x0,y0,z0,d0=x,y,z,d
    return q
def present(poly,R):
    # Disk check optional. Return a conservative yes for a degenerate polygon.
    if not poly:return False
    if any(x*x+y*y<=R*R*z*z for x,y,z in poly):return True
    negside=False
    a,b,c=poly[-1]
    for x,y,z in poly:
        u,v=x*c-a*z,y*c-b*z
        t=a*y-b*x
        if t<0:negside=True
        if (u or v)and a*u+b*v<=0<=x*u+y*v and t*t<=R*R*(u*u+v*v):return True
        a,b,c=x,y,z
    return not negside
def excess(i,j,e):
    # Upper bound on -e dot displacement of retained j.
    n=neg(e)
    if j in bound:
        a=I(bound[j].l,r.h);b=I(-r.h,r.h)
        u=dot(n,U)*a+dot(n,V)*b
    else:
        x=I(-r.h,min(r.h,(w-pt('.5')-P[j][0]).h))
        floor=pt('2.5')if j==226 and i==203 else pt('1.5')if j==205 else pt('.5')
        y=I(max(-r.h,(floor-P[j][1]).l),min(r.h,(yb-P[j][1]).h)if j==226 and i==205 else r.h)
        u=dot(n,(x,y))
    return min(r.h,u.h)
def options(i,j,T,A,R):
    m=pt('.5')+H(T-bearing(j));d=diff(P[i],P[j]);v=vec(bearing(j))
    out=[]
    for q in (A,v):
        for normal in (q,perp(q)):
            for e in (normal,neg(normal)):
                z=(m-dot(e,d)).l-excess(i,j,e)
                if z>R:continue
                a,b=(l.l+(l.h-l.l)//2 for l in e)
                gross=(e[0].h-a+e[1].h-b)*R
                out.append((a,b,z*K-gross))
    return out
peers={203:[6,7,226],205:[212,226,192],226:[203,205,212]}
allowance=scalar('.0323')
def disk(poly,i,j):
    # All vertices too close to the extra center even with independent
    # mobility and arbitrary bearing => entire polygon excluded.
    d=diff(P[j],P[i])
    return all(sum(max(abs(v-k.l*z),abs(v-k.h*z))**2 for v,k in zip([x,y],d))<(K-allowance)**2*z*z for x,y,z in poly)
def permit(i,R,T,extra=()):
    A=vec(T);h=H(T)
    x,y=P[i]
    l=max(-R,(h-x).l);rr=min(R,(w-h-x).h)
    b=max(-R,(h-y).l);t=min(R,(w-h-y).h)
    if l>rr or b>t:return []
    p=[(l,b,1),(rr,b,1),(rr,t,1),(l,t,1)]
    polys=[p] if present(p,R)else []
    for j in peers[i]:
        dirs=options(i,j,T,A,R)
        polys=[cl for p in polys for n in dirs if present((cl:=clip(p,n)),R)]
        if extra:polys=[p for p in polys if not any(disk(p,i,k)for k in extra)]
        if not polys:break
    return polys

def forbid(i,rho,extra=()):
    # All bearings modulo pi/2. Every angular leaf must be killed;
    # exceeding the depth budget is a failed proof, not an exclusion.
    R=scalar(rho)+scalar('.0003')
    lo,hi=cs('.7854')
    assert sm(lo,hi)
    nodes=0;worst=0;todo=[(span('-.7854','.7854'),0)]
    while todo:
        T,k=todo.pop();nodes+=1;worst=max(worst,k)
        if not permit(i,R,T,extra):continue
        assert k<19,(i,T,'inconclusive angular box')
        m=(T.l+T.h)//2
        todo.extend([(I(T.l,m),k+1),(I(m,T.h),k+1)])
    return dict(corner=i,roles_checked=peers[i],raw_motion_excluded_through=rho,
                checked_radius_K=R,extra_disks=list(extra),triples=families[i],
                nodes=nodes,leaves=(nodes+1)//2,depth=worst)

def small_gate():
    # Tier 1 alone has entirely free orientations on blade interiors.
    # Joint filtering is only under the stronger intersection of the charts.
    rs=pt('.0061');ws=pt('15.799571')
    assert sm(pt('.006')+pt('.000001')*pt('1.415')*requested,rs)
    assert sm((1+pt('.000001'))*requested,ws)
    assert sm(pt('.000001')*pt('1.415')*requested,'.0001')
    B=[blade(i,t,b,rs,ws)[0]for i,t,b in BLADES]
    assert all(not a&b for a,b in combinations(B,2))
    assert [len(z)for z in B]==[16]*4
    assert set.union(*B)<=set(roles)
    yes=[];allsets=0
    for t in product(*map(sorted,B)):
        allsets+=1
        if covers(t):yes.append(t)
    assert allsets==65536 and len(yes)==2726
    pivots={132,150,168,186}
    # Replacing an interior upright by an arbitrary square cannot
    # shorten this particular stack until the center leaves the strip.
    dr=pt('.7001')
    assert sm(dr+rs,'.7071')and 2*scalar('.7071')**2<K**2
    for j in pivots:
        assert all(not abs(bearing(z)).h for z in (j-1,j,j+1))
        assert any({j-1,j,j+1}<=q for q in B)
        for k in [j-1,j+1]:
            assert sm(abs(P[k][0]-P[j][0])+dr+rs,'.7071')
            assert big(abs(P[k][1]-P[j][1]),dr+rs)
    for t in yes:
        assert pivots.intersection(t)
        assert all(not {j-1,j+1}.intersection(t)for j in pivots.intersection(t))
    return dict(small_only=allsets,also_cover_large=len(yes),
        fraction=str(F(len(yes),allsets)),pivot_count_distribution=dict(
         Counter(len(pivots.intersection(t))for t in yes)),
        quartet_exclusion_through='.70',max_perpendicular_shift_K=dr.h,
        pivot_roles=sorted(pivots)),yes

def tab(header,rows):
    f=io.StringIO();csvout=csv.writer(f,lineterminator='\n')
    csvout.writerow(header);csvout.writerows(rows)
    return f.getvalue()
def save(out,write):
    result,small=small_gate()
    corners=[forbid(i,rho)for i,rho in [(203,'.285'),(205,'.80'),(226,'1.01')]]
    ext=[forbid(203,'.60',(207,)),forbid(203,'.80',(207,2))]
    data=dict(source=source,K=K,large_roles=len(roles),certificates=len(cases),
      triplets=len(trips),triples_by_corner=dict(families),upper_pairs=len(pairs[203]),
      possible_triples=math.comb(len(roles),3),
      triplet_fraction=str(F(len(trips),math.comb(len(roles),3))),
      y226_upper_when_205_moves_K=yb.h,U_shift_floor_K={i:x.l for i,x in bound.items()},
      original_chart=corners,conditional_chart=ext,extra_max_raw_motion='.032',
      small=result,exclusions_only=True)
    filedata={'triples.csv':tab(['i','j','k','corner','prefix_6','prefix_7'],phase),
      'quartets.csv':tab(['blade_8','blade_14','blade_30','blade_36'],small),
      'receipt.json':json.dumps(data,indent=2,sort_keys=True)+'\n'}
    for n,z in filedata.items():
        name=out/n
        if write:out.mkdir(exist_ok=True,parents=True);name.write_text(z)
        else:assert name.read_text()==z
    print(data)
if __name__=='__main__':save(Path(sys.argv[1]),'--write'in sys.argv)

