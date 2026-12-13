"""Exact finite marker, whole-chord, and guarded two-stack budget for n=233.
Integer arithmetic and Python standard library only. See README for the proof.
"""
from fractions import Fraction as F
from collections import Counter
import math,itertools,sys,json,hashlib
from pathlib import Path
slots=list(itertools.product(range(-5,6),repeat=2))
core={p for p in slots if max(map(abs,p))<=3}
free=sorted(set(slots)-core)
assert len(core)==49 and len(free)==72
Wm=F('15.773174593052038')
Wc=F('15.7781745930520376')
def nearest(x):
    # floor(1/2+x/sqrt(2)), exactly. No half ties for rational x.
    p,q=x.numerator,x.denominator
    z=(math.isqrt(2*p*p)+q)//(2*q)
    return z if x>=0 else -z

def markers():
    phases=[(a*s,b*t)for a,b in [(F('.225'),F(0)),(F('.125'),F('.055'))]
            for s,t in itertools.product((-1,1),repeat=2)]
    def stats(a,b):
        assert min(16-Wm-abs(a+b),16-Wm-abs(a-b))>0
        hits=Counter((nearest(i+j+a),nearest(i-j+b))for i,j in itertools.product(range(-7,8),repeat=2))
        return {p:1-hits[p]for p in slots}
    grids=[stats(a,b)for a,b in phases]
    def vec(p):return tuple(q[p]for q in grids)
    def score(sub):return list(map(sum,zip(*(vec(p)for p in sub))))
    def val(p):
        a,b,c,d,*z=vec(p)
        assert a==b and c==d
        return a+c+sum(z)
    plus=[p for p in free if val(p)>0]
    flat=[p for p in free if val(p)==0]
    minus=[p for p in free if val(p)<0]
    assert all(not any(vec(p))for p in flat)
    assert (len(plus),len(flat),len(minus))==(24,20,28)
    bound=sum(map(val,core))+sum(max(0,val(p))for p in free)
    optimum=score(core|set(plus))
    assert bound==78 and optimum==[13]*8
    assert score(slots)==[1]*4+[8]*4
    return dict(control=score(slots),required=score(core),min_optimum=13,
       per_grid_optimum=optimum,distinct_grid_sum_upper=bound,
       all_optimizers=2**len(flat),mandatory_optional=plus,arbitrary=flat,forbidden=minus,
       slot_vectors=[[i,j,*vec((i,j))]for i,j in slots])

# Q(sqrt(2)), plus an infinitesimal epsilon>0. All expressions are linear.
Z=10**16
def num(x):
    k=F(x)*Z;assert k.denominator==1
    return (k.numerator,0,0)
def add(a,b):return (a[0]+b[0],a[1]+b[1],a[2]+b[2])
def sub(a,b):return (a[0]-b[0],a[1]-b[1],a[2]-b[2])
def mul(a,n):return (a[0]*n,a[1]*n,a[2]*n)
def floor(x):
    a,b,c=x
    # floor at epsilon=0; subtract 1 iff an exact integer moves downward.
    q=math.isqrt(2*b*b)
    return (a+(q if b>=0 else -q-1))//Z-int(b==0 and a%Z==0 and c<0)
def lt(a,b):return floor(sub(a,b))<0
D=(0,Z//2,0)
unit=num(1)
def diag(k):return mul(D,k)
rings={(u-v,u+v): (u,v)in core for u,v in slots}
def opts(r):
    req=[c for (k,c),m in rings.items()if k==r and m]
    opt=[c for (k,c),m in rings.items()if k==r and not m]
    assert len(opt)<=4
    return [sorted(req+[v for v,x in zip(opt,b)if x]) for b in itertools.product((0,1),repeat=len(opt))]
rows={r:opts(r)for r in range(-11,12)}
def holes(y,r,P,Q,wall):
    # A probe between layers r and r+1 sees exactly those two center diagonals.
    positions=[]
    for k,C in ((r,P),(r+1,Q)):
        rad=sub(diag(r+1),y)if k==r else sub(y,diag(r))
        assert lt(num(0),rad)and lt(rad,D)
        positions.extend((c,sub(diag(c),rad),add(diag(c),rad))for c in C)
    prev=mul(wall,-1);total=0
    for _,a,b in sorted(positions)+[(None,wall,wall)]:
        length=floor(sub(a,prev));assert length>=0
        total+=length;prev=b
    return total

def upper(wall,q,target):
    assert lt(add(num(7),q),wall) and lt(add(wall,q),num(8))
    # For q>0 the first inequality puts both endpoints inside the walls;
    # the second leaves both exterior gaps strictly less than 1.
    probes=[add(num(j),mul(q,s))for s in (-1,1)for j in range(-7,8)]
    dp=[(0,1)]
    profile=[];tested=0;count=0
    controls=[0]*3
    for r in range(-11,11):
        Y=[y for y in probes if lt(diag(r),y)and lt(y,diag(r+1))]
        count+=len(Y)
        def edge(A,B):
            return 2*len(B)+sum(holes(y,r,A,B,wall)for y in Y)
        for k,m in enumerate((3,4,5)):
            def take(i):return [v for a,v in rings if a==i and abs(i)+abs(v)<=2*m]
            controls[k]+=edge(take(r),take(r+1))
        nxt=[]
        for B in rows[r+1]:
            V=[(d+edge(A,B),w)for (d,w),A in zip(dp,rows[r],strict=True)]
            tested+=len(V)
            h=max(t for t,w in V)
            nxt.append((h,sum(w for t,w in V if t==h)))
        profile.append([r+1,len(Y),nxt])
        dp=nxt
    assert len(dp)==1 and count==30 and dp[0][0]==target
    return dict(wall=wall,phase=q,denominator=Z,steps=profile,tested_edges=tested,
                 diameter_7_9_11_controls=controls,twice_best=dp[0][0],argmax_count=dp[0][1])
def side():
    # W0=8+11/sqrt(2), box W0-4 epsilon and q=(16-W0)/2+epsilon.
    material=upper(num(Wm/2),num('.1125'),448)
    strict=upper((4*Z,11*Z//4,-2*Z),(4*Z,-11*Z//4,Z),448)
    calibration=upper(num(Wc/2),num('.105'),466)
    assert calibration['diameter_7_9_11_controls'][-1]==466
    assert material['diameter_7_9_11_controls'][0]==448
    # For tilt <=12 deg, b=(1+u-u^2)/2, u=c+s. Use pi<22/7.
    x=F(22,105)
    u=1+x-x*x/2-x**3/6+x**4/24+x**5/120
    assert (1+u-u*u)/2>F('.3895')
    assert F('1.4142')**2<2 and F('.3875')-F('.2071')==F('.1804')
    return dict(material=material,strict=strict,calibration=calibration)

J=10**9
r2=1414214
assert 1414213**2<2*10**12<r2*r2
# H = (W−8)/sqrt(2) - 3.5 <= 1.996465 over our material gate
H=1996465*1000
assert (15773174593052038-8*10**15)**2<2*(5496465*10**9)**2
assert 2*r2+275550+396000<3500000
assert r2+455000+500000<3500000
def cs(a,b):
    # t=tan(theta/2), 0<=a/J <= t <= b/J
    return ((J*J-b*b)*J//(J*J+b*b), ((J*J-a*a)*J+(J*J+a*a)-1)//(J*J+a*a),
        (2*a*J*J)//(J*J+a*a),(2*b*J*J+(J*J+b*b)-1)//(J*J+b*b))
def lower(a,b,c,d,sg,r,clip):
    # first tilt sign sg, second nonnegative. Scaled integer lower bounds.
    A,B,S,T=cs(a,b);C,D,U,V=cs(c,d)
    inner=min((A+S)//2, ((J*J)//2+clip*S)//B)
    if sg>0:
        cos=A*C+S*U
        sin=max(0,S*C-B*V,A*U-T*D)
    else:
        cos=max(0,A*C-T*V)
        sin=S*C+A*U
    R=max(J,(J*J+cos+sin)//(2*J))
    first=[(A,B,S,T,sg),(S,T,A,B,-sg),(C,D,U,V,1),(U,V,C,D,-1)]
    last=[(C,D,U,V,1,J//2),(U,V,C,D,-1,J//2),(J,J,J,J,1,C),(J,J,J,J,-1,C)]
    worst=10*J**3
    for m,M,n,N,p in first:
        a=(R*J-M*(H-inner)-2*r*N)*J
        for e,E,f,F,q,Q in last:
            if p==q: delta=max(M*F-e*n, E*N-m*f)
            else: delta=M*F+E*N
            stab=e*R*J+m*Q*J-M*E*(H-inner)-r*(E*N+delta)
            post=(Q*J-E*(H-inner)-r*F)*J
            best=max(stab,a,post)
            if best<=0:return None
            worst=min(worst,best)
    return worst
def certify(r,clip,limit):
    todo=[(0,limit,0,limit,sg,0)for sg in (-1,1)]
    depth=leaves=0;worst=10*J**3
    while todo:
        a,b,c,d,s,k=todo.pop()
        gap=lower(a,b,c,d,s,r,clip)
        if gap:
            depth=max(depth,k);leaves+=1;worst=min(worst,gap);continue
        if b-a>=d-c:
            t=(a+b)//2
            assert a<t<b,(a,b,c,d,s,k)
            todo.extend(((a,t,c,d,s,k+1),(t,b,c,d,s,k+1)))
        else:
            t=(c+d)//2
            assert c<t<d,(a,b,c,d,s,k)
            todo.extend(((a,b,c,t,s,k+1),(a,b,t,d,s,k+1)))
    return dict(radius=r,clip=clip,tan_half_limit=limit,max_depth=depth,leaves=leaves,min_scaled_gap=worst)

def guard():
    assert (1414214**2>2*10**12 and 1414213**2<2*10**12)
    z=F(11,252) # pi/72, upper bound at 5 degrees half-angle
    assert z/(1-z*z/2)<F('.0437')
    any_angle=certify(275550000,396000000,414214000)
    near=certify(455000000,500000000,43700000)
    # This particular branch of the necessary inequality is within .000005.
    # It is a scalar diagnostic, NOT an assertion of physical feasibility.
    c=F(55,73);s=F(48,73);r=F('.275555')
    assert c*c+s*s==1
    Hreq=(c+s)/2+(1-2*r*s)/c+(F(1,2)-r*c)/s
    assert 0<Hreq and 2*(Hreq+F(7,2))**2<(Wm-8)**2
    assert F('.27555')-3+2*F('1.414213')>F('.10397')
    assert F('.455')+1-F('1.414214')>F('.04078')
    return dict(scale=J,pair_cert_units=J**3,unrestricted=any_angle,near_diagonal=near,
                scalar_threshold_diagnostic=str(Hreq))
def main():
    out=Path(sys.argv[1])if len(sys.argv)>1 else Path(__file__).parent
    out.mkdir(exist_ok=True,parents=True)
    data=dict(markers=markers(),line=side(),local_guard=guard())
    for tag,q in data['line'].items():
        print(tag,q['twice_best'],q['argmax_count'],q['diameter_7_9_11_controls'])
    print(data['local_guard'])
    p=out/'proof.json';p.write_text(json.dumps(data,sort_keys=True,indent=2)+'\n')
    print(hashlib.sha256(p.read_bytes()).hexdigest())
if __name__=='__main__':main()

