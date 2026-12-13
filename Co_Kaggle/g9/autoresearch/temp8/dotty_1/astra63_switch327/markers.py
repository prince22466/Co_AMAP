"""Eight weighted translated grids: exact unrestricted three-tile exclusion."""
import itertools,math
from collections import Counter
idx=list(itertools.product([-1,0,1],repeat=2))
pts=[(i*1000+a*208,j*1000+b*208)for (a,b)in idx for (i,j)in idx]
edges=[(x,y,z)for x,y in pts for z in (-500,500)]+[(0,0,-710),(0,0,710)]
def polynomials():
 out=set()
 for p,q in itertools.combinations(edges,2):
    x,y,z=[i-j for i,j in zip(p,q)]
    a,b,c=z-x,2*y,z+x
    d=math.gcd(a,b,c)
    if a<0 or (a==0 and b<0):d=-d
    out.add((a//d,b//d,c//d))
 return out
S=10**30
def roots():
 keys={}
 def insert(k,code):
    if 0<k<S:
        if k in keys:assert keys[k]==code
        keys[k]=code
 def rat(n,d):
    k=n*S//d;g=math.gcd(n,d)
    insert(k,('r',n//g,d//g))
 for a,b,c in polynomials():
    if not a:
        if b:rat(-c,b)
        continue
    D=b*b-4*a*c
    if D<0:continue
    d=math.isqrt(D)
    if d*d==D:
        rat(-b+d,2*a);rat(-b-d,2*a);continue
    d=math.isqrt(D*S*S)
    insert((-b*S+d)//(2*a),(a,b,c,1))
    insert((-b*S-d-1)//(2*a),(a,b,c,-1))
 ks=[0]+sorted(keys)+[S]
 assert min(v-u for u,v in zip(ks,ks[1:]))>100
 return ks
def orders(k):
 c,s,d=S*S-k*k,2*S*k,S*S+k*k
 arr=sorted((c*x+s*y+d*z,i)for i,(x,y,z)in enumerate(edges))
 assert all(p[0]<q[0]for p,q in zip(arr,arr[1:]))
 h=v=0;H=[];V=[];stage=False
 rev={v:i for i,v in enumerate(pts)}
 rev=[rev[y,-x] for x,y in pts]
 for z,i in arr:
    if i==162:stage=True
    elif i==163:break
    else:
        h^=1<<(i//2);v^=1<<rev[i//2]
    if stage:H.append(h);V.append(v)
 return H,V
corners=sum(511<<(a*9) for a in [0,2,6,8])
mids=sum(511<<(a*9) for a in [1,3,5,7])
def cost(x):
 return 2*(x&corners).bit_count()+(x&mids).bit_count()
def unfold(x):return tuple((x>>(9*i))&511 for i in range(9))
def enum():
 ks=roots();sol=set();count=0;freq=Counter()
 for i,j in zip(ks,ks[1:]):
    H,V=orders((i+j)//2)
    for h in H:
        for v in V:
            x=h&v;w=cost(x)
            if w<=8:sol.add(x)
            freq[w]+=1
    count+=len(H)*len(V)
 return sorted(map(unfold,sol)),len(ks),count,dict(sorted(freq.items()))

def desc(a):
 return [[(k//3-1,k%3-1)for k in range(9)if val>>k&1]for val in a]
def names(a):
 return ''.join([str(x.bit_count())for x in a])
def combos(z):
 cp=[]
 for a in itertools.combinations_with_replacement(z,3):
    K=[sum(v.bit_count()for v in item)for item in zip(*a)]
    if not all(k==2 for i,k in enumerate(K)if i!=4) or K[4]>2:continue
    cp.append(a)
 return cp
def linlane(a,axis):
 D=[desc(h)for h in a]
 lines=[[(j,v[axis])for j in range(3)for v in D[j][i]]for i in range(9)]
 groups=([0,1,2],[3,5],[6,7,8]) if axis==0 else ([0,3,6],[1,7],[2,5,8])
 pairs=[(lines[g[0]],lines[j])for g in groups for j in g[1:]]
 eq=[]
 for pair in pairs:
    x=y=z=0
    for s,q in zip((1,-1),pair):
        for k,r in q:
            if k==1:x+=s
            if k==2:y+=s
            z-=s*r
    eq.append((x,y,z))
 for (a0,b0,c0),(a1,b1,c1) in itertools.combinations(eq,2):
    det=a0*b1-a1*b0
    if not det:continue
    p=c0*b1-c1*b0;q=a0*c1-a1*c0
    assert p%det==q%det==0
    h=(0,p//det,q//det)
    for left,right in pairs:
        assert sorted(h[k]+v for k,v in left)==sorted(h[k]+v for k,v in right)
    return h
 return None
def check(a,X,Y):
 D=[desc(h)for h in a]
 for i in range(9):
    points=[(X[j]+v[0],Y[j]+v[1])for j in range(3)for v in D[j][i]]
    if len(set(points))!=len(points):return i
 return -1

def exact():
 z,n,c,f=enum()
 assert min(f)==8 and len(z)==52
 t=combos(z)
 assert len(t)==1008
 ids={v:i for i,v in enumerate(z)}
 triples=[]
 for a in t:
    X=linlane(a,0);Y=linlane(a,1)
    assert X is not None and Y is not None
    hit=check(a,X,Y)
    assert hit==0
    triples.append([*(ids[j]for j in a),*X[1:],*Y[1:]])
 assert all(max(abs(a),abs(b),abs(c))<10000 for a,b,c in polynomials())
 return dict(order_polynomials=len(polynomials()),cuts=n-2,intervals=n-1,
    min_cut_ticks=min(v-u for u,v in itertools.pairwise(roots())),divisor=S,
    position_cells=c,histogram=f,tight_signatures=z,forced_collision_0=triples)

def registration():
 # Integer orthogonal projection tests at nominal 45 degrees.
 # n=(x+y)/sqrt(2), v=(y-x)/sqrt(2); shifts by exact unit pitches.
 from fractions import Fraction as F
 r=F(707106781186547,10**15)
 assert 2*r*r<1<2*(r+F(1,10**15))**2
 assert (F('.475')+F('.01005')*F('1.415'))*F('1.01')<F('.5')
 centers=[(5268,4268),(14311,13311)]
 nodes=[];guard=0
 for h,k in centers:
    groups=[]
    for a,b in idx:
        marks=[]
        for i,j in itertools.product(range(18),repeat=2):
            x=10000*i+7919+2080*a-10*h
            y=10000*j+7919+2080*b-10*k
            u,v=(x+y)*r.numerator,(y-x)*r.numerator
            q=r.denominator*10000
            d=max(min(abs(t-j*q)for j in range(-2,3))for t in (u,v))
            if d*100000<47499*q:
                marks.append((i,j))
                guard=max(guard,d)
        assert len(marks)==24
        groups.append(marks)
    assert all(v==groups[0]for v in groups)
    nodes.append(groups[0])
 assert not set(nodes[0])&set(nodes[1])
 return dict(centers_milli=centers,indices=nodes,max_projection_numerator=guard,denominator=q)
if __name__=='__main__':
 result=exact()
 print({k:v if not isinstance(v,list)else len(v)for k,v in result.items()})
 print(registration())

