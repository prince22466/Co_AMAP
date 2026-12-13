"""One fixed-normal finite library. Integer arithmetic for proofs, floats for proposals."""
import io, csv, hashlib, math, itertools
from fractions import Fraction as F
import numpy as np
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

BOARD='53ed09cc36f1ccc265a547da7cf7ea8dbe0b801e'
SOURCE='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616'
HEADER_GROUP='47a892df084573185ca7429c93ce034d69d8dee616ec723aa75040aa3d7c0783'
sha=lambda b:hashlib.sha256(b).hexdigest()
U=10**10; S=10**12; Q=10**22; R=5665000
YAW=F(1,250)
assert F(708,1000)*YAW**2/2+F(52,100*S)<F(R,S)
def ceilroot(a):
    b=math.isqrt(a)
    return b+int(b*b<a)
def rounded(a,d):
    return (2*a+d)//(2*d)
def trig(t):
    # For |t|<=1/2 the order-24 Taylor remainder < 2e-33.
    assert abs(t)<=F(1,2)
    num,den=t.numerator,t.denominator
    Z=math.factorial(24)*den**24; cs=[0,0]
    for k in range(25):
        cs[k%2]+=(-1)**(k//2)*num**k*den**(24-k)*(math.factorial(24)//math.factorial(k))
    return tuple(rounded(a*Q,Z) for a in cs)

def corners(basis,u,rho):
    # Rational normals, a,b rounded to 1e-12; raw trig errors <1e-22.
    c,s=basis;x,y=u; assert (U-10)**2<=x*x+y*y<=(U+10)**2
    P=x*c+y*s;T=-x*s+y*c
    v=[(rounded(S*(p*P+q*T),2*Q*U),rounded(S*(p*T-q*P),2*Q*U))
       for p,q in ((1,1),(1,-1),(-1,1),(-1,-1))]
    a,b=max(v)
    # Drop only affine lines dominated over the entire interval.
    return tuple((m,n)for m,n in v if (a-m)*rho.denominator<=abs(b-n)*rho.numerator)
def dimensions(label):
    if label=='A':
        return '2.01','1.3',1,[(.5,.5),(1.5,.75),(2.5,.8),(1.5,1.75)],[(0,0),(1,0),(1,1),(0,1)]
    if label=='B':
        return '3.01','1.3',2,[(.5,.5),(1.5,.5),(2.5,.5),(3.5,.6),(.5,2.4),(1.5,2.5),(2.5,2.5),(3.5,2.5)],[(0,0),(1,0),(2,0),(2,1),(0,1),(0,2),(1,2),(2,2)]
    return '30.50220','.125',12,None,None
def source(src):
    assert sha(src.read_bytes())==SOURCE
    from transfer_patch import group
    bb=group(src,901)
    assert sha(bb)==HEADER_GROUP and len(bb)==66374
    return bb
def triples(bb):
    r=list(csv.DictReader(io.StringIO(bb.decode())))
    assert [int(t['square_id'])for t in r]==list(range(len(r))) and all(int(t['n'])==len(r)for t in r)
    return [tuple(F(a[k]) for k in ('x','y','angle'))for a in r]

class Model:
    def __init__(self,label,bb=None):
        self.label=label
        w,d,q,toy,_=dimensions(label)
        self.w=F(w);self.d=F(d);self.q=q;self.rho=YAW if not toy else F(0)
        data=[(F(str(x)),F(str(y)),F(0)) for x,y in toy] if toy else triples(bb)
        self.n=len(data)
        mid=[(min(p[j]for p in data)+max(p[j]for p in data))/2 for j in (0,1)]
        self.p=[(x-mid[0],y-mid[1],t) for x,y,t in data]
        self.xyz=np.array(self.p,dtype=float)
        self.cs=[trig(t)for x,y,t in self.p]
        # All intercepts and box-residual arithmetic use units 1/K.
        self.X=math.lcm(*(v.denominator for p in self.p for v in p[:2]))
        self.K=math.lcm(self.X*U,1000*S)
        self.pts=[(int(x*self.X),int(y*self.X))for x,y,t in self.p]
        self.rhs_scale=self.K//S
        self.R=R*self.rhs_scale if not toy else 1*self.rhs_scale
        self.bound=[int(t*self.rhs_scale) for t in (self.d,self.d,self.rho)]*self.n
        assert all(F(a,self.rhs_scale)==t for a,t in zip(self.bound,(self.d,self.d,self.rho)))
        if toy:
            self.ij=list(itertools.combinations(range(self.n),2))
        else:
            cand=cKDTree(self.xyz[:,:2]).query_pairs(1.768001)
            self.ij=sorted((int(i),int(j))for i,j in cand if sum((a-b)**2 for a,b in zip(self.pts[i],self.pts[j]))*1000**2<=(1768*self.X)**2)
            assert F(1768,1000)**2>2*(1+2*self.d)**2
        self.menu=[];self.rejected=0
        for i,j in self.ij:self.menu.append(self.choices(i,j))
        self.eligible=[t for t,m in enumerate(self.menu) if len(m)>1]
        self.walls=[]
        for i in range(self.n):
            for x,y in ((U,0),(-U,0),(0,U),(0,-U)):
                A=corners(self.cs[i],(x,y),self.rho)
                wall=self.K*self.w/2-(x*self.pts[i][0]+y*self.pts[i][1])*(self.K//(U*self.X))
                assert wall.denominator==1
                for a,b in A:
                    self.walls.append((-1,((3*i,x*(S//U)),(3*i+1,y*(S//U)),(3*i+2,b)),int(wall)-a*self.rhs_scale,1))
        self.lookup={e:k for k,e in enumerate(self.ij)}

    def choices(self,i,j):
        dx,dy=(a-b for a,b in zip(self.pts[i],self.pts[j]))
        def form(n,kind):
            u,v=n
            A=corners(self.cs[i],n,self.rho);B=corners(self.cs[j],n,self.rho)
            g=(dx*u+dy*v)*(self.K//(self.X*U))
            grid=((3*i,-u*(S//U)),(3*i+1,-v*(S//U)),(3*j,u*(S//U)),(3*j+1,v*(S//U)))
            rows=[]
            for (a,b),(m,l) in itertools.product(A,B):
                rows.append((grid+((3*i+2,b),(3*j+2,l)),g-(a+m)*self.rhs_scale))
            return dict(n=n,kind=kind,gap=min(rhs for _,rhs in rows),rows=rows)
        native=[]
        for k in (i,j):
            c,s=[rounded(t*U,Q) for t in self.cs[k]]
            for a,b in ((c,s),(-s,c)):
                for sign in (1,-1):
                    native.append(form((sign*a,sign*b),'native'))
        native.sort(key=lambda t:-t['gap'])
        choices=[native[0]];choices[0]['kind']='old'
        def add(opts):
            for opt in sorted(opts,key=lambda t:-t['gap']):
                x=opt['n']
                if any(sum((a-b)**2 for a,b in zip(x,p['n']))<(U//2000)**2 for p in choices):continue
                if any(rhs+2*self.R+sum(abs(a)*self.bound[k]for k,a in co)<0 for co,rhs in opt['rows']):
                    self.rejected+=1
                    continue
                choices.append(opt);return
        add(native[1:])
        if self.rho:
            c,s=trig(self.rho);x,y=choices[0]['n']
            add([form((rounded(c*x-z*s*y,Q),rounded(z*s*x+c*y,Q)),'pivot') for z in (1,-1)])
        return choices

    def rows(self,assignment):
        for k,options in enumerate(self.menu):
            for co,rhs in options[assignment.get(k,0)]['rows']:yield k,co,rhs,2
        yield from self.walls

    def numeric(self,assignment,polarity=1):
        ids=[];jj=[];a=[];b=[];pair=[]
        for k,co,rhs,n in self.rows(assignment):
            for col,num in co:
                if num:ids.append(len(b));jj.append(col);a.append(num/S)
            pair.append(k);b.append((rhs+polarity*n*self.R)/self.K)
            ids.append(len(b)-1);jj.append(3*self.n);a.append(-1.)
        return coo_matrix((a,(ids,jj)),shape=(len(b),3*self.n+1)).tocsr(),np.array(b),pair

    def cap(self,k,opt,h):
        # If h separates then the deficit on opt is bounded by the
        # change of normal across the SAME two square bodies.
        a=self.menu[k][opt]['n'];b=self.menu[k][h]['n']
        x,y=b[0]-a[0],b[1]-a[1]
        i,j=self.ij[k]
        dx,dy=(u-v for u,v in zip(self.pts[i],self.pts[j]))
        f=(x*dx+y*dy)*(self.K//(self.X*U))
        f+=2*int(self.d*(self.K//U))*(abs(x)+abs(y))
        f+=ceilroot(2*(x*x+y*y))*(self.K//U)
        return max(0,f)

    def cut(self,assignment,weights):
        D=0;z=[0]*(3*self.n);w={}
        for idx,(p,row,rhs,n) in enumerate(self.rows(assignment)):
            lam=weights.get(idx,0)
            if not lam:continue
            assert lam>0
            D-=lam*(rhs+n*self.R)
            for k,a in row:z[k]+=lam*a
            if p>=0:w[p]=w.get(p,0)+lam
        assert all(0<=idx0<=idx for idx0 in weights)
        D-=sum(abs(a)*r for a,r in zip(z,self.bound))
        caps={k:[a*self.cap(k,assignment.get(k,0),h) for h in range(len(self.menu[k]))] for k,a in w.items()if len(self.menu[k])>1}
        assert all(v[assignment.get(k,0)]==0 for k,v in caps.items())
        return D,caps,w

    def describe(self):
        return dict(n=self.n,D=str(self.d),yaw=str(self.rho),W=str(self.w),pairs=len(self.ij),eligible=len(self.eligible),native=sum(1 for a in self.menu for z in a if z['kind']=='native'),pivot=sum(1 for a in self.menu for z in a if z['kind']=='pivot'),unreachable=self.rejected,rows=sum(1 for _ in self.rows({})),wall_rows=len(self.walls),denominator=str(self.K),menu_hash=sha(str([(e,[o['n'] for o in m])for e,m in zip(self.ij,self.menu)]).encode()))
