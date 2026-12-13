"""n41 opposing loads, directed-face change test and exact global two-angle guard."""
import math,numpy as np,sys,json,hashlib,time,csv
from pathlib import Path
from itertools import combinations
from scipy.optimize import linprog
from fractions import Fraction as F
ROOT=Path(__file__).resolve().parent
BS=ROOT.parents[1]/'submission_13.csv'
if not BS.is_file():BS=ROOT.parents[3]/'submissions'/'submission_13.csv'
SOURCE='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616'
assert hashlib.sha256(BS.read_bytes()).hexdigest()==SOURCE
raw=[]
for r in csv.DictReader(BS.open()):
    if r['n']=='41':
        assert int(r['square_id'])==len(raw)
        raw.append(tuple(r[k]for k in ('x','y','angle')))
    if len(raw)==41:break
L=6.926693094468808;W=L-.005
p=np.asarray(raw,float);t=(p[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
p[:,2]=t;p[:,:2]+=L/2
def ax(t):return np.array([np.cos(t),np.sin(t)])
def V(x):return np.array([-x[1],x[0]])
def spread(t):return .5*(abs(np.cos(t))+abs(np.sin(t)))
def sat(x,y):
    i,j=x[2],y[2]
    A=np.array([ax(i),V(ax(i)),ax(j),V(ax(j))])
    dis=A@(y[:2]-x[:2])
    d=abs(dis)-(.5+spread(i-j))
    k=np.argmax(d)
    return d[k],A[k]*np.sign(dis[k]),k,d

a,b=t[26],t[36]
def chart(G=a,B=b,custom=None,reassign={},drop=(),pr=False,threshold=.13):
    U=np.zeros(41);U[26:36]=G;U[36:]=B
    if custom:
        for i,v in custom.items():U[i]=v
    P=[];H=[];K=[]
    def add(i,j,u,h,label):
        v=np.zeros(83)
        if i>=0:v[2*i:2*i+2]=-u
        if j>=0:v[2*j:2*j+2]=u
        else:v[-1]=1.
        P.append(v);H.append(h);K.append((i,j,round(np.degrees(np.arctan2(*u[::-1])),3),label))
    for j in range(len(p)):
        if j in drop:continue
        for k,r in enumerate(np.eye(2)):
            add(-1,j,r,spread(U[j]),k)
            add(j,-1,r,spread(U[j]),k)
    for i,j in combinations(range(41),2):
        if i in drop or j in drop:continue
        d=p[j,:2]-p[i,:2]
        if max(abs(d))>1.8:continue
        g,r,k,vec=sat(p[i],p[j])
        if g>threshold:continue
        q=reassign.get((i,j),k)
        if q<0:continue
        u=[ax(U[i]),V(ax(U[i])),ax(U[j]),V(ax(U[j]))][q]
        add(i,j,np.sign(u@d)*u,.5+spread(U[j]-U[i]),q)
    c=np.r_[np.zeros(82),1.]
    T=linprog(c,A_ub=-np.array(P),b_ub=-np.array(H),bounds=[(None,None)]*83,method='highs',options={'threads':1,'presolve':False,'dual_feasibility_tolerance':1e-10,'primal_feasibility_tolerance':1e-10})
    if not T.success:return None if not pr else (None,None,None,None)
    q=np.c_[T.x[:-1].reshape(-1,2),U]
    act=[(K[i],float(-f))for i,f in enumerate(T.ineqlin.marginals) if f< -1e-9]
    return (T.fun,q,act,(P,H,K)) if pr else T.fun

def cyc(w,alpha,beta,debug=False):
 c,s=ax(alpha);d,e=ax(beta);k,r=ax(alpha-beta);h=(c+s)/2;j=(d+e)/2;K=(1+k+r)/2
 N31a=c*(w-3)+s*(w-4)-1.5
 V27=-s*(w-1)+c+1.5
 N31b=(w-4-h-c*V27)/s-2
 V31a=(1+h-s*N31a)/c
 V31b=(1+h-s*N31b)/c
 V40a=V31a+2+K;V40b=V31b+2+K
 X40=d*(w-4)+e*(w-2)-2.5
 V40up=(c*X40-k*j)/e
 N28=c*(w-1)+s*(w-5)-1.5
 V28=(h-s*N28)/c
 V39=V28+4+K
 Y37=(d*(d*(w-5)+e*(w-1)-1.5)-j)/e
 X39a=(e*V40a+k*j)/c+1
 X39b=(e*V40b+k*j)/c+1
 if debug:
  for i,q in [(31,(N31a,N31b,V31a,V31b)),(27,(V27,)),(40,(V40a,V40b,V40up,X40)),(28,(N28,V28)),(39,(V39,X39a,X39b)),(37,(Y37,))]:
   print(i,'actual',np.r_[ax(a)@p[i,:2],V(ax(a))@p[i,:2],ax(b)@p[i,:2],V(ax(b))@p[i,:2]],'calculated',q)
 return np.array([V40up-V40a,V40up-V40b,k*(Y37-1)-r*X39a-V39,k*(Y37-1)-r*X39b-V39])
def lower(G,B):
 r=cyc(0,G,B)
 return -r/(cyc(1,G,B)-r)

def stage(sw=True,G=a,B=math.radians(33.5),omit=38,target=None,R=.065,minswap=.001):
 ar={(29,31):1} if sw else {}
 _,q,z,(A,H,K)=chart(G,B,pr=True,reassign=ar,drop=[omit])
 if sw:
    r=np.zeros(83);r[58:60]=-ax(G);r[62:64]=ax(G)
    A.append(r);H.append(-1+minswap)
 lim=[(v-R,v+R) for v in p[:,:2].ravel()]+([(0.,None)]if target is None else[(target,target)])
 for theta in np.arange(16)*np.pi/8:
    z=ax(theta)
    for i in range(41):
        r=np.zeros(83);r[2*i:2*i+2]=z
        A.append(r);H.append(float(z@p[i,:2])-R*.980)
 T=linprog(np.r_[np.zeros(82),1.],A_ub=-np.array(A),b_ub=-np.array(H)-1e-7,bounds=lim,method='highs',options={'threads':1,'presolve':False,'dual_feasibility_tolerance':1e-10,'primal_feasibility_tolerance':1e-10})
 if not T.success:return None
 Q=p.copy();Q[:,:2]=T.x[:-1].reshape(-1,2);Q[26:36,2]=G;Q[36:,2]=B
 if omit is not None:Q=np.delete(Q,omit,0)
 return T.fun,Q

SAFE=F('6.92669309446880')
def polynomial():
    import sympy as sp
    x,y=sp.symbols('x y')
    P=1+x*x;Q=1+y*y;C=1-x*x;S=2*x;D=1-y*y;E=2*y
    k=C*D+S*E;r=S*D-C*E
    h=(C+S)/2;j=(D+E)/2;K=(P*Q+k+r)/2
    w=sp.Rational(SAFE.numerator,SAFE.denominator);z=sp.Rational(3,2)
    n31=C*(w-3)+S*(w-4)-z*P
    n28=C*(w-1)+S*(w-5)-z*P
    v27=-S*(w-1)+C+z*P
    x40=D*(w-4)+E*(w-2)-sp.Rational(5,2)*Q
    x37=D*(w-5)+E*(w-1)-z*Q
    A=(P**2+h*P-S*n31)*Q+C*(2*P*Q+K)
    B=((5-w)*P**2+2*h*P+C*v27+2*S*P)*Q+C*(2*P*Q+K)
    Z=(h*P-S*n28)*Q+C*(4*P*Q+K)
    pol=[E*t-C*(C*x40*Q-k*j) for t in (A,B)]
    pol.append(E*C*Z*Q**2+E*r*(E*A+C*k*j+C**2*Q**2)-k*C**2*Q*(D*x37-(j+E)*Q))
    return [sp.Poly(q,x,y).clear_denoms(convert=True)[1]for q in pol]
def to_bern(poly,U=F('0.415')):
    # tensor-product Bernstein coefficients; one positive global factor suppressed.
    m,n=map(int,poly.degree_list())
    mc=math.factorial(m);nc=math.factorial(n)
    terms=[(int(i),int(j),int(v)*U.numerator**(i+j)*U.denominator**(m+n-i-j)
        *(mc//math.comb(m,i))*(nc//math.comb(n,j)))for (i,j),v in poly.terms()]
    return tuple(tuple(sum(w*math.comb(k,i)*math.comb(l,j) for i,j,w in terms if i<=k and j<=l)
           for l in range(n+1))for k in range(m+1))
def halves(grid):
    L=[];R=[]
    for row in grid:
        a=[];b=[];v=row
        while v:
            a.append(v[0]<<(len(v)-1));b.append(v[-1]<<(len(v)-1))
            v=[i+j for i,j in zip(v,v[1:])]
        L.append(a);R.append(b[::-1])
    return tuple(zip(*L)),tuple(zip(*R))
def prove_poly():
    polys=polynomial()
    grids=[to_bern(z)for z in polys]
    leaves=[]
    def visit(G,depth=0,ix=0,iy=0):
        if depth%2==0 and iy>ix:leaves.append((ix,iy,depth,3));return
        for i,T in enumerate(G):
            if all(min(z)>0 for z in T):leaves.append((ix,iy,depth,i));return
        assert depth<125 and len(leaves)<50000,('open',depth,ix,iy,len(leaves))
        for bit,V0 in enumerate(zip(*(halves(T)for T in G))):
            if depth%2:visit(V0,depth+1,2*ix+bit,iy)
            else:visit(V0,depth+1,ix,2*iy+bit)
    visit(grids)
    return dict(width=str(SAFE),degrees=[list(map(int,z.degree_list()))for z in polys],
            counts=[sum(k==j for x,y,d,k in leaves)for j in range(4)],
            leaves=len(leaves),max_depth=max(d for x,y,d,k in leaves),certificate=leaves)

# Physical implication of the abstract support system.
RA=F('0.065')
def corners():
    k=F('6.926693094468808')/2
    P=[(F(r[0])+k,F(r[1])+k)for r in raw]
    assert all(F(r[2])==0 for r in raw[:26])
    assert P[38][1]+RA<F('5.033')
    railsX=[[0,3,5],[22,18,13],[24,20,16,11],[25,23,19,15,10]]
    railsY=[[22,21,20,19],[14,13,12,11,10],[18,17,16,15],[24,23]]
    for axis,rr in enumerate([railsX,railsY]):
        for chain in rr:
            for i,j in zip(chain,chain[1:]):
                assert P[j][axis]-P[i][axis]>2*RA and abs(P[j][1-axis]-P[i][1-axis])+2*RA<1
    # Basis codes: 1=+x,2=+y,3=N,4=V,5=X,6=Y.
    claims=[
      (31,30,[3]),(30,27,[3]),(26,27,[4]),(28,26,[3]),
      (31,33,[4]),(33,35,[4]),(28,29,[4]),(29,30,[4]),(30,32,[4]),(32,34,[4]),
      (40,39,[5]),(39,38,[5]),(37,36,[5]),(39,37,[6]),
      (5,31,[2,3]),(30,22,[3,2]),(38,24,[5,1]),(8,26,[4]),(27,18,[2]),
      (26,14,[3]),(36,25,[5]),(35,40,[4,6]),(34,39,[4,6])]
    def sample(l,h):
        for i in range(l,h):
            u=F(2*i+1,2000)
            yield ((1-u*u)/(1+u*u),2*u/(1+u*u))
    A=list(sample(304,349));B=list(sample(248,304))
    one=F(1);zero=F(0)
    def group(i):return 1 if i<26 else (3 if i<36 else 5)
    keys={1:[(one,zero)],3:A,5:B}
    def possible(i,j,code):
        q=abs(code);f=q if q%2 else q-1
        dx=P[j][0]-P[i][0];dy=P[j][1]-P[i][1]
        if q%2==0:dx,dy=dy,-dx
        if code<0:dx,dy=-dx,-dy
        R=F('0.001')if f!=1 else F(0)
        # Basis changes by <=2*0.0005 per interval. Maximize nominal projection
        # and add L1 rotation allowance plus independent center perturbations.
        return max(c*dx+s*dy for c,s in keys[f])+R*(abs(dx)+abs(dy))+2*RA
    checks=[]
    for i,j,allow in claims:
        gi,gj=group(i),group(j);axes={gi,gi+1,gj,gj+1}
        h=F(1)
        if min(gi,gj)==1:
            h=(1+min(c+s for c,s in keys[max(gi,gj)]))/2-F('0.001')
        worst=max(possible(i,j,z)-h for code in axes for z in (code,-code)if z not in allow)
        assert worst<0,(i,j,float(worst))
        info=dict(edge=[i,j],allow=allow,other_shortfall=float(-worst))
        if allow==[4,6]:
            bound=possible(i,j,3)
            assert bound<0
            info['N_upper']=float(bound)
        checks.append(info)
    # Continuous auxiliary branch bounds over every half-angle subinterval.
    dz=F('0.001')
    alt5=min(2+(c+dz)*(6-SAFE)+(s+dz)*(5-SAFE)for c,s in A)
    alt30=max(SAFE-4-3*(c-dz)-2*(s-dz)+2*(s+dz)*(c+dz)-(s-dz)**2 for c,s in A)
    alt38=max(F(1,2)-(d-dz)*(d+e-2*dz)/2+(e+dz)*(F('7.033')-SAFE)for d,e in B)
    assert alt5>0 and alt30<0 and alt38<0
    return dict(angle_half_tan=[[.304,.349],[.248,.304]],radius=float(RA),railsX=railsX,railsY=railsY,
       constraints=checks,alt5_gap=float(alt5),alt30_margin=float(-alt30),alt38_margin=float(-alt38))

from .entry import deny
from autoresearch.temp8.dotty_1.n115_material_transport.transport import routes,exact
def physical(f,width,sw,omitted):
    rr=[tuple(row[k]for k in ('x','y','angle'))for row in csv.DictReader(f.open())]
    n=len(rr);assert n==41-int(omitted)
    parsed=routes(n,rr)
    assert all(v['side'] and v['reason']=='ok'for v in parsed.values())
    Q=np.array(rr,float);Q[:,:2]+=width/2
    P0=np.delete(p,38,axis=0) if omitted else p
    travel=np.linalg.norm(Q[:,:2]-P0[:,:2],axis=1).max();assert travel<.065
    assert np.max(abs(Q[:26,2]))<1e-14 and np.max(abs(Q[26:36,2]-a))<1e-14
    assert np.max(abs(Q[36:,2]-np.deg2rad(33.5)))<1e-14
    d=.5*(abs(np.cos(Q[:,2]))+abs(np.sin(Q[:,2])))
    wall=min((Q[:,:2]-d[:,None]).min(),(width-Q[:,:2]-d[:,None]).min())
    gaps=[sat(Q[i],Q[j])[0]for i,j in combinations(range(n),2)]
    assert wall>9e-8 and min(gaps)>9e-8
    pair=sat(Q[29],Q[31])[3][:2]
    assert pair[int(sw)]>9e-8 and pair[1-int(sw)]<-.001
    g=dict(csv=f.name,sha=hashlib.sha256(f.read_bytes()).hexdigest(),assigned_width=width,
      verified=parsed,pairs=len(gaps),minimum_gap=float(min(gaps)),minimum_wall=float(wall),
      max_motion=float(travel),gap_N_V=pair.tolist(),labels=[i for i in range(41)if not omitted or i!=38])
    if omitted:
        assert width<W
        g['entry']=deny(f,width)
    else:assert width>L
    return g
def trial(d,verify):
    f=d/'receipt.json'
    if not verify:d.mkdir(parents=True,exist_ok=True)
    else:prev=json.loads(f.read_text())
    cuts=prove_poly();areas=corners()
    base=routes(41,raw)
    assert all(v['side'] and abs(float(v['side'])-L)<1e-12 for v in base.values())
    arms={}
    for sw in (False,True):
        for omit in (38,None):
            k=('swap' if sw else 'held')+('_40' if omit else '_41')
            if not verify:
                width,q=stage(sw=sw,omit=omit)
                r=exact(q,width,d,k[:-3]);assert r['side'] and r['center_expansion']==0
            else:
                width=prev['arms'][k]['assigned_width']
            g=physical(d/(k+'.csv'),width,sw,omit is not None)
            print(k,width,g['verified']['decimal']['side'],g['gap_N_V'],g['max_motion'])
            if omit:print('entry',g['entry'].get('arcs',0),'disk',g['entry']['disk'])
            arms[k]=g
    out=dict(source_sha=SOURCE,baseline=base,gate=W,alpha_deg=math.degrees(a),
       beta_deg=math.degrees(b),beta_control=33.5,baseline_load=lower(a,b)[:3].tolist(),
       bernstein=cuts,physical_domain=areas,arms=arms,offer=False)
    if verify:
        for k,r in arms.items():
            for item in ('sha','verified','entry'):
                assert json.loads(json.dumps(r.get(item)))==prev['arms'][k].get(item)
        assert prev['bernstein']==json.loads(json.dumps(cuts))
        assert prev['physical_domain']==areas
    else:f.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('bernstein',cuts['counts'],'cpu',time.process_time())
if __name__=='__main__':
    import warnings
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options detected')
        trial(Path(sys.argv[1]),'--verify'in sys.argv)

