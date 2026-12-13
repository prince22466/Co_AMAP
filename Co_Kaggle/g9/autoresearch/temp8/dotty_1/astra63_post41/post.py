"""n41 switched transverse link, unrestricted bearings for its two endpoints."""
from pathlib import Path
from fractions import Fraction as F
import csv,math,time,json,hashlib,sys,functools,collections
HERE=Path(__file__).resolve().parent
S13=HERE.parents[1]/'submission_13.csv'
if not S13.is_file():S13=HERE.parents[3]/'submissions'/'submission_13.csv'
HASH='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616'
W=F('6.92670')
L=F('6.926693094468808')
G=F('6.921693094468808')
a0,a1=F('.304'),F('.354')
b0,b1=F('.248'),F('.304')
R=F('.10');xmin=F('1.39')
Q=F('.264');Q2=F('.326');RUN=F('.570');STEP=F('2.906')
def source():
    assert hashlib.sha256(S13.read_bytes()).hexdigest()==HASH
    p=[]
    with S13.open()as f:
        for r in csv.DictReader(f):
            if r['n']=='41':
                assert int(r['square_id'])==len(p)
                p.append((F(r['x'])+L/2,F(r['y'])+L/2,F(r['angle'])))
                if len(p)==41:break
    assert len(p)==41
    return p
P=source()
@functools.lru_cache(maxsize=40000)
def UV(t):return (1-t*t)/(1+t*t),2*t/(1+t*t)
half=F(1,2)
@functools.lru_cache(maxsize=40000)
def ends(x,y,q):
    # Ordered edge joining an axis-bearing to a free square.
    c,s=UV(x);C,S=UV(y);h=(1+min(c+s,C+S))/2
    return min(h,(h-q*S)/c,(h-q*c)/S)
def middle(x,y,z,w):
    c,s=UV(x);C,S=UV(y);d,e=UV(z);D,E=UV(w)
    # Minimum angular distance, modulo pi/2. For folded absolute angles t,u,
    # even opposite signs have distance >= |t-u|.
    lower=F(1)
    if x>w:lower=(1+c*D+s*E+s*D-c*E)/2
    if z>y:lower=(1+d*C+e*S+e*C-d*S)/2
    # Cover all V-like axes for |N|<=1. Also all N-like axes when |N|<=.8.
    vn=min((lower-S)/c,(lower-E)/d)
    nn=min((lower-F('.8')*c)/S,(lower-F('.8')*d)/E)
    return max(RUN,min(vn,nn))
def inner():
    leaves=[];m=F(99)
    def visit(x,y,z,w,i=0,j=0,k=0):
        nonlocal m
        r=ends(x,y,Q)+ends(z,w,Q2)+middle(x,y,z,w)
        if r>=STEP:
            m=min(m,r);leaves.append((i,j,k));return
        assert k<30 and len(leaves)<90000,(i,j,k,float(r))
        if k%2==0:
            t=(x+y)/2
            visit(x,t,z,w,2*i,j,k+1);visit(t,y,z,w,2*i+1,j,k+1)
        else:
            t=(z+w)/2
            visit(x,y,z,t,i,2*j,k+1);visit(x,y,t,w,i,2*j+1,k+1)
    visit(F(0),F('.414214'),F(0),F('.414214'))
    return dict(leaves=len(leaves),max_depth=max(k for i,j,k in leaves),min_lower=float(m),
                trace_sha=hashlib.sha256(json.dumps(leaves).encode()).hexdigest())
def outer():
    # The putative free vertical run between #26 and #32 is 3 minus
    # Delta, Delta >= 5 + c F(beta) + s G(beta). dDelta/dalpha<0.
    c,s=UV(a1)
    Dm=F(99);Dmarg=F(99)
    n=2240
    for i in range(n):
        d,e=UV(b0+(b1-b0)*i/n);D,E=UV(b0+(b1-b0)*(i+1)/n)
        # d>=D, e<=E
        y=((d*(d*(W-5)+E*(W-1)-F(3,2)))-(D+e)/2)/e
        A=1+(D-E)/2-(y-1+E*xmin)/D
        B=(D+e)/2-(W-1-xmin)
        Bmax=(d+E)/2-(W-1-xmin)
        assert y>1 and A<0 and B<=Bmax<0
        # F>=A, G<=Bmax. Since sine increases and cosine decreases:
        der=-s*A+c*Bmax
        assert der<0
        Dmarg=min(Dmarg,-der)
        Dm=min(Dm,5+c*A+s*B)
    assert 3-Dm<STEP
    return dict(leaves=n,delta_lower=float(Dm),derivative_max=-float(Dmarg),
             run_upper=float(3-Dm),contradiction=float(STEP-3+Dm))

def roles():
    # 1=x, 2=y, 3=N, 4=V, 5=X, 6=Y.
    axis=[8,25,23,19,15,10];bottom=[26,32,34];top=[36,37,39];free=[27,30]
    assert all(P[i][2]==0 for i in axis)
    assert P[39][0]-R>xmin
    rail=[25,23,19,15,10]
    for i,j in zip(rail,rail[1:]):
        assert P[j][0]-P[i][0]>2*R and abs(P[j][1]-P[i][1])+2*R<1
    # Interval bounds for all admissible support angles and co-moving centers.
    def sample(l,h):
        return [UV(F(2*i+1,2000))for i in range(l,h)]
    A=sample(304,354);B=sample(248,304)
    def group(i):
        assert i in axis+bottom+top
        return 1 if i in axis else (3 if i in bottom else 5)
    keys={1:[(F(1),F(0))],3:A,5:B}
    def upper(i,j,code):
        q=abs(code);f=q if q%2 else q-1
        dx=P[j][0]-P[i][0];dy=P[j][1]-P[i][1]
        if q%2==0:dx,dy=dy,-dx
        if code<0:dx,dy=-dx,-dy
        e=F('0.001')if f!=1 else F(0)
        return max(c*dx+s*dy for c,s in keys[f])+e*(abs(dx)+abs(dy))+2*R
    checks=[]
    for i,j,allow in [(8,26,[4]),(32,34,[4]),(34,39,[4,6]),(39,37,[6]),(37,36,[5]),(36,25,[5])]:
        gi,gj=group(i),group(j);axes={gi,gi+1,gj,gj+1}
        h=F(1)
        if min(gi,gj)==1:
            h=(1+min(c+s for c,s in keys[max(gi,gj)]))/2-F('0.001')
        worst=max(upper(i,j,z)-h for code in axes for z in (code,-code)if z not in allow)
        assert worst<0,(i,j,float(worst))
        info=dict(edge=[i,j],allow=allow,other_shortfall=float(-worst))
        if allow==[4,6]:
            bound=upper(i,j,3)
            assert bound<0
            info['N_upper']=float(bound)
        checks.append(info)
    bounds=[]
    for i,j,q in [(26,27,Q),(30,32,Q2),(27,30,None)]:
        dn=max(upper(i,j,3),upper(i,j,-3));dv=-upper(i,j,-4)
        assert dv>0
        if q is not None:assert dn<q
        else:assert dv>RUN
        bounds.append(dict(edge=[i,j],N_abs_max=float(dn),V_min=float(dv)))
    return dict(radius=float(R),upright=axis,lower=bottom,upper=top,free_angles=free,free_sites=27,
                checks=checks,bounds=bounds,x39_min=float(P[39][0]-R))

def control(d,replay):
    from autoresearch.temp8.dotty_1.n115_material_transport.transport import routes,exact
    import numpy as np
    # In isolation, both transitions really can fit inside the stated budget.
    n=float(P[26][2]);n=(n+math.pi/4)%(math.pi/2)-math.pi/4
    N=np.array([math.cos(n),math.sin(n)]);V=N[::-1]*[-1,1]
    ids=[27,29,30,31]
    q=np.array([[float(v)for v in P[i]] for i in ids]);q[:,2]=n
    q0=q.copy()
    q[:,:2]+=np.array([[-.001,-.087],[-.002,-.006],[.002,.087],[.001,.006]])@np.array([N,V])
    if not replay:
        a=exact(q,float(G),d,'detached');assert a['center_expansion']==0
    f=d/'detached_4.csv'
    with f.open()as fp:r=[tuple(t[k]for k in ('x','y','angle'))for t in csv.DictReader(fp)]
    assert len(r)==4
    check=routes(4,r)
    assert all(v['side'] and v['reason']=='ok'for v in check.values())
    a=np.asarray(r,float);a[:,:2]+=float(G)/2
    assert np.max(abs(a-q))<1e-12
    h=(abs(N[0])+abs(N[1]))/2
    wall=min(a[:,:2].min(),float(G)-a[:,:2].max())-h
    assert wall>0
    travel=np.linalg.norm(a[:,:2]-q0[:,:2],axis=1).max()
    assert travel<.10
    gaps=[]
    for i in range(4):
        for j in range(i+1,4):
            x=a[j,:2]-a[i,:2];u=float(x@N);v=float(x@V)
            if (i,j)in [(0,2),(1,3)]:assert abs(u)<.998 and v>1
            g=max(abs(u),abs(v))-1
            assert g>.0009
            gaps.append(dict(edge=[ids[i],ids[j]],dN=u,dV=v,gap=g))
    return dict(control_only=True,actual_count=4,sha=hashlib.sha256(f.read_bytes()).hexdigest(),
              labels=ids,gaps=gaps,max_motion=float(travel),wall_gap=float(wall),routes=check)
def run(d,replay):
    if not replay:d.mkdir(parents=True,exist_ok=True)
    obj=dict(source=HASH,S13=str(L),material=str(G),wall_box=str(W),role_checks=roles(),
         outer=outer(),inner=inner(),gate_v=float(STEP),no_score=True)
    f=d/'receipt.json'
    if replay:
        prev=json.loads(f.read_text())
        assert all(obj[k]==prev[k] for k in obj)
    if '--certificate-only'not in sys.argv:
        obj['control']=control(d,replay)
        if replay:
            assert all(prev['control'][k]==obj['control'][k] for k in ['sha','routes'])
        else:
            f.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
        print('detached only',obj['control']['actual_count'],obj['control']['max_motion'])
    print('outer',obj['outer'],'inner',obj['inner'],'CPU',time.process_time())
if __name__=='__main__':run(Path(sys.argv[1]),'--verify'in sys.argv)

