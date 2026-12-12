"""S13 n39: lower elbow obstruction, upper carrier turn, arclength-free re-entry certificate."""
from pathlib import Path
from fractions import Fraction as F
import csv,math,json,sys,time,hashlib,warnings
import numpy as np
from itertools import combinations
from scipy.optimize import linprog,brentq
from autoresearch.temp8.dotty_1.n115_material_transport.transport import routes,wrap,exact
ROOT=Path(__file__).resolve().parent
SPEC=json.loads((ROOT/'scope.json').read_text())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def save(f,x):f.write_text(json.dumps(x,indent=2,allow_nan=False,default=lambda t:t.tolist())+'\n')
def baseline():
    for path in [ROOT.parents[1]/'submission_13.csv',ROOT.parents[3]/'submissions'/'submission_13.csv']:
        if path.is_file():break
    assert sha(path)==SPEC['sha']
    raw=[]
    for r in csv.DictReader(path.open()):
        if r['n']=='39':
            assert int(r['square_id'])==len(raw)
            raw.append(tuple(r[k]for k in ('x','y','angle')))
        if len(raw)==39:break
    return raw
raw=baseline()
p=np.asarray(raw,float);t=wrap(p[:,2]);p[:,2]=t
h=.5*(np.cos(t)+abs(np.sin(t)))
p[:,:2]-=np.min(p[:,:2]-h[:,None],axis=0)
L=float((p[:,:2]+h[:,None]).max())
assert abs(L-6.810722083068654)<1e-14 and np.all(abs(t[:24])<1e-12)
assert np.all(abs(t[24:32]-t[24])<1e-12)and np.all(abs(t[32:]-t[32])<1e-12)

def fracprint(x,places=30):
    m=x.numerator*10**places//x.denominator
    return str(m//10**places)+'.'+str(m%10**places).zfill(places)

def algebra():
    # f(t)=3+N/D with t=tan(angle/2), f' = 8t P/D².
    def P(z):return -2+4*z+6*z*z-z**3-z**5
    def N(z):return 4+8*z+8*z**3
    def D(z):return 1+2*z+2*z*z-2*z**3+z**4
    def identity(z):
        return (8+24*z*z)*D(z)-N(z)*(2+4*z-6*z*z+4*z**3)==8*z*P(z)
    assert all(identity(z)for z in range(7)) # polynomial degree <=6
    # P' = 4+12t-3t²-5t⁴ >=4+4t on [0,1].
    lo,hi=F(0),F(1)
    for it in range(170):
        m=(lo+hi)/2
        if P(m)<0:lo=m
        else:hi=m
    assert P(lo)<0<P(hi)
    lower=3+N(lo)/(1+2*hi+2*hi**2-2*lo**3+hi**4)
    upper=3+N(hi)/(1+2*lo+2*lo**2-2*hi**3+lo**4)
    assert upper-lower<F(1,10**40)
    assert lower>F('6.81072208306864885169777944435175')
    assert upper<F('6.81072208306864885169777944435176')
    return dict(angle_degrees=math.degrees(2*math.atan(float(lo))),t_floor=fracprint(lo,43),
                minimum_floor=fracprint(lower,40),minimum_upper=fracprint(upper+F(1,10**40),40),
                nominal_minus_lower=float(F('6.810722083068654')-lower))

def trig(degree):
    # Positive sine and cosine on [0,pi/2]. Taylor with pi below true pi
    # by <1e-20; widen both endpoints by 1e-16 for truncation and pi.
    x=F('3.14159265358979323846')*F(degree)/180
    z=F(1);c=F(0);s=F(0)
    for k in range(25):
        if k%4==0:c+=z
        elif k%4==1:s+=z
        elif k%4==2:c-=z
        else:s-=z
        z*=x/(k+1)
    e=F('0.0000000000000001')
    assert abs(z)<e/2
    return (c-e,c+e),(s-e,s+e)

def neighborhood():
    L0=F('6.810722083068654');W0=L0-F('.005001')
    # All relevant upright support rails are at exact walls to source precision.
    p0=[(F(r[0])+L0/2,F(r[1])+L0/2) for r in raw]
    R=F('.19')
    for i,j,k in [(17,19,0),(11,12,1),(6,2,0),(6,5,1),(5,4,1)]:
        assert F(raw[i][2])==F(raw[j][2])==0
        assert p0[j][k]-p0[i][k]>2*R and abs(p0[j][1-k]-p0[i][1-k])+2*R<1
    # Corners (2,1) and (w-1,2) are inside respective #19 and #12
    # by the rail bounds plus these opposite-side checks.
    assert p0[19][0]+R<F('2.5')and p0[19][1]+R<F('1.5')
    assert p0[12][0]-R>L0-F('1.5')and p0[12][1]+R<F('2.5')
    ux=p0[6][0]-p0[34][0];uy=p0[6][1]-p0[34][1]
    assert 0<ux-2*R<ux+2*R<1 and uy-2*R>0
    (cl,_),(_,sh)=trig(40)
    (_,ch),(sl,_)=trig(35)
    (cm,_),(_,sm)=trig('2.5')
    r0=(cm-sm)/2
    D=[]
    arms=[(37,36,35,34),(32,34)]
    for k,ids in enumerate(arms):
        prev=None
        for i in ids:
            x,y=p0[i]
            if k:X,Y,Z=y-2,W0-1-x,L0-1-x
            else:X,Y,Z=x-2,y-1,y-1
            assert X>0 and Z>=Y>0
            tang=max(sh*X-cl*Y,ch*Z-sl*X)+R
            assert tang<r0
            if prev is None:forward=cl*X+sl*Y-R
            else:
                xx,yy=prev;dx,dy=(x-xx,y-yy)if k==0 else(y-yy,xx-x)
                forward=min(cl*dx,ch*dx)+min(sl*dy,sh*dy)-2*R
            assert forward>0
            prev=(x,y)
            D.append(dict(arm=k,label=i,max_abs_tangent=float(tang),min_forward=float(forward)))
    (c7,_),(_,s7)=trig('7.5')
    e=2*s7*(F('.44')-(c7-s7)/2)
    assert F(0)<e<F('.0025')
    assert F('1.414214')**2>2 and F('1.73205')**2<3
    loss=F('.0025')*2*F('1.414214')/(1+F('1.73205')/4)
    assert F('6.81072208306864885')-loss>F('6.805722083068654')
    alt=4+(4-3*F('.0025'))/F('1.414214')
    assert alt>L0
    return dict(centers_radius=float(R),angles=[35,40],local_strip_lower=float(r0),
      local_positions=D,top_dx=[float(ux-2*R),float(ux+2*R)],top_dy_min=float(uy-2*R),
      expanded_angles=[30,45],expanded_strip=.44,per_hinge_loss_bound=float(e),
      width_loss_bound=float(loss),material_lower=float(F('6.81072208306864885')-loss),
      alternate_material_lower=float(alt))

def polygon(q,w):
    corners=.5*np.array([[-1,-1],[-1,1],[1,1],[1,-1]])
    u=np.stack((np.cos(q[:,2]),np.sin(q[:,2])),axis=1)
    axes=np.stack((u,u[:,::-1]*[-1,1]),axis=1);pts=q[:,None,:2]+corners@axes
    i,j=np.triu_indices(len(q),1)
    A=np.concatenate((axes[i],axes[j]),axis=1).transpose(0,2,1)
    a=pts[i]@A;b=pts[j]@A
    sep=np.maximum(a.min(1)-b.max(1),b.min(1)-a.max(1)).max(1)
    span=(pts.max((0,1))-pts.min((0,1))).max()
    return dict(SAT=sep.min(),all_pairs=len(sep),wall=(w-span)/2,span=span)




W=L-.005001
def chart(a,b,flag=False,drop=(),margin=.3):
    th=np.zeros(39);th[24:32]=a;th[32:]=b
    u=np.c_[np.cos(th),np.sin(th)]
    R=[];H=[];Z=[]
    def add(x,y,z,h,k):
        row=np.zeros(79)
        if x>=0:row[2*x:2*x+2]=-z
        if y>=0:row[2*y:2*y+2]=z
        if y==-1:row[-1]=1.
        R.append(row);H.append(h);Z.append((x,y,k,round(float(np.degrees(np.arctan2(z[1],z[0]))),4)))
    for x in range(39):
        if x in drop:continue
        for k,r in enumerate(np.eye(2)):
            d=.5*abs(u[x]).sum()
            add(-1,x,r,d,k);add(x,-1,r,d,k)
    for x,y in combinations(range(39),2):
        if x in drop or y in drop:continue
        d=p[y,:2]-p[x,:2]
        if max(abs(d))>1.5:continue
        D=u[[x,y]];U=np.r_[D,D[:,::-1]*[-1,1]]
        rel=th[x]-th[y];h=.5*(1+abs(np.sin(rel))+abs(np.cos(rel)))
        v=U@d
        k=int(np.argmax(abs(v)))
        if abs(v[k])-h>margin:continue
        add(x,y,U[k]*np.sign(v[k]),h,k)
    A=np.array(R);rhs=np.array(H)
    res=linprog(np.r_[np.zeros(78),1.],A_ub=-A,b_ub=-rhs,bounds=[(None,None)]*78+[(0,None)],method='highs',options={'threads':1,'presolve':False,'dual_feasibility_tolerance':1e-10,'primal_feasibility_tolerance':1e-10})
    if flag:return res,A,rhs,Z
    return res.fun
a,b=t[24],t[32]

def other(A,B):
 c,s,C,D=np.cos(A),np.sin(A),np.cos(B),np.sin(B)
 d=A-B;co=np.cos(d);si=np.sin(d)
 h=.5*(1+co+abs(si))
 return (2+.5*(c+s)+c*(2+h+co*(2*C+D+.5)+si*(4*D+C+.5))+s*(c+s+3.5))/(1+s*c+c*si*D)

def make38():
 alpha=np.deg2rad(44.4)
 ret,A,rhs,Z=chart(alpha,b,flag=True)
 assert ret.success
 xw=ret.x[-1]
 q0=p.copy();q0[24:32,2]=alpha
 k=np.zeros(len(Z))
 for z,(i,j,v,g0)in enumerate(Z):
  if i==34 or j==34:
   if i<0 or j<0:k[z]=rhs[z]
   elif (i==34 and v%2==0)or(j==34 and v%2==1):k[z]=.5
   else:k[z]=rhs[z]-.5
 M=np.c_[A,k]
 shiftlim=.07
 lim=[(v-shiftlim,v+shiftlim)for v in p[:,:2].ravel()]+[(W,W),(0.,1.)]
 sol=linprog(np.r_[np.zeros(79),1.],A_ub=-M,b_ub=-rhs-2e-7,bounds=lim,method='highs',options={'threads':1,'presolve':False,'dual_feasibility_tolerance':1e-10,'primal_feasibility_tolerance':1e-10})
 assert sol.success
 q0[:,:2]=sol.x[:-2].reshape(39,2)
 ids=np.setdiff1d(np.arange(39),[34])
 return ids,q0[ids],q0[34],1-sol.fun

def entry_check(x,z,m,width):
    """Independently project the subunit gauge against each saved hard unit."""
    def sat(u,v):
        c,s=math.cos(u[2]),math.sin(u[2]);d,e=math.cos(v[2]),math.sin(v[2])
        A=np.array([[c,s],[-s,c],[d,e],[-e,d]])
        g=np.array([[-.5,-.5],[-.5,.5],[.5,.5],[.5,-.5]])
        pu=(u[:2]+g@A[:2])@A.T; pv=(v[:2]+m*g@A[2:])@A.T
        return float(np.maximum(pu.min(0)-pv.max(0),pv.min(0)-pu.max(0)).max())
    dif=np.array([sat(row,z)for row in x])
    h=m*.5*(abs(math.cos(z[2]))+abs(math.sin(z[2])))
    edge=min(min(z[:2])-h,width-max(z[:2])-h)
    return dict(gauge_side=m,center=z[:2],angle=z[2],unit_pairs=len(dif),SAT_gap=dif.min(),wall_gap=edge,
                closest_indices=np.argsort(dif)[:7],gaps=dif[np.argsort(dif)[:7]])

# Integer aperture certificate. Centers in nanos, normals in nanos.
S=10**9; CUT=988490000; GW=6805722084; LOSS=600
D90=90*2**18
def hole(T):
    T=np.asarray(T,float)
    ordered=sorted([(int(round(x*S)),int(round(y*S)),int(round(math.cos(z)*S)),int(round(math.sin(z)*S)))for x,y,z in T],key=lambda t:(t[0]/S-4.8)**2+(t[1]/S-3.1)**2)
    allxy=[(x,y)for x,y,c,s in ordered]
    def split(box):
        x1,x2,y1,y2=box
        if x2-x1>=y2-y1:
            m=(x1+x2)//2
            return [(x1,m,y1,y2),(m,x2,y1,y2)]
        m=(y1+y2)//2
        return [(x1,x2,y1,m),(x1,x2,m,y2)]
    disk=((S+CUT)//2-LOSS)**2
    outer=[0];small=[]
    def disks(box,d):
        x1,x2,y1,y2=box
        if any(max(abs(x1-x),abs(x2-x))**2+max(abs(y1-y),abs(y2-y))**2<disk for x,y in allxy):
            outer[0]+=1;return
        if d>=14:small.append(box);return
        for z in split(box):disks(z,d+1)
    disks((CUT//2-4000,GW-CUT//2+4000,CUT//2-4000,GW-CUT//2+4000),0)
    root=(min(b[0]for b in small),max(b[1]for b in small),min(b[2]for b in small),max(b[3]for b in small))
    candidates=[(x,y,c,s)for x,y,c,s in ordered if root[0]-2*S<x<root[1]+2*S and root[2]-2*S<y<root[3]+2*S]
    def arc(lo,hi):
        phi=(lo+hi)*math.pi/(4*D90);a=round(S*math.cos(phi));b=round(S*math.sin(phi))
        den=4*113*D90;m=CUT*den//(den+355*(hi-lo))
        cl=[]
        for x,y,c,s in candidates:
            M=abs(a*c+b*s)+abs(a*s-b*c)
            z=(S*S*S+m*M)//(2*S)-LOSS*S
            u=(S*S*m+S*M)//(2*S)-LOSS*S
            lines=[]
            for k,l,r in ((c,s,z),(-s,c,z),(a,b,u),(-b,a,u)):
                for sign in (-1,1):
                    i,j=sign*k,sign*l
                    lines.append((i,j,r+i*x+j*y))
            cl.append(lines)
        cnt=0
        def rec(box,live,d):
            nonlocal cnt
            x1,x2,y1,y2=box
            rem=[]
            for idx in live:
                good=False;bad=True
                for a,b,q in cl[idx]:
                    xa,xb=(x1,x2)if a>0 else(x2,x1)
                    ya,yb=(y1,y2)if b>0 else(y2,y1)
                    if a*xb+b*yb>=q:bad=False
                    if a*xa+b*ya>=q:good=True;break
                if bad:cnt+=1;return True
                if not good:rem.append(idx)
            if not rem or d>=36 or cnt>1200:return False
            for z in split(box):
                if not rec(z,rem,d+1):return False
            return True
        closed=rec(root,range(len(cl)),0)
        return closed,cnt,m
    arcs=[]
    def divide(lo,hi):
        closed,n,m=arc(lo,hi)
        if closed:
            arcs.append(dict(low=lo,high=hi,contained=m,leaves=n));return
        assert hi-lo>90,('unclosed',lo*90/D90,hi*90/D90)
        z=(lo+hi)//2
        divide(lo,z);divide(z,hi)
    divide(0,D90)
    return dict(angle_scale=D90,side=CUT,outer_leaves=outer[0],merged_boxes=len(small),center_bounds=root,
                angle_intervals=arcs,inner_leaves=sum(r['leaves']for r in arcs))

def profile():
    threshold=brentq(lambda alpha:other(alpha,b)-W,a,np.pi/4)
    changed=math.radians(44.4)
    return dict(held_angles=np.rad2deg([a,b]),held_selector=chart(a,b),
                companion_alone_width=other(a,b),companion_gate_degrees=math.degrees(threshold),
                companion_threshold_LP38=chart(threshold,b,drop=[34]),trial_angle_degrees=44.4,
                trial_signed_38=chart(changed,b,drop=[34]),trial_signed_39=chart(changed,b))

def saved(D,rec):
    f=D/rec['changed']['csv']
    assert sha(f)==rec['changed']['sha256']
    T=np.loadtxt(f,delimiter=',',skiprows=1,usecols=(3,4,5))
    assert len(T)==38
    T[:,:2]+=W/2
    return T
def run(D,replay=False):
    D.mkdir(parents=True,exist_ok=True)
    algebraic=algebra();local=neighborhood()
    if replay:
        rec=json.loads((D/'receipt.json').read_text())
        assert rec['algebra']==algebraic and rec['scope']==local
    else:
        ids,T,tip,width=make38()
        e=exact(T,W,D,'rotated')
        assert e['side'] and e['side']<SPEC['gate'] and e['center_expansion']==0
        rec=dict(changed=e,labels=ids,source_sha=SPEC['sha'],scope_sha=sha(ROOT/'scope.json'),
                 admitted=routes(39,raw),algebra=algebraic,scope=local,selector=profile(),
                 diagnostic_tip=tip,LP_gauge=width,actual_count=38,score=False)
    T=saved(D,rec);ptr=np.array(rec['diagnostic_tip'])
    geom=polygon(T,SPEC['gate'])
    assert geom['SAT']>1e-8 and 0<=geom['wall']<2e-6
    half=.5*(abs(np.cos(T[:,2]))+abs(np.sin(T[:,2])))
    lower=(T[:,:2]-half[:,None]).min(0)
    upper=(T[:,:2]+half[:,None]).max(0)
    assert lower.min()>0 and upper.max()<SPEC['gate']
    assert max(lower.max(),SPEC['gate']-upper.min())<3e-6
    geom.update(left_bottom_min=lower,right_top_max=upper)
    gauge=entry_check(T,ptr,.98847,SPEC['gate']);assert min(gauge['SAT_gap'],gauge['wall_gap'])>0
    gauge['closest_labels']=np.array(rec['labels'])[gauge['closest_indices']]
    proof=hole(T)
    if not replay:
        rec.update(gauge=gauge,stored=geom)
        save(D/'receipt.json',rec)
        save(D/'entry_certificate.json',proof)
    else:
        assert json.loads(json.dumps(proof))==json.loads((D/'entry_certificate.json').read_text())
        assert rec['admitted']==routes(39,raw)
        assert np.isclose(rec['gauge']['SAT_gap'],gauge['SAT_gap'])
    print(rec['selector']);print(algebraic)
    print(geom,gauge)
    print('angle arcs',len(proof['angle_intervals']),'outer',proof['outer_leaves'],'inner',proof['inner_leaves'],'cpu',time.process_time())

if __name__=='__main__':
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options detected')
        run(Path(sys.argv[1]),'--verify'in sys.argv)

