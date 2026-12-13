"""Prescribed shallow double-tail bridge bypassing one disconnected high-angle cut."""
import argparse, itertools as it, math, json, time
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.spatial import ConvexHull
from ..n74.transversal import Build, continuous_from_receipt, mathematical_controls, pilots
from ..experiment import routes
from ..score import polish
from ...insert_configuration import Overlay, rectangles

L=F(449,50);k=8;h=L/9+F(1,1000000);phi=(L-7*h)/2
P=np.array([float(phi+h*i) for i in range(k)])
high_angle=np.pi/4
frac=F(4,125);cs=(1-frac**2)/(1+frac**2);ss=2*frac/(1+frac**2)
angle=2*math.atan(float(frac));hw=(cs+ss)/2;prod=cs*ss
shallowX=(cs+ss-h)/prod;shallowY=1/cs
den=10**30;rl=F(math.isqrt(2*den*den),den);rhi=rl+F(1,den)
assert rl**2<2<rhi**2
cmin=2*(rl-h);cmax=2*(rhi-h)
cpad=F(1,500000);splitpad=F(1,400000)
assert L*8-61-13*cmin>max(shallowX-1,shallowY-1)
def model_profile(mode,pos,rng,repeat,side):
    B=Build();b=[B.var(0 if i==pos-1 and mode=='x' else 1,0 if i==pos-1 and mode=='x' else 4,True) for i in range(7)]
    a=[B.var(0,1 if j in (0,k-1) else 2,True) for j in range(k)];m=[B.var(0,4,True) for _ in range(k)]
    f=[B.var(0,4) for _ in range(7)]
    q=B.var(.06,float(shallowX)-.06) if mode=='x' else None
    d=float(L-k);c=float((cmin+cmax)/2);T=float(shallowX if mode=='x' else shallowY)
    extra=float(cpad*side);sl=(k*d+4-13*c-T-extra)/k
    B.row({i:1 for i in m},l=4,h=4);B.row({i:1 for i in a},l=side,h=side)
    B.row({**{i:1 for i in a},**{i:1 for i in b}},l=13,h=13)
    for i,bi in enumerate(b):
        B.row({f[i]:1,bi:-float(splitpad)},l=0)
        B.row({f[i]:1,bi:-(c-float(splitpad))},h=0)
    for i in range(k):
        x={a[i]:c+float(cpad),m[i]:-1.};rhs=d-sl
        if i<k-1:x[f[i]]=1
        if i:x[f[i-1]]=-1;x[b[i-1]]=c
        if mode=='x':
            if i==pos-1:x[q]=1
            if i==pos:x[q]=-1;rhs-=T
        else:
            if i==pos:rhs-=T
        B.row(x,l=rhs,h=rhs)
    data=[]
    for z in range(repeat):
        n=len(B.ig);reg=np.zeros(n)
        for i in b+a+m:reg[i]=rng.normal()
        if q is not None:reg[q]=rng.uniform(-1,1)*.25
        A=np.zeros((len(B.r),n))
        for i,row in enumerate(B.r):
            for j,v in row.items():A[i,j]=v
        ans=milp(reg,integrality=B.ig,bounds=Bounds(B.lb,B.ub),constraints=LinearConstraint(A,B.l,B.h),
            options={'time_limit':.25,'mip_rel_gap':0})
        if ans.x is None:continue
        v=ans.x
        raw=[tuple(round(v[j]) for j in indices) for indices in (a,b,m)]
        if raw not in data:data.append(raw)
    return data

def exact_bank():
    rng=np.random.default_rng(42);out={'x':[],'y':[]}
    for mode,cases in [('x',[1,2,3,4,5,6,7]),('y',[0,1,2,3,4,5,6,7])]:
      for p,ns in it.product(cases,(1,2,3)):
        for singles,bridges,miss in model_profile(mode,p,rng,6,ns):
            obj=(singles,bridges,miss,p,mode)
            try:f,q,sl,value=verify_incidence(obj)
            except ValueError:continue # bad solver tolerance at a mass-boundary; not an exact result.
            out[mode].append(obj)
    return out

def verify_incidence(profile):
    a,b,m,pos,mode=profile
    assert sum(a)+sum(b)==13 and sum(m)==4 and (b[pos-1]==0 if mode=='x' else min(b)>0)
    u=shallowX if mode=='x' else shallowY;all_points=[]
    for c in [cmin,cmax]:
        slack=(k*(L-k)+4-13*c-cpad*sum(a)-u)/k
        if not (slack>=0):raise ValueError(profile)
        s=[F(0)]*k
        if mode=='x':
            q=pos*(L-k-slack)+sum(m[:pos])-c*(sum(a[:pos])+sum(b[:pos-1]))-cpad*sum(a[:pos])
            s[pos-1]=q;s[pos]=u-q
            # At the shallow double-tail band both chords must be neither plateau nor tangent.
            if min(s[pos-1:pos+1])<=max(F(1,20),(cs-h)/prod):raise ValueError(profile)
            # q=0 and q=u are geometrically distinct and must fail this fixture.
            if not (F(0)<q<u):raise ValueError(profile)
        else:
            q=u;s[pos]=u
        total=F(0);prev=0;f=[]
        for i in range(k):
            # f_i is the bridge contribution to line i from bridges whose other endpoint is i+1.
            rem=L-k+m[i]-slack-s[i]-(c+cpad)*a[i]-prev
            if i<k-1:
                if not (splitpad*b[i]<=rem<=(c-splitpad)*b[i]):raise ValueError(profile)
                prev=b[i]*c-rem;f.append(rem)
            elif rem!=0:raise ValueError(profile)
            total+=L-k+m[i]-slack
        assert total==c*13+cpad*sum(a)+u
        all_points.append((f,q,slack,c))
    # Every checked inequality is affine in c, so testing both rational bounds is sufficient.
    return all_points[0]

def list_roles(prof,rng,unequal=True):
    a,b,m,pos,mode=prof
    f,q,sl,c=verify_incidence(prof);c=float(c)
    # High singles hit only one line, chosen on either side of that line.
    hf=math.sqrt(.5);w=float(h);high=[]
    for i,n in enumerate(a):
      if n>2: return None
      signs=[(sg,P[i]+sg*(w-hf-float(cpad)/2)) for sg in (-1,1)]
      signs=[(sg,x) for sg,x in signs if hf+5e-8<x<float(L)-hf-5e-8]
      if len(signs)<n:return None
      if rng.random()<.5:signs.reverse()
      for sign,x in signs[:n]:high.append((x,i,'single',sign))
    for i,n in enumerate(b):
      if n==0:continue
      loads=np.repeat(float(f[i])/n,n)
      # Jitter retained phase roles in directions that conserve exact strip mass.
      if unequal:
       for j in range(6*n):
        z,v=rng.integers(n,size=2)
        if z==v:continue
        lo=max(2e-5-loads[z],loads[v]-c+2e-5);hi=min(c-2e-5-loads[z],loads[v]-2e-5)
        if hi<=lo:continue
        diff=rng.uniform(lo,hi);loads[z]+=diff;loads[v]-=diff
      for load in loads:
        p=P[i]+hf-load/2
        high.append((p,i,'bridge',0))
    if mode=='x':
      shallow=P[pos-1]+float(hw-q*prod)
      dist=shallow-P[pos-1]
      assert float((cs-ss)/2)-1e-10<dist<float(hw)+1e-10
      assert float((cs-ss)/2)-1e-10<float(h)-dist<float(hw)+1e-10
    else:
      # One probe through shallow plateau. Keep an internal free-y interval for later global fit.
      shallow=P[pos]
    return high,shallow

def radii(theta): return np.array([math.cos(theta),math.sin(theta)])
def contains(site,x,y,a,guard=0.):
    d=np.array([x-site[0],y-site[1]]);u=radii(a);v=np.array([-u[1],u[0]])
    return max(abs(d@u),abs(d@v))<.5-guard
def collide(p,q,margin=3e-7):
    da=p[2]-q[2];h0=.5*(1+abs(math.cos(da))+abs(math.sin(da)))+margin
    d=np.array(p[:2])-np.array(q[:2]);ax=[]
    for a in [p[2],q[2]]:ax.extend([radii(a),radii(a+math.pi/2)])
    return max(abs(np.asarray(ax)@d))<h0

def pair(A,D,rng,B):
    x,X=A;y,Y=D;assert len(x)==len(y)==13
    m,n=B
    model=Build();hole=[[model.var(0,1,True) for j in range(k)] for i in range(k)]
    for i in range(k):
        model.row({u:1 for u in hole[i]},l=m[i],h=m[i])
        model.row({hole[j][i]:1 for j in range(k)},l=n[i],h=n[i])
    shallow=(X,Y,angle)
    for i,j in it.product(range(k),repeat=2):
        if contains((P[i],P[j]),*shallow,1e-8):model.row({hole[i][j]:1},l=1)
    sites=[]
    for i,j in it.product(range(13),repeat=2):
        z=(x[i][0],y[j][0],high_angle)
        if collide(z,shallow):continue
        v=model.var(0,1,True)
        sites.append((i,j,v,z))
        for p,q in it.product(range(k),repeat=2):
            if contains((P[p],P[q]),*z,1e-8):model.row({v:1,hole[p][q]:-1},h=0)
    for i in range(13):
        model.row({v:1 for j,z,v,w in sites if j==i},l=1,h=1)
        model.row({v:1 for j,z,v,w in sites if z==i},l=1,h=1)
    for z,(i,j,v,a) in enumerate(sites):
        for ii,jj,vv,b in sites[:z]:
            if i!=ii and j!=jj and abs(a[0]-b[0])+abs(a[1]-b[1])<math.sqrt(2)+3e-7:
                model.row({v:1,vv:1},h=1)
    if not sites:return None
    ans=model.solve([v for _,_,v,_ in sites],.4)
    if ans.x is None:return None
    sel=[(i,j,w) for i,j,v,w in sites if ans.x[v]>.5]
    hs=[(i,j) for i,j in it.product(range(k),repeat=2) if ans.x[hole[i][j]]>.5]
    pts=[w for i,j,w in sel]+[shallow]
    return dict(tiles=pts,select=[(i,j) for i,j,w in sel],holes=hs,status=int(ans.status))

def sbounds():
    return [(max(.500002,p-(float(h)-.5)+2e-6),min(float(L)-.500002,p+(float(h)-.5)-2e-6)) for p in P]
def slots(tilts):
    U=np.array(list(it.product((-.5,.5),repeat=2)))
    rings=[]
    for x,y,a in tilts:
        c,s=math.cos(a),math.sin(a);v=U@np.array([[c,s],[-s,c]])+[x,y]
        W=(v[:,None,:]+U[None,:,:]).reshape(-1,2)
        rings.append(W[ConvexHull(W).vertices])
    covers=[(min(q[:,0]),max(q[:,0]),min(q[:,1]),max(q[:,1])) for q in rings]
    out=[];sb=sbounds();ov=Overlay()
    try:
        for i,j in it.product(range(k),repeat=2):
            l,u=sb[i];d,w=sb[j]
            polys=[r for r,(lo,hi,bo,to) in zip(rings,covers) if l<hi and u>lo and d<to and w>bo]
            pt=ov.find(polys,rectangles([l,d],[u,w])) if polys else ((l+u)/2,(d+w)/2)
            if pt is not None:out.append((i,j,pt))
    finally:ov.close()
    return out

def fitting(info,good,lim):
    B=Build();r=[]
    Z=info['tiles'];avoid=set(map(tuple,info['holes']));sb=sbounds()
    angles=[0.,np.pi/2];ax=[(1,0),(-1,0),(0,1),(0,-1)]
    for i,j,pt in good:
        if (i,j) in avoid:continue
        bounds=[sb[i],sb[j]];xy=[B.var(lo,hi) for lo,hi in bounds];u=B.var(0,1,True)
        r.append((i,j,xy,bounds,u))
    for idx,(i,j,xy,bounds,u) in enumerate(r):
        for a,b,uv,bd,v in r[:idx]:
            if abs(a-i)>2 or abs(b-j)>2:continue
            axes=ax
            if a==i:axes=[(0,1 if j>b else -1.)]
            if b==j:axes=[(1 if i>a else -1.,0)]
            B.disjoint((xy,bounds),(uv,bd),axes,1+2e-6,[u,v])
        for a,b,z in Z:
            if any(w<lo-1.21 or w>hi+1.21 for w,(lo,hi) in zip((a,b),bounds)):continue
            v=math.cos(z);w=math.sin(z)
            axis=[(v,w),(w,-v),(-v,-w),(-w,v)];s=.5*(1+v+w)+2e-6
            B.disjoint((xy,bounds),(None,((a,a),(b,b))),ax+axis,s,[u])
    rec=B.solve([v for _,_,_,_,v in r],lim)
    stat=dict(status=int(rec.status),model_bound=float(14-rec.mip_dual_bound) if rec.mip_dual_bound is not None else None)
    if rec.x is None:return stat|dict(count=14)
    p=np.asarray(Z+[(rec.x[x],rec.x[y],0.) for _,_,(x,y),_,u in r if rec.x[u]>.5])
    side,rows=polish(p);return stat|dict(count=len(p),side=side,routes=routes(rows) if rows else None,witness=rows)

def audit_negative():
    c=cmin;S=8*(L-k)+3-13*c
    assert all(not 0<=p*(L-k)+m-c*t<=S for p,m,t in it.product(range(1,8),range(4),range(14)))
    return dict(gap_patterns_excluded=7*4*14,meaning='No-shallow counterfactual cannot meet prefix capacity when its 61 low tiles give one probe per axis')
def main():
    arg=argparse.ArgumentParser();arg.add_argument('out',type=Path);arg.add_argument('--trials',type=int,default=128);arg.add_argument('--fit-models',type=int,default=8);a=arg.parse_args()
    ct=mathematical_controls();cl=pilots(5,2.7078,1,5,17);cc=continuous_from_receipt(cl,3,1)
    stats=dict(negative=audit_negative(),positive=ct['pinwheel'],control_fit=cc,case='13 high 45-degree tiles plus one shallow double-tail bridge plus 60 axis tiles',shallow_angle_deg=math.degrees(angle),shallow_x_chord=float(shallowX),shallow_y_chord=float(shallowY),geometry_trials=[],global_fit=[],incidence_bank_only_count={})
    out=exact_bank()
    for mode in ('x','y'):stats['incidence_bank_only_count'][mode]=len(out[mode])
    assert out['x'] and out['y']
    stats['profiles']={k:[dict(counts=p,flow=[float(x) for x in verify_incidence(p)[0]],shallow_left=float(verify_incidence(p)[1]),per_line_unused_chord=float(verify_incidence(p)[2])) for p in v] for k,v in out.items()}
    rng=np.random.default_rng(201)
    upcoming=list(it.product(range(len(out['x'])),range(len(out['y']))));rng.shuffle(upcoming)
    cases=[]
    def save(): a.out.write_text(json.dumps(stats,indent=2))
    save()
    for i,j in upcoming[:a.trials]:
        a1,a2=out['x'][i],out['y'][j]
        x,y=list_roles(a1,rng),list_roles(a2,rng)
        if x is None or y is None:
            stats['geometry_trials'].append(dict(i=i,j=j,reason='singleton at wall or >2 in one phase'));continue
        z=pair(x,y,rng,(a1[2],a2[2]))
        if z is None:
            stats['geometry_trials'].append(dict(i=i,j=j,reason='roll/throat or nail assignment'));continue
        g=slots(z['tiles']);ok=sum((a,b) not in z['holes'] for a,b,_ in g)
        stats['geometry_trials'].append(dict(i=i,j=j,reason='paired',axis_rectangles_open=ok,seed=z))
        cases.append((ok,i,j,z,g))
    save()
    for ok,i,j,z,g in sorted(cases,key=lambda t:(-t[0],t[1],t[2]))[:a.fit_models]:
        rec=fitting(z,g,1.8);stats['global_fit'].append(dict(i=i,j=j,axis_rectangle_upper=ok+14,**rec));save()
    print('profiles',stats['incidence_bank_only_count'],'paired',len(cases),'fitted',[(x['axis_rectangle_upper'],x['count'],x.get('side')) for x in stats['global_fit']])
if __name__=='__main__':main()
