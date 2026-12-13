import os,time,csv,io,math,resource,json,signal
START=time.monotonic(); CPU=time.process_time()
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
resource.setrlimit(resource.RLIMIT_CPU,(90,91))
signal.alarm(180)
import numpy as np,pandas as pd
from scipy.optimize import minimize
from autoresearch.common.metric_v20 import evaluate_single_puzzle
N=37
I,J=np.triu_indices(37,1);K=np.arange(len(I))
T1=np.array([5,9,13,17]);TIP=np.array([28,34,36,30]);d=math.sqrt(.5)
DIR=np.array([(0,-1),(1,0),(0,1),(-1,0)])
def check():
    if time.process_time()-CPU>86 or time.monotonic()-START>174:raise TimeoutError('budget')
def rot(p,j):
    x,y=p
    return ((x,y),(-y,x),(-x,-y),(y,-x))[j]
def base(name):
    h={'C':(9*d-5)/2,'S':4*d-2,'R':.659,'H':.681}[name]
    L=4+h;W=L+2;B=W/2
    pts=[[*rot((B-.5,B-.5),j),0.] for j in range(4)]
    ts=[0,1+h,2+h,3+h] if name!='S' else [0,1+h/2,2+h/2,3+h]
    for j in range(4):
        for i,t in enumerate(ts):
            if name=='H' and i==1:
                g=.5*(1599+80)/1601
                q=(2+h-g-L/2,-1+g-L/2);angle=math.atan2(80,1599)
            else:
                q=(t+.5-L/2,-.5-L/2);angle=0.
            pts.append([*rot(q,j),angle])
    a=math.atan2(140,171) if name in 'RH' else math.pi/4
    u=np.array([math.cos(a),math.sin(a)]);v=np.array([-u[1],u[0]])
    if name in 'RH':
        tau=.123 if name=='R' else .139
        p,q=-2*u+tau*v,-2*u+(tau-1)*v
    else:
        pq=[((d,L-5*d),(2*d,L-6*d)),((.5,.5+d),(.5+d,.5))]
        p,q=[np.array(z)-L/2 for z in pq[name=='S']]
    for j in range(4):
        for z in (p,q):pts.append([*rot(z,j),a])
    for i in range(-1,2):
        for j in range(-1,2):pts.append([*(i*u+j*v),a])
    assert len(pts)==N
    return np.array(pts),W
def prepare(z0,Wbase,sig):
    z=z0.copy()
    z[T1,2]=sig*math.atan2(80,1599);z[TIP,2]-=sig*math.atan2(20,99)
    for i,e in zip(T1,DIR):
        p=z[i,:2];p-=max(0.,p@e+.5*(1599+80)/1601-Wbase/2)*e
    b=np.array([.38,.38,math.radians(25)])
    return z,np.stack([(z0-b).ravel(),(z0+b).ravel()],axis=1)
def frame(z):
    x,y,t=z.T;c=np.cos(t);s=np.sin(t)
    P=np.stack((c[I],-s[I],c[J],-s[J]),axis=1);Q=np.stack((s[I],c[I],s[J],c[J]),axis=1)
    dx=x[J]-x[I];dy=y[J]-y[I];A=P*dx[:,None]+Q*dy[:,None]
    return x,y,t,P,Q,dx,dy,A
def choose(A):
    m=np.abs(A).argmax(axis=1);return m,np.where(A[K,m]<0,-1.,1.)
def half(t):
    c=np.cos(t);s=np.sin(t);C=np.sqrt(c*c+1e-16);S=np.sqrt(s*s+1e-16)
    return .5*(C+S),.5*c*s*(1/S-1/C)
def obj(flat,W,lock):
    z=flat.reshape(37,3);x,y,t,P,Q,dx,dy,A=frame(z)
    m,sg=choose(A) if lock is None else lock
    nx=sg*P[K,m];ny=sg*Q[K,m]
    h,hp=half(t[J]-t[I]);g=np.minimum(0.,nx*dx+ny*dy-.5-h-1e-6)
    hw,dhw=half(t);a=W/2-hw-1e-6
    xm=np.minimum(0.,a+x);xp=np.minimum(0.,a-x);ym=np.minimum(0.,a+y);yp=np.minimum(0.,a-y)
    F=g@g+xm@xm+xp@xp+ym@ym+yp@yp
    def b(k,v):return np.bincount(k,weights=v,minlength=37)
    gx=b(J,g*nx)-b(I,g*nx)+xm-xp;gy=b(J,g*ny)-b(I,g*ny)+ym-yp
    spin=nx*dy-ny*dx
    gt=b(I,g*(hp+(m<2)*spin))+b(J,g*(-hp+(m>=2)*spin))-dhw*(xm+xp+ym+yp)
    return F,2*np.column_stack((gx,gy,gt)).ravel()
class EvalCap(Exception):pass
def stage(z,W,lock,bounds):
    state=[0,np.inf,None]
    def fg(flat):
        check()
        if state[0]>=400:raise EvalCap()
        val,grad=obj(flat,W,lock);state[0]+=1
        if not np.isfinite(val) or not np.isfinite(grad).all():raise ArithmeticError('nonfinite')
        if val<state[1]:state[1:]=[val,flat.copy()]
        return val,grad
    try:
        r=minimize(fg,z.ravel(),jac=True,method='L-BFGS-B',bounds=bounds,options={'maxiter':300,'maxfun':400,'maxls':24,'maxcor':12,'ftol':1e-15,'gtol':1e-10})
        status=str(r.message)
    except EvalCap:status='hard400'
    return state[2].reshape(37,3),[state[0],float(state[1]),status]
def serialize(q):
    b=io.StringIO();w=csv.writer(b,lineterminator='\n');w.writerow(('id','n','square_id','x','y','angle'))
    for i,z in enumerate(q):w.writerow([N*(N-1)//2+i,N,i,*[format(x,'.17g') for x in z]])
    return b.getvalue()
def parsed(s):
    rr={'literal':list(csv.DictReader(io.StringIO(s)))}
    for name,p in [('default',None),('roundtrip','round_trip')]:
        rr[name]=pd.read_csv(io.StringIO(s),float_precision=p).astype(str).to_dict('records')
    return rr
def audit(s):
    out={}
    for name,rows in parsed(s).items():
        check()
        assert len(rows)==N and all(int(row['n'])==N and int(row['square_id'])==k for k,row in enumerate(rows))
        _,score,L,reason=evaluate_single_puzzle(N,rows)
        out[name]={'score':float(score),'width':float(L) if L is not None else None,'reason':reason}
    return out
def independent(s,W):
    q=np.array([[float(r[k]) for k in ('x','y','angle')] for r in list(csv.DictReader(io.StringIO(s)))])
    corners=[];axes=[]
    for x,y,t in q:
        u=np.array([math.cos(t),math.sin(t)]);v=np.array([-u[1],u[0]])
        c=np.array([x,y]);corners.append(np.array([c+(a*u+b*v)/2 for a,b in ((1,1),(1,-1),(-1,-1),(-1,1))]))
        axes.append([u,v])
    margins=[]
    for i,j in zip(I,J):
        local=[]
        for n in axes[i]+axes[j]:
            A=corners[i]@n;B=corners[j]@n
            local.append(max(B.min()-A.max(),A.min()-B.max()))
        margins.append(max(local))
    pts=np.concatenate(corners)
    side=(pts.max(0)-pts.min(0)).max()
    return q,float(min(margins)),float(W/2-np.abs(pts).max()),float(side)
def log(rec):
    print(json.dumps(rec,allow_nan=False),flush=True)
for nm in 'CSRH':
    q,W=base(nm)
    # Exact construction has tangent contacts; small preflight-only guard for serialized evaluator.
    s=q.copy();s[:,:2]*=1+1e-7;S=serialize(s)
    _,g,w,side=independent(S,W*(1+1e-7))
    P=audit(S)
    log({'control':nm,'nominal_width':W,'pair_gap':g,'wall_gap':w,'side':side,'readers':P})
    if not all(x['reason']=='ok' for x in P.values()):raise RuntimeError('control readers failed')
for nm in 'CSRH':
    z0,W0=base(nm)
    for sign in [1,-1]:
      z,bounds=prepare(z0,W0,sign);lock=choose(frame(z)[-1]);curr=[z.copy(),z.copy()]
      for W in (6.625,6.5982,6.5675):
       for side,lk in enumerate((lock,None)):
        try:curr[side],info=stage(curr[side],W,lk,bounds)
        except TimeoutError:
            log({'timeout':True,'cpu':time.process_time()-CPU,'elapsed':time.monotonic()-START});raise SystemExit(0)
        s=serialize(curr[side]);q,g,w,sz=independent(s,W)
        t=q[:,2];m,sg=lock;AA=frame(q)[-1];ha=.5*(1+np.abs(np.cos(t[J]-t[I]))+np.abs(np.sin(t[J]-t[I])))
        old=sg*AA[K,m]-ha
        typ=(np.max(np.abs(t[T1]))>1e-5 and np.max(np.abs(t[TIP]-math.pi/4))>1e-5)
        legal=g>=1e-8 and w>=1e-8 and sz<=W+1e-10 and typ
        P=audit(s) if legal else {}
        log({'base':nm,'sign':sign,'W':W,'arm':['Frozen','Reselect'][side],'calls':info[0],'objective':info[1],'status':info[2],
             'p_gap':g,'wall_gap':w,'actual_span':sz,'old_face_min':float(old.min()),'old_faces_failed':int((old < -1e-8).sum()),
             'topology_angle_departure':bool(typ),'readers':P,'accept':bool(legal and all(x['reason']=='ok' and x['width']<=W+1e-10 for x in P.values())),
             'csv':s if legal else None})
log({'completed':True,'cpu':time.process_time()-CPU,'elapsed':time.monotonic()-START})

