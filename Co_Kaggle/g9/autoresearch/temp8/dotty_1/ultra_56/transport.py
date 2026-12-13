"""Grow/transport the extra tile through the coherent S13 n55 seam in a narrow box."""
import argparse,ctypes as C,heapq,json,math,hashlib,time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import Delaunay
from autoresearch.common.geometry import bounds,groups
from ..vacancy_relax import check,repair_fixed_axis,repair_uniform
from ..ultra_exchange.multi_exchange import gate
S=Path(__file__).parent
native=C.CDLL(str(S.resolve()/'sized.so')).contact
ptr=np.ctypeslib.ndpointer(np.float64,flags='CONTIGUOUS')
native.argtypes=[C.c_int,ptr,ptr,C.c_double,ptr,C.POINTER(C.c_double)];native.restype=C.c_double
def h(a):
    return .5*(abs(np.cos(a))+abs(np.sin(a)))
def R(a):
    s,c=np.sin(a),np.cos(a)
    return np.array([[c,s],[-s,c]])
def evaluate(p,s,L):
    q=np.ascontiguousarray(p.reshape(-1,3));g=np.empty_like(q);x=C.c_double()
    u=native(len(q),q,s,L,g,C.byref(x))
    return float(u),g,float(x.value)
def derive_groups(p,variant):
    xy=p[:,:2];f=(p[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
    gg=np.full(len(p),5,dtype=int)
    core=(abs(f+np.radians(22.28))<.055)
    axes=(abs(f)<.002)
    xx,yy=xy.T
    t=xx-yy
    gg[core]=0
    gg[axes&(t<0)&(yy>-.3)]=1
    gg[axes&(t>=0)&(yy<1.6)]=2
    gg[axes&(yy<-3.)&(xx<0)]=3
    gg[axes&(yy>2.95)&(xx>1.3)]=4
    # Distinct internal cuts: along the two bulky corner banks, or through the rotated stripe.
    if variant==1:
        gg[(gg==1)&(xx<-2.)]=6
        gg[(gg==2)&(xx>2.3)]=7
    if variant==2:
        good=core&(yy>-1.)
        gg[good]=6
        gg[core&(xx<-2.9)]=7
    return np.r_[gg,8]
def clearance(z,a,p,L):
    """Maximum entrant side at fixed pose while all incumbent tiles stay fixed."""
    xy=p[:,:2];b=p[:,2]
    d=z[:,None,:]-xy
    x,y=d[...,0],d[...,1]
    aa=np.broadcast_to(a[:,None],x.shape);bb=np.broadcast_to(b[None,:],x.shape)
    m=np.minimum.reduce([L-2*abs(z[:,0]),L-2*abs(z[:,1])])/(2*h(a))
    span1=h(aa-bb)
    support_entrant_x=np.maximum(abs(np.cos(aa)*x+np.sin(aa)*y),abs(-np.sin(aa)*x+np.cos(aa)*y))
    support_old_x=np.maximum(abs(np.cos(bb)*x+np.sin(bb)*y),abs(-np.sin(bb)*x+np.cos(bb)*y))
    side1=2*(support_entrant_x-span1)
    side2=(support_old_x-.5)/span1
    return np.minimum(m,np.min(np.maximum(side1,side2),axis=1))
def cloud(p,L):
    tri=Delaunay(p[:,:2]);s=p[tri.simplices,:2]
    d=s[:,1:]-s[:,:1]
    A=2*d
    b=(d*d).sum(axis=2)
    cc=np.linalg.solve(A,b[...,None])[...,0]+s[:,0]
    # Triangles outside the usable box keep a centroid node, providing wall-side launch support.
    cc=np.where((np.max(abs(cc),axis=1)>L*.499)[:,None],s.mean(axis=1),cc)
    ao=np.array([0,*np.radians([6,-6,16,-16,22,-22,35,-35,45])])
    Z=np.repeat(cc,len(ao),axis=0);aa=np.tile(ao,len(cc))
    cl=clearance(Z,aa,p,L).reshape(-1,len(ao))
    angle=ao[np.argmax(cl,axis=1)]
    score=cl.max(axis=1)
    return cc,angle,score,tri.neighbors
def approach(coords,weights,neighbors,start,end):
    locked={};front=[(0.,start,-1)]
    while front:
        cost,j,prior=heapq.heappop(front)
        if j in locked:continue
        locked[j]=prior
        if j==end:
            path=[j]
            while locked[j]>=0:
                j=locked[j];path.append(j)
            return list(reversed(path))
        for k in neighbors[j]:
            if k>=0 and k not in locked:
                w=np.linalg.norm(coords[k]-coords[j])*(1.15-np.clip(weights[k],-.2,.9))+.07
                heapq.heappush(front,(cost+w,k,j))
    return None
def design(p,L,trials):
    c,a,s,G=cloud(p,L)
    rank=np.argsort(-s)
    ends=[]
    for i in rank:
        if all(np.linalg.norm(c[i]-c[j])>.67 for j in ends):
            ends.append(i)
    for t in range(trials):
        end=ends[t%min(7,len(ends))]
        choices=[i for i in rank[:20] if 1.30<np.linalg.norm(c[i]-c[end])<4.4]
        if not choices:choices=list(rank[:10])
        start=choices[(t//7)%len(choices)]
        path=approach(c,s,G,int(start),int(end))
        ids=np.asarray(path)
        # Three waypoints over full paths; endpoints retained.
        refined=ids[np.rint(np.linspace(0,len(ids)-1,4)).astype(int)]
        yield c[refined],a[refined],s[ids],int(end),int(start)
def coherent(p,size,L,gr,anchor,steps,weight):
    n=len(p);groups=sorted(set(gr));g=np.searchsorted(groups,gr);K=len(groups)
    center=np.array([p[g==j,:2].mean(axis=0) for j in range(K)])
    off=p[:,:2]-center[g]
    def pack(z):
        d=z[g];c,s=np.cos(d[:,2]),np.sin(d[:,2])
        r=np.c_[off[:,0]*c-off[:,1]*s,off[:,1]*c+off[:,0]*s]
        x=np.c_[r+center[g]+d[:,:2],p[:,2]+d[:,2]]
        return x,r
    def objective(z):
        q,turn=pack(z.reshape(K,3));v,grad,_=evaluate(q,size,L)
        d=q[-1,:2]-anchor
        v+=weight*np.dot(d,d);grad[-1,:2]+=2*weight*d
        G=np.c_[grad[:,:2],grad[:,2]+grad[:,1]*turn[:,0]-grad[:,0]*turn[:,1]]
        acc=np.zeros((K,3));np.add.at(acc,g,G)
        return v,acc.ravel()
    t=minimize(objective,np.zeros(3*K),jac=True,method='L-BFGS-B',bounds=[(-.65,.65),(-.65,.65),(-.38,.38)]*K,
                 options=dict(maxiter=steps,ftol=1e-14,gtol=4e-9,maxls=40))
    return pack(t.x.reshape(K,3))[0]
def free(p,size,L,anchor,steps,weight):
    def f(z):
        q=z.reshape(-1,3);v,g,_=evaluate(q,size,L)
        if weight:
            d=q[-1,:2]-anchor;v+=weight*np.dot(d,d);g[-1,:2]+=2*weight*d
        return v,g.ravel()
    r=minimize(f,p.ravel(),jac=True,method='L-BFGS-B',options=dict(maxiter=steps,ftol=1e-17,gtol=4e-10,maxls=40))
    return r.x.reshape(-1,3),int(r.nit)
def derivative_control():
    rng=np.random.default_rng(55016);err=0.
    for j in range(24):
        p=rng.uniform(-.45,.45,(7,3));s=rng.uniform(.25,1.15,7)
        q=rng.normal(size=p.shape);e=5e-7
        r=(evaluate(p+e*q,s,2.4)[0]-evaluate(p-e*q,s,2.4)[0])/(2*e)
        g=np.sum(q*evaluate(p,s,2.4)[1]);err=max(err,abs(r-g))
    assert err<1e-6,err
    return err
def control(out):
    L=2+1/np.sqrt(2)+2e-6
    m=L/2-.56
    p=np.array([(i*m,j*m,0.) for i in (-1,1) for j in (-1,1)])
    ctr=np.array([[0.,0.]])
    caps=clearance(ctr,np.array([np.pi/4]),p,L)
    q=np.r_[p,[[.045,.012,np.pi/4-.02]]]
    labels=np.arange(5)
    for side in (.7,.88,1.,1.):
        s=np.r_[np.ones(4),side]
        q=coherent(q,s,L,labels,ctr[0],250,.02 if side<1. else 0.)
        q,_=free(q,s,L,ctr[0],500,0.)
    q,_=repair_uniform(q)
    r,S0=check(q)
    assert S0 is not None and S0<2.70713
    assert caps[0]<.95
    return dict(blocked_fixed_side=float(caps[0]),recovered=gate(out/'control5.csv',5,r))
def transport(p,L,pts,ang,pathcaps,trial,arm):
    labels=derive_groups(p,trial%3);capres=[]
    q=np.r_[p,[[pts[0,0] if arm=='transport' else pts[-1,0],pts[0,1] if arm=='transport' else pts[-1,1],ang[0] if arm=='transport' else ang[-1]]]]
    for j,(step,weight) in enumerate(((.30,.82),(.36,.43),(.46,.19),(.61,.09),(.76,.032),(.86,.012),(.94,.002),(1.,0.),(1.,0.))):
        target=pts[min(j,3)] if arm=='transport' else pts[-1]
        sizes=np.r_[np.ones(len(p)),step]
        q=coherent(q,sizes,L,labels,target,128,weight)
        q,it=free(q,sizes,L,target,380 if step<1. else 1100,weight)
        error,g,peak=evaluate(q,sizes,L)
        w=float(clearance(q[-1:,:2],q[-1:,2],q[:-1],L)[0])
        capres.append(dict(size=step,error=error,peak=peak,entrant_cap_with_final_donor=w,iterations=it,center=q[-1,:2].tolist(),anchor_dist=float(np.linalg.norm(q[-1,:2]-target)),donor_mean_shift=float(np.linalg.norm(q[:-1,:2]-p[:,:2],axis=1).mean())))
    l,u=repair_fixed_axis(np.c_[q[:,:2]+L/2,q[:,2]])
    sr,width=check(l) if u else (None,None)
    if sr is None:
        l,u=repair_uniform(q);sr,width=check(l) if u else (None,None)
    return capres,width,sr
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--baseline',default='submission_13.csv');a.add_argument('--out',required=True)
    a.add_argument('--trials',type=int,default=10)
    args=a.parse_args()
    o=Path(args.out);o.mkdir(parents=True,exist_ok=True)
    L=7.99975
    p=np.asarray(dict(groups(Path(args.baseline)))[55],float)
    b=bounds(p);p[:,:2]-=[(b[0]+b[2])/2,(b[1]+b[3])/2]
    data=dict(L=L,baseline_sha=hashlib.sha256(Path(args.baseline).read_bytes()).hexdigest(),control=control(o),gradient_test=derivative_control(),records=[],best={})
    print('control',data['control']['recovered']['raw'][2],flush=True)
    for i,(pts,a,cap,end,start) in enumerate(design(p,L,args.trials)):
        for arm in ('transport','stationary'):
            rr,side,rows=transport(p,L,pts,a,cap,i,arm)
            rec=dict(trial=i,arm=arm,path_start=start,path_end=end,route_length=len(cap),original_caps=cap.tolist(),max_original_cap=float(max(cap)),bottleneck_original=float(min(cap)),trace=rr,verified_side=side)
            data['records'].append(rec)
            print(i,arm,round(float(min(cap)),3),round(float(max(cap)),3),rr[-1]['peak'],side,flush=True)
            if side is not None and (arm not in data['best'] or side<data['best'][arm]['side']):
                data['best'][arm]=dict(side=side,route=gate(o/f'best56_{arm}.csv',56,rows),trial=i)
            (o/'receipt.json').write_text(json.dumps(data,indent=2))
if __name__=='__main__':main()
