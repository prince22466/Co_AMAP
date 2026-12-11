"""Two interlocking nonrectangular modules with mobile corner banks; no imported packing poses."""
import argparse, json, math
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from autoresearch.common.geometry import bounds
from ..vacancy_relax import check, repair_uniform, repair_fixed_axis
from ..ultra_exchange.multi_exchange import gate
from ..ultra_56.transport import coherent,evaluate
from ..ultra_133.strand import proof
S=Path(__file__).parent
def rot(a):
    s,c=np.sin(a),np.cos(a)
    return np.array([[c,s],[-s,c]])
def connected(p):
    pts={tuple(map(int,x)) for x in p}
    if not pts:return False
    have={min(pts)};st=list(have)
    for x,y in st:
        for i,j in ((x+1,y),(x-1,y),(x,y+1),(x,y-1)):
            if (i,j) in pts and (i,j) not in have:
                st.append((i,j));have.add((i,j))
    return len(have)==len(pts)
def build(k,t,n,trial,arm):
    L=max(2*t,t+1+k/np.sqrt(2),k*np.sqrt(2))
    points=np.array([(i,j) for i in range(k) for j in range(k)],dtype=int)
    rng=np.random.default_rng(163201+trial)
    # Discrete nonperiodic connected polyominoes. The interface steps vary
    # at selected rows; both pieces retain independent rigid motions.
    if arm=='zipper':
        b=np.arange(k)
        choices=(
            np.interp(b,[0,k//3,2*k//3,k-1],[0.,-.9,1.9,0.]),
            np.interp(b,[0,k//3,2*k//3,k-1],[-1.4,1.6,0.0,1.4]),
            np.interp(b,[0,k//4,k//2,k-1],[1.5,-1.7,-.4,1.4]),
            np.interp(b,[0,k//4,k//2,k-1],[-1.5,.4,1.8,-1.5]),
            np.asarray([(-1,0,1,1,0,-1,-1,1,1)[x%9] for x in b],float)
        )
        path=np.clip(k//2+np.rint(choices[(trial//3)%len(choices)]).astype(int),1,k-1)
        if trial%3==1:path=path[::-1]
        if trial%3==2:path=k-path
    else:path=np.full(k,k//2,dtype=int)
    i,j=points.T
    lab=(i>=path[j]).astype(int)
    z=(points-(k-1)/2)@rot(np.pi/4)
    ori=np.full(k*k,np.pi/4)
    # Perturb an entire module rather than independent grid jitter.
    mode=(trial//2)%3
    bias=(.022,.052,.095)[mode]
    for ii in (0,1):
        m=lab==ii;c=z[m].mean(axis=0)
        theta=bias*(-1.)**(ii+trial)
        st=np.array([.032*(-1.)**ii,.043*(-1.)**(ii+trial)])
        z[m]=(z[m]-c)@rot(theta)+c+st
        ori[m]+=theta
    p=np.c_[z,ori]
    corners=[];caxis=[]
    for a in range(4):
        rows=np.array([[L/2-i-.5,L/2-j-.5] for i in range(t) for j in range(t-i)])
        corners.append(np.c_[rows@rot(a*np.pi/2),np.zeros(len(rows))]);caxis.extend([a+2]*len(rows))
    rest=np.vstack(corners);q=np.r_[p,rest];lab=np.r_[lab,caxis]
    # The vacancy patterns are exactly matched across controls.
    excess=len(q)-n
    assert excess in (0,2)
    if excess:
        family=trial%3
        base=(points-(k-1)/2)@rot(np.pi/4)
        if family==0: # one pair of opposite carpet corner tips
            targets=np.array([[0,1.], [0,-1.]])*k/2;sel=base;off=0
        elif family==1: # one diagonal corner-stair nose and its opposite
            targets=np.array([[1.,1.],[-1.,-1.]])*L*.29;sel=rest[:,:2];off=len(p)
        else: # one pair of opposite carpet wall ends in the other direction
            targets=np.array([[1.,0.],[-1.,0.]])*k/2;sel=base;off=0
        drop=[int(np.argmin(np.linalg.norm(sel-t0,axis=1)))+off for t0 in targets]
        assert len(set(drop))==excess
        keep=[x for x in range(len(q)) if x not in drop]
        q=q[keep];lab=lab[keep]
        points=points[[x for x in range(k*k) if x not in drop]]
    assert len(q)==n
    X=[q[lab==d,:2] for d in (0,1)]
    D=np.maximum(0,np.minimum(X[0].max(axis=0),X[1].max(axis=0))-np.maximum(X[0].min(axis=0),X[1].min(axis=0)))
    hist=dict(path=path.tolist(),count_by_module=np.bincount(lab,minlength=6).tolist(),module_bounding_boxes_overlap_center_area=float(np.prod(D)),connected=[connected(points[lab[lab<2]==c]) for c in (0,1)])
    assert all(hist['connected']),hist
    return q,lab,L,hist

def release(p,L,ref,labels,steps,w):
    n=len(p);ss=np.ones(n);active=labels<2
    def objective(z):
        q=z.reshape(n,3)
        f,g,v=evaluate(q,ss,L)
        if w:
            d=(q[active,2]-ref[active,2]+np.pi/4)%(np.pi/2)-np.pi/4
            f+=w*sum(d*d);g[active,2]+=2*w*d
        return f,g.ravel()
    r=minimize(objective,p.ravel(),jac=True,method='L-BFGS-B',options=dict(maxiter=steps,ftol=1e-16,gtol=4e-9,maxls=40))
    q=r.x.reshape(-1,3)
    f,g,peak=evaluate(q,ss,L)
    fold=abs((q[:,2]+np.pi/4)%(np.pi/2)-np.pi/4)
    return q,dict(it=int(r.nit),loss=f,peak=peak,mean_tilt=float(np.rad2deg(fold.mean())),num_tilted=int(sum(fold>np.radians(.1))))
def control(o):
    p,g,L,info=build(4,3,40,4,'zipper')
    orig=p.copy()
    # Make the planted start genuinely nontrivial: independent poses have an
    # initial overlap. The original diamond and corner links are not copied.
    loss,_,peak=evaluate(p,np.ones(len(p)),L)
    assert peak>1e-3
    for box,w in ((L+.008,.002),(L+.003,0.),(L+1e-5,0.)):
        p=coherent(p,np.ones(len(p)),box,g,np.zeros(2),150,0.)
        p,s=release(p,box,orig,g,1000,w)
    r,side=proof(p,L)
    assert side is not None and side<L+5e-5,(side,s,info)
    return dict(v20=gate(o/'control40.csv',40,r),initial_peak=peak,geometry=info)
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--out',required=True)
    a.add_argument('--trials',type=int,default=10)
    args=a.parse_args()
    o=Path(args.out);o.mkdir(parents=True,exist_ok=True)
    R=dict(n=163,L=12.98,control=control(o),records=[],best={})
    print('control40',R['control']['v20']['raw'][2],flush=True)
    n=163;ss=np.ones(n)
    for trial in range(args.trials):
        for arm in ('zipper','straight'):
            p,g,L,H=build(9,6,n,trial,arm)
            ref=p.copy();logs=[]
            for j,(box,w,steps) in enumerate(((13.375,.010,350),(13.265,.008,430),(13.155,.004,520),(13.065,.001,640),(13.01,0.,870),(12.98,0.,1050),(12.98,0.,1350))):
                if j<4:p=coherent(p,ss,box,g,np.zeros(2),145,0.)
                p,states=release(p,box,ref,g,steps,w);logs.append(states|dict(L=box,w=w))
            q,s=proof(p,12.98)
            rec=dict(trial=trial,arm=arm,shape=H,stages=logs,verified_side=s)
            print(trial,arm,s,logs[-1]['peak'],logs[-1]['num_tilted'],flush=True)
            if q is not None and (arm not in R['best'] or s<R['best'][arm]['side']):
                R['best'][arm]=dict(side=s,route=gate(o/f'best163_{arm}.csv',163,q),trial=trial)
            R['records'].append(rec)
            (o/'receipt.json').write_text(json.dumps(R,indent=2))
if __name__=='__main__':main()
