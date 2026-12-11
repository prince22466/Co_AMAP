"""Conservative numeric screening estimate of center mobility needed before *one* new tile could fit anywhere."""
import math,json,sys
import numpy as np
from scipy.spatial import cKDTree
from coop import files,half
def screen(n,L,spac=.045,parts=32):
 p=files(n,L);ang=p[:,2];tree=cKDTree(p[:,:2]);delta=np.pi/(4*parts);ins=1/(1+delta)
 # For all β within delta of the midpoint a, the original contains a concentric 
 # a-aligned square of side 1/(1+delta). SAT overlap against that smaller square suffices.
 rows=[]
 for t in range(parts):
    a=-np.pi/4+(2*t+1)*delta
    # Minimum wall support over bearing interval occurs at endpoint or at 0.
    hmin=min(half(a-delta),half(a+delta),.5 if abs(a)<=delta else 1.)
    K=math.ceil((L-2*hmin)/spac)
    pitch=(L-2*hmin)/K;v=hmin+(np.arange(K)+.5)*pitch;x,y=np.meshgrid(v,v)
    def bounds(q,rho):
        _,J=tree.query(q,k=4);aa=ang[J];sh=aa.shape
        th=np.stack((aa,aa+np.pi/2,np.full(sh,a),np.full(sh,a+np.pi/2)),2)
        ux=np.cos(th);uy=np.sin(th);d=q[:,None,:]-p[J,:2]
        h=half(aa[:,:,None]-th)+ins*half(a-th)
        gap=(h-abs(d[:,:,0,None]*ux+d[:,:,1,None]*uy))/(abs(ux)+abs(uy))
        return gap.min(2).max(1)-rho-2e-8
    q=np.c_[x.ravel(),y.ravel()];rho=pitch/2;lb=bounds(q,rho);low=1e9;best=None;levels=[]
    for level in range(4):
        # A cell can be retained as proved as soon as its lower estimate exceeds 0.22.
        good=lb>=.22; levels.append(int((~good).sum()))
        if np.any(good) and lb[good].min()<low:low=lb[good].min();best=q[good][np.argmin(lb[good])].tolist()
        if not np.any(~good):break
        q=q[~good];lb=lb[~good]
        if level==3:
            if lb.min()<low:low=lb.min();best=q[np.argmin(lb)].tolist()
            break
        rho/=2; offsets=np.array([[rho,rho],[rho,-rho],[-rho,rho],[-rho,-rho]])
        q=(q[:,None,:]+offsets).reshape(-1,2);lb=bounds(q,rho)
    rows.append([float(a),float(low),best,K,levels])
 return dict(n=n,L=L,parts=parts,max_cell_width=spac,inscribed_side=ins,minimum_anywhere=float(min(r[1] for r in rows)),rows=rows)
if __name__=='__main__':
    r=screen(int(sys.argv[1]),float(sys.argv[2]));print(r['minimum_anywhere'],flush=True);open(f"mobility{r['n']}.json",'w').write(json.dumps(r,indent=2)+'\n')
