"""Independent quarter-turn exclusion: exhaustive 64x64 closed grid, rational walls + interval supports."""
import csv,sys,hashlib,json,math,io,itertools,collections
from pathlib import Path
from fractions import Fraction as F
import mpmath as mp
import numpy as np
from autoresearch.common.metric_v20 import evaluate_single_puzzle as metric
from run import fixtures, routes
iv=mp.iv;iv.dps=55;I=iv.mpf;Q=10**11;H=F(1321,400);NC=64
def need(k,m):
    if not k:raise ValueError(m)
def ivf(x):return I(x.numerator)/x.denominator
def bracket(x):
    y=x*Q;a=math.floor(float(y.a))-1;b=math.ceil(float(y.b))+1
    need(I(a)<=y and I(b)>=y,'bad outward cover');return a,b
def source(fn):
    p=Path(fn);need(hashlib.sha256(p.read_bytes()).hexdigest()=='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616','source')
    result=[]
    with p.open()as f:
        h=f.readline()
        for row in f:
            if row.split(',',2)[1]=='37':result+=list(csv.DictReader([h,row]))
            if len(result)==37:break
    need(len(result)==37,'missing');return result
def check(fn):
    rr=source(fn)
    arms=routes(rr);need(all(msg=='ok' and F(side)==F('6.5986196092443654') for side,msg in arms.values()),'source own admission')
    P=[(I(r['x']),I(r['y']))for r in rr];rot=[(-y,x)for x,y in P];angs=[r['angle']for r in rr];types=sorted(set(angs))
    # Circle-invariant by 90 degrees: use all projection normals from the entire source, not a pairwise SAT code path.
    nd=[(iv.cos(I(a)),iv.sin(I(a)))for a in types];normals=nd+[(-y,x)for x,y in nd];n=37;K=len(normals)
    U=Q*1321//400;need(F(U,Q)==H,'H exact')
    projected=np.zeros((K,2,n,2,2),dtype=np.int64)
    for k,(ex,ey)in enumerate(normals):
        for i,t in enumerate(angs):
            c,s=nd[types.index(t)];h=(abs(ex*c+ey*s)+abs(-ex*s+ey*c))/2
            for b,points in enumerate((P,rot)):
                x,y=points[i];z=ex*x+ey*y
                projected[k,b,i,0]=bracket(z-h);projected[k,b,i,1]=bracket(z+h)
    need('0.0' in types,'no axes')
    aw=[types.index('0.0'),len(types)+types.index('0.0')]
    need(all(np.all(projected[k,0,:,0,0]>=-U) and np.all(projected[k,0,:,1,1]<=U)for k in aw),'fixed source outside')
    # All potential translated tile centers satisfy |t|<8 independently on both coordinates.
    for k in aw:
        need(all(-U-int(a)>-8*Q and U-int(b)<8*Q for a,b in zip(projected[k,1,:,0,1],projected[k,1,:,1,0])),'outside cube may fit')
    st=collections.Counter();width=F(16,NC);edge_min=99999;edge_max=0;po=np.array([1<<j for j in range(37)],dtype=np.int64)
    # Unit cell side 1/4: all closed rectangles tested including shared edges/corners, not a probability/sample.
    for i in range(NC):
        x0=-8+width*i;x1=x0+width
        for j in range(NC):
            y0=-8+width*j;y1=y0+width
            xx=I([ivf(x0).a,ivf(x1).b]);yy=I([ivf(y0).a,ivf(y1).b])
            E=np.ones((n,n),dtype=bool)
            walls=np.zeros(n,dtype=bool)
            for k,(ex,ey)in enumerate(normals):
                dl,dh=bracket(ex*xx+ey*yy)
                max_move_min=projected[k,1,:,0,1]+dh;min_move_max=projected[k,1,:,1,0]+dl
                E &= (max_move_min[:,None]<projected[k,0,:,1,0][None,:]) & (min_move_max[:,None]>projected[k,0,:,0,1][None,:])
                if k in aw:
                    walls|=(projected[k,1,:,1,0]+dl>U)|(projected[k,1,:,0,1]+dh<-U)
            # Floyd reachability, including a nonempty return path for the doubled root.
            edge_min=min(edge_min,int(E.sum()));edge_max=max(edge_max,int(E.sum()));diag=np.diag(E).copy()
            R=E.copy()
            for u in range(n):R|=R[:,u,None]&R[None,u,:]
            cyc=np.diag(R);outside=np.any(R&walls[None,:],axis=1)
            bad=walls|cyc|outside;need(np.all(bad),f'unexcluded pivot cell {(i,j)} roots {np.where(~bad)}')
            used=np.zeros(n,dtype=bool)
            for tag,bound in [('root_wall',walls),('root_self_collision',diag),('forced_wall_path',outside),('forced_nontrivial_return',cyc)]:
                st[tag]+=int(np.sum(bound&~used));used|=bound
    fx=fixtures()
    return dict(total_continuous_translation_domain='[-8,8]^2 incl boundaries, complement impossible for a wall-fit transformed tile',closed_width=str(width),uniform_closed_rectangles=NC*NC,roots_per_rectangle=n,root_cell_exclusions=n*NC*NC,projection_normals=K,min_guaranteed_conflicts_in_cell=edge_min,max_guaranteed_conflicts_in_cell=edge_max,root_exclusions_in_assigned_priority=dict(st),source_own_routes=arms,observable_fixture=fx)
if __name__=='__main__':print(json.dumps(check(sys.argv[1]),indent=2))

