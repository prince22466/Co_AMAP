"""Independent uniform coverage: a shrunken square common to every pose in each closed cell."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from ctrl import *
import numpy as np,math
N=256;K=36;J=2*N;Q=10**8
def ilo(z):
    x=math.floor(float(z.a)*Q)-1;need(I(x)<=z*Q,'low rounding');return x
def ihi(z):
    x=math.ceil(float(z.b)*Q)+1;need(I(x)>=z*Q,'up rounding');return x
def rnd(z):
    a=round(float(z.mid)*Q);need(abs(I(a)-Q*z)<1,'normal error');return a
def pframe(e,p):
    x,y=e;v=x*p[0]+y*p[1]
    return (rnd(x),rnd(y),ilo(v)*J,ihi(v)*J)
def bound_abs(C,m):
    # q·normal uncertainty under rounding <7/Q across [-3.5,3.5]^2.
    v=C[:,0,None]*m[:,0]+C[:,1,None]*m[:,1]
    return np.maximum(v-m[:,2],m[:,3]-v)+8*J
def check(src):
    rr=source(src);P=[(I(r['x']),I(r['y']))for r in rr];axis=[((iv.cos(I(r['angle'])),iv.sin(I(r['angle']))),(-iv.sin(I(r['angle'])),iv.cos(I(r['angle']))))for r in rr]
    global_axes=np.array([[pframe(aa[j],p)for aa,p in zip(axis,P)]for j in range(2)],dtype=np.int64)
    r=I(7)/(2*N);dr=I('.5')-iv.sqrt(I(2))*r;delta=iv.pi/(4*K);hh=dr/(iv.cos(delta)+iv.sin(delta));need(hh>0,'common square')
    rad=ilo(dr)*J
    centers=[(7*(2*i+1-N),7*(2*j+1-N))for i in range(N)for j in range(N)]
    C=np.array(centers,dtype=np.int64);pw=1<<np.arange(52,dtype=np.int64);ids=np.array([1<<j for j in IDS],dtype=np.int64)
    def stage(C,db0):
        st=[bound_abs(C,e)for e in global_axes]
        ds=(np.maximum(0,st[0]-Q//2*J)+np.maximum(0,st[1]-Q//2*J))<rad
        mask=ds@pw
        keep=((mask==0)|np.isin(mask,ids)) & ((np.max(abs(C),axis=1)-7)*100+50*J<=389*J)
        return C[keep],mask[keep]
    PP=[];DM=[]
    for i in range(0,len(C),256):
        c,mm=stage(C[i:i+256],0)
        if len(c):PP.append(c);DM.append(mm)
    X=np.concatenate(PP);dm=np.concatenate(DM);st=[bound_abs(X,e)for e in global_axes];can=np.zeros((len(X),9),dtype=bool)
    for k in range(K):
        beta=(-1+I(2*k+1)/K)*iv.pi/4;c,s=iv.cos(beta),iv.sin(beta);bc=[(c,s),(-s,c)]
        def supp(n,aa):return sum(abs(n[0]*x+n[1]*y)for x,y in aa)
        # Compare actual occupied projection of the COMMON sub-square and each fixed original footprint.
        hstat=[np.array([ilo(I('.5')+hh*supp(old[i],bc))*J for old in axis],dtype=np.int64)for i in range(2)]
        hrot=[np.array([ilo(hh+I('.5')*supp(ba,old))*J for old in axis],dtype=np.int64)for ba in bc]
        dat=[np.array([pframe(ba,p)for p in P],dtype=np.int64)for ba in bc]
        block=(st[0]<hstat[0])&(st[1]<hstat[1])&(bound_abs(X,dat[0])<hrot[0])&(bound_abs(X,dat[1])<hrot[1])
        mask=dm|(block@pw)
        wr=ilo(hh*(abs(c)+abs(s)));wall=np.max(abs(X),axis=1)*Q+wr*J>389*(Q//100)*J
        can|=((mask[:,None]==0)|(mask[:,None]==ids[None,:])) & ~wall[:,None]
    by={}
    for k,j in enumerate(IDS):
        vs=X[can[:,k]]
        # All cells use half-side 7/J; any two points in them differ by at most (abs(dx)+14)/J per axis.
        top=max((int(np.max(np.sum((abs(vs-q)+14)**2,axis=1)))for q in vs),default=0)
        need(top<J*J,'unexcluded '+str(j))
        ox,oy=F(rr[j]['x'])*J,F(rr[j]['y'])*J
        need(any(abs(ox-int(u))<=7 and abs(oy-int(v))<=7 for u,v in vs),'lost realizable deleted pose')
        by[j]=dict(deleted_pose_retained_as_positive_control=True,cells=len(vs),worst_diameter_squared_fraction=str(F(top,J*J)),diameter_upper=math.sqrt(top)/J)
    return dict(method='common-inscribed square vs fixed footprints; independent uniform grid',full_box_closed_center_cells=N*N,full_angle_intervals=K,disk_screen_surviving_cells=len(X),common_square_half_side_lower=ilo(hh)/Q,by_deletion=by,all_nine_have_true_unit_center_diameter_less_than_one=True,physical_53_offer=False)
if __name__=='__main__':print(json.dumps(check(sys.argv[1]),indent=2))

