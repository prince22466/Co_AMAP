"""Opposing long-cap recut of the pinned n228 band. One n229 architecture."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from time import process_time
tick=process_time()
import numpy as np,csv,json,sys,hashlib,itertools
from pathlib import Path
from ..ultra_318.strike import verts,sat_pairs,V20,intra,hv
from ..ultra_58_phasehub.core import audit_control
from scipy.spatial import cKDTree
W=15.644818082210202
L=15.649818082210202
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
baseline=next(p for p in (Path('submission_13.csv'), Path('submissions/submission_13.csv')) if p.is_file())
pins={baseline:'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',
      'autoresearch/common/official_v20.ipynb':V20}
assert all(sha(k)==v for k,v in pins.items())
A=np.array([[float(r[k])for k in ('x','y','angle')] for r in csv.DictReader(baseline.open()) if r['n']=='228'])
A[:,:2]-=verts(A).min((0,1))
np.set_printoptions(precision=7,suppress=True,linewidth=150)
N=len(A)
A[:,2]=(A[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
U=np.flatnonzero(abs(A[:,2])<.1)
B=np.flatnonzero(abs(A[:,2])>=.1)
S=verts(A).max()
R=np.array([[1.,1.],[1.,-1.]])/np.sqrt(2)
V=A[:,:2]@R
delta=S-15
K=np.rint(V[:,0]*np.sqrt(2)-delta).astype(int)
Z=B[V[B,0]>11.03]
Y=U[K[U]>=16];X=U[K[U]==15]
def raw(w):
    g=1.0000002; pad=1e-6
    m=w-pad-g*S
    h=np.r_[Z,Y];Q=A[h].copy()
    Q[:,:2]=g*Q[:,:2]+m
    for idx,i in enumerate(h):
        if i not in U or i in [212,222,221,141]:continue
        side=A[i,0]>A[i,1]
        Q[idx,2]=0
        for k in (0,1):
            t=A[i,k]
            if side==(k==0):
                Q[idx,k]=w-pad-g*.5-np.rint(S-t-.5)*g
            else:
                Q[idx,k]=np.rint(t-.5)*g+pad+g*.5
    R=Q.copy();R[:,:2]=w-Q[:,[1,0]];R[:,2]*=-1
    H=A[X].copy()
    H[:,2]=0
    H[:,0]=np.where(H[:,0]<8.,np.rint(H[:,0]-.5)*g+pad+g*.5,
                  w-pad-g*.5-np.rint(S-H[:,0]-.5)*g)
    H[:,1]=w-H[:,0]
    return np.vstack([Q,R,H]),np.r_[h,-h,X]
def held():
    T=A.copy()
    T[:,:2]=(T[:,:2]-S*.5)*(1.+2e-7)+W*.5
    return T

from scipy.optimize import linprog
from scipy.sparse import lil_matrix,coo_matrix
def support(P,q,w=W,rad=.24,gap=2e-7):
    n=len(P)
    co=np.cos(P[:,2]);si=np.sin(P[:,2]);hs=.5*(abs(co)+abs(si))
    ix=np.arange(n)
    pairs=cKDTree(P[:,:2]).query_pairs(1.415+2*np.sqrt(2)*rad,output_type='ndarray')
    i,j=pairs.T
    vec=P[j,:2]-P[i,:2]
    a=P[i,2];b=P[j,2]
    AN=np.stack([a,a+np.pi/2,b,b+np.pi/2],1);R=np.stack([np.cos(AN),np.sin(AN)],2)
    pr=np.einsum('iab,ib->ia',R,vec)
    R*=np.sign(pr[:,:,None])
    pr=abs(pr)
    C=(np.abs(np.cos(a-b))+np.abs(np.sin(a-b)))
    H=.5*(1+C)
    M=np.argmax(pr,1)
    # variable x,y = displacement. last var is W increase or entrant reduction.
    dat=[];rows=[];cols=[];bb=[];names=[]
    def add(c,d,rhs,name):
        rows.extend([len(bb)]*len(c));cols.extend(c);dat.extend(d);bb.append(rhs);names.append(name)
    for k in range(len(P)):
        for t in (0,1):
            add([2*k+t,2*n],[-1.,-hs[k] if k in q else 0],P[k,t]-hs[k]-gap,('lo',k,t))
            add([2*k+t,2*n],[1.,-hs[k] if k in q else (-1. if not q else 0.)],w-P[k,t]-hs[k]-gap,('hi',k,t))
    for k,(u,v)in enumerate(pairs):
        m=M[k]
        g=pr[k,m]-H[k]-gap
        if g>2.83*rad:continue
        x,y=R[k,m]
        z=(1. if u in q else 0.)*(.5 if m<2 else .5*C[k])+(1. if v in q else 0.)*(.5 if m>=2 else .5*C[k])
        add([2*u,2*u+1,2*v,2*v+1,2*n],[x,y,-x,-y,-z],g,('pair',u,v,m))
    Mx=coo_matrix((dat,(rows,cols)),shape=(len(bb),2*n+1)).tocsr()
    c=np.zeros(2*n+1);c[-1]=1.
    res=linprog(c,Mx,bb,bounds=[(-rad,rad)]*(2*n)+[(0,1.3)],options={'threads':1,'presolve':False})
    if not res.success: print('fail',res.message);return None,None
    T=P.copy();T[:,:2]+=res.x[:-1].reshape(-1,2)
    return res.x[-1],T

def power(P,D,w):
    from scipy.optimize import minimize
    mobile=np.flatnonzero((abs(P[:,2])>.1)|np.isin(abs(D),[141,221,222,212]))
    K=np.full(len(P),-1)
    K[mobile]=np.arange(len(mobile))
    pairs=cKDTree(P[:,:2]).query_pairs(2.6,output_type='ndarray')
    i,j=pairs[(K[pairs]>=0).any(1)].T
    # angular regularized abs for derivative near equal angles
    H=P.copy()
    def f(x,ep):
        H[mobile]=x.reshape(-1,3)
        B=H[mobile]
        m=len(H)
        co=np.cos(H[:,2]);si=np.sin(H[:,2])
        dc=co[i]*co[j]+si[i]*si[j];ds=si[i]*co[j]-co[i]*si[j]
        ab=np.sqrt(dc*dc+ep*ep);ac=np.sqrt(ds*ds+ep*ep)
        h=.5*(1+ab+ac)+3.e-7
        dh=.5*(ds*dc/ac-dc*ds/ab)
        dx=H[j,0]-H[i,0];dy=H[j,1]-H[i,1]
        Y=np.stack((co[i]*dx+si[i]*dy,co[i]*dy-si[i]*dx,co[j]*dx+si[j]*dy,co[j]*dy-si[j]*dx))
        a=np.abs(Y);ii=np.argmax(a,axis=0);best=a[ii,np.arange(len(i))]
        d=np.maximum(h-best,0.)
        live=np.flatnonzero(d>0)
        l=i[live];r=j[live]
        v=ii[live];c=np.where(v<2,l,r)
        ff=np.where(v%2==0,co[c],-si[c])
        gg=np.where(v%2==0,si[c],co[c])
        dd=d[live]
        D1=np.sign(Y[v,live])*dd
        rx=ff*D1;ry=gg*D1
        dw=(gg*dx[live]-ff*dy[live])*D1
        def add(ix,v):return np.bincount(ix,weights=v,minlength=m)
        radii=.5*(np.sqrt(co*co+ep*ep)+np.sqrt(si*si+ep*ep))
        dr=.5*co*si*(1./np.sqrt(si*si+ep*ep)-1./np.sqrt(co*co+ep*ep))
        low=np.maximum(0.,radii[:,None]+3e-7-H[:,:2]);up=np.maximum(0.,H[:,:2]+radii[:,None]+3e-7-w)
        gt=dd*dh[live]
        grad=np.stack([add(l,rx)-add(r,rx),add(l,ry)-add(r,ry),add(l,gt)-add(r,gt)+add(c,dw)],1)
        grad[:,:2]+=up-low
        grad[:,2]+=(low+up).sum(1)*dr
        cost=(d@d+np.sum(low*low)+np.sum(up*up))*.5
        return cost,grad[mobile].ravel()
    box=np.tile(np.array([.395,.395,.22]),(len(mobile),1))
    b=list(zip((P[mobile]-box).ravel(),(P[mobile]+box).ravel()))
    x=P[mobile].ravel()
    for ep in (.001,.000002):
        res=minimize(f,x,args=(ep,),method='L-BFGS-B',jac=True,bounds=b,
                     options=dict(ftol=1.e-16,gtol=1.e-10,maxiter=600,maxls=40,maxcor=14))
        x=res.x
        H[mobile]=x.reshape(-1,3)

    return H

from fractions import Fraction as F
def cs(t):
    c=s=0;e=1
    for i in range(25):
        if i%2:s+=e*(-1)**(i//2)
        else:c+=e*(-1)**(i//2)
        e=e*t/(i+1)
    assert abs(e)<F(1,10**18)
    return c,s
def chain(P,D,Q):
    # The following rounded-out guards are checked on both arms before the
    # closed-form bottleneck calculation; all dimensions are in physical units.
    a=F('.72788');c,s=cs(a);e=F('.001')
    assert F('.74658649')<c<F('.74658650') and F('.66528836')<s<F('.66528837')
    assert F('1.41421356')**2<2<F('1.41421357')**2
    assert (c+s)/F('1.41421356')<F('.99835') and (c-s)/F('1.41421356')<F('.05749')
    assert sum(cs(a-2*e))>F('1.411') and sum(cs(2*a+2*e))>F('1.106')
    labels=[221,141,152,153,164,174,175,186,188,206,207]
    radii=[.10]+[.08]*9+[.125]
    arms=[]
    for sign in [1,-1]:
        ids=[int(np.flatnonzero(D==sign*k)[0])for k in labels]
        xy=P[ids,:2]if sign>0 else W-P[ids,1::-1]
        # Use exact decimal coordinates of the template recorded below.
        xx=[[F(repr(float(t)))for t in r]for r in xy]
        z=[(r[0]-t[0],r[1]-t[1])for r,t in zip(xx,xx[1:])]
        assert abs(z[0][0])<F('.028') and F('.999')<z[0][1]<F('1.001')
        assert abs(z[1][0])<F('1.004') and abs(z[1][1])<F('.722')
        assert z[1][0]**2+z[1][1]**2<F('1.24')**2
        assert abs(c*z[1][0]-s*z[1][1])<F('.271')
        assert s*z[1][0]+c*z[1][1]>F('1.2')
        assert all(abs(c*x-s*y)<F('.791') and s*x+c*y>F('.999')for x,y in z[2:])
        assert all(x*x+y*y<F('1.275')**2 for x,y in z[2:])
        assert abs(c*z[-1][0]-s*z[-1][1])<F('.227')
        assert F('0.76')*F('1.414214')<xx[-1][0]-xx[-1][1]<F('.764')*F('1.414213')
        assert F('11.492')*F('1.414214')<sum(xx[-1])<F('11.494')*F('1.414213')
        moves=np.linalg.norm(P[ids,:2]-Q[ids,:2],axis=1)
        assert np.all(moves<radii) and np.max(abs(P[ids[:2],2]))<.001
        assert np.max(abs(P[ids[2:],2]+sign*float(a)))<.001
        arms.append(dict(ids=ids,template=xy.tolist(),actual_displacements=moves.tolist()))
    # See README for the support inequalities. Here one terminal member can
    # be as small as .89, its counterpart and all other chain members full.
    bound=F('14.65')*F('1.414214')-(2*(F('.998')*F('.74658')+F('1.203')+8-F('.012'))-F('.055')-F('1.78')*F('.0575'))/F('.99836')
    lhs=bound+F('.25')*F('.06')
    rhs=(1+F('1.1')*F('.89'))/2
    assert lhs<F('.987')<rhs
    return dict(local_labels=labels,max_xy_euclidean=radii,angle_radius=.001,arms=arms,
                width_ceiling=15.65,seam_longitudinal_max=float(bound),
                max_seam_support=float(lhs),min_required_support=float(rhs))

def audit(path,p,w,extras=(),sizes=()):
    i,j=np.triu_indices(len(p),1)
    gap=sat_pairs(p,p,i,j);v=verts(p)
    assert gap.min()>1.5e-7 and v.min()>1.5e-7 and v.max()<w-1.5e-7
    r=audit_control(path,p,w)
    assert r['n']==len(p)and r['side']<w and len(r['routes'])==4
    info=dict(poses_sha256=sha(path/r['file']),hard_units=len(p),hard_pairs=len(i),min_gap=gap.min(),verification=r)
    if len(extras):
        Q=np.vstack([p,extras]);z=np.r_[np.ones(len(p)),sizes]
        i,j=np.triu_indices(len(Q),1);take=j>=len(p);i=i[take];j=j[take]
        d=Q[j,:2]-Q[i,:2];a,b=Q[i,2],Q[j,2]
        C=abs(np.cos(a-b))+abs(np.sin(a-b))
        def proj(t):
            c,s=np.cos(t),np.sin(t)
            return np.maximum(abs(c*d[:,0]+s*d[:,1]),abs(c*d[:,1]-s*d[:,0]))
        h=np.maximum(proj(a)-.5*(z[i]+C*z[j]),proj(b)-.5*(z[j]+C*z[i]))
        walls=np.minimum(Q[:,:2],w-Q[:,:2]).min(1)-z*hv(Q)
        assert h.min()>1e-7 and walls.min()>1e-7
        info['partial']=dict(gauges=np.c_[extras,sizes].tolist(),gauge_pairs=len(i),min_gap=h.min(),min_wall=walls.min())
    return info
def main():
    out=Path(sys.argv[1])if len(sys.argv)>1 else Path(__file__).parent
    out.mkdir(exist_ok=True,parents=True)
    P,D=raw(W)
    assert (len(U),len(B),len(X),len(Y),len(Z))==(174,54,13,79,29)
    assert len(P)==229 and len(set(D.tolist()))==229
    i,j=np.triu_indices(len(P),1);g=sat_pairs(P,P,i,j)
    bad=np.flatnonzero(g<0)
    assert len(bad)==7 and verts(P).min()>1e-7 and verts(P).max()<W-1e-7
    obstructions=[[int(D[i[k]]),int(D[j[k]]),g[k]] for k in bad]
    cut=set(np.flatnonzero(np.isin(D,[-198,-207])))
    short,V0=support(P,cut)
    sel=np.array([i not in cut for i in range(len(P))])
    assert V0 is not None and 1-short>.808809
    proof=chain(P,D,V0)
    baseline=audit(out/'held',held(),W,[[6.2960497,6.3586461,.0000033]],[.52356])
    branch=audit(out/'recut',V0[sel],W,V0[~sel],[.808809,.808809])
    # Full size, same opposing recut; one fixed-bearing and one one-shot
    # angle release. Both are negative controls, not admission witnesses.
    excess,Q=support(P,set())
    fixed=audit(out/'rigid_full',Q,W+excess)
    flexible=power(P,D,W)
    excess1,M=support(flexible,set())
    release=audit(out/'released_full',M,W+excess1)
    data=dict(board='735eb17',pins=pins,source_width=S,gate=W,incumbent=L,score_offer=False,
              recut_labels=D.tolist(),failed_initial_contacts=obstructions,chain=proof,held=baseline,
              recut=branch,rigid_full=fixed,released_full=release)
    (out/'receipt.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print([(a['hard_units'],a['verification']['side'],a.get('partial',{}).get('min_gap'))for a in (baseline,branch,fixed,release)])
    print('chain',proof['max_seam_support'],proof['min_required_support'])
    print('cpu',process_time()-tick)
    assert process_time()-tick<30
if __name__=='__main__':main()

