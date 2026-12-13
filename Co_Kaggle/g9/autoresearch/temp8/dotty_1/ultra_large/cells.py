"""Test actual axis-cell feasibility around each surviving two-grain placement, before any fill search."""
import argparse, itertools, json, math
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from .joint import outfaces
from ..vacancy_relax import check, repair_uniform
from ..ultra_exchange.multi_exchange import gate
S=Path(__file__).parent
EPS=2e-8
BL=np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])
def grain_rows(grain,c,theta):
    m,n=grain['m'],grain['n'];R=outfaces(theta)
    z=(np.array([(i,j) for i in range(m) for j in range(n)])-(np.array([m,n])-1)/2)@R+c
    return np.c_[z,np.full(len(z),theta)]
def obstacle(grain,c,theta):
    # Separating axis can come from either the rectangle or the axis tile.
    R=outfaces(theta);A=np.r_[R,-R,BL]
    U=.5*(abs(A@R.T)@np.array([grain['m'],grain['n']])+np.sum(abs(A),axis=1))+A@c
    return A,U
def cells(markers,L,ob1,ob2,retain=False):
    # A placed axis square contains its marker iff center is in the marker's
    # closed unit cell. Allow a guard in the necessary-feasibility test.
    k=len(markers)
    lo=np.maximum(markers-.5,-L/2+.5)-EPS
    hi=np.minimum(markers+.5,L/2-.5)+EPS
    W=np.c_[hi[:,0],-lo[:,0],hi[:,1],-lo[:,1]]
    okay=np.zeros(k,bool)
    cc=[]
    A,H=ob1
    B,J=ob2
    # Cheap rejection: at least one separating axis must be achievable
    # from the clipped cell for each obstacle, then test both simultaneously.
    S1=hi@np.maximum(A,0).T+lo@np.minimum(A,0).T>=H-2*EPS
    S2=hi@np.maximum(B,0).T+lo@np.minimum(B,0).T>=J-2*EPS
    for i,j in itertools.product(range(len(A)),range(len(B))):
        keep=np.flatnonzero(S1[:,i]&S2[:,j]&(True if retain else ~okay))
        if not len(keep):continue
        D=np.r_[BL,-A[i:i+1],-B[j:j+1]]
        P,Q=np.triu_indices(6,1)
        K=np.stack((D[P],D[Q]),axis=1)
        kk=abs(np.linalg.det(K))>1e-10
        inv=np.linalg.inv(K[kk]);u=P[kk];v=Q[kk]
        E=np.c_[W[keep],np.broadcast_to([-H[i]+EPS,-J[j]+EPS],(len(keep),2))]
        z=np.einsum('tij,ntj->nti',inv,np.stack((E[:,u],E[:,v]),axis=-1))
        O=np.max(z@D.T-E[:,None,:],axis=2)<=EPS
        okay[keep[np.any(O,axis=1)]]=True
        if retain and np.any(O):
            cc.append(z[O])
            # Centroid and marker itself, when allowed, add strict interior sites.
            for l in np.flatnonzero(np.any(O,axis=1)):
                cc.append(z[l,O[l]].mean(axis=0,keepdims=True))
                mid=markers[keep[l]:keep[l]+1]
                if np.max(mid@D.T-E[l])<=EPS:cc.append(mid)
    return int(sum(okay)),(np.r_[tuple(cc)] if cc else None)
def greeds(L,coords,ob,rng):
    # Retain exact geometric sites and count strict non-overlap; no nonlinear
    # relaxation or grid-score claims for a mere marker upper bound.
    p=np.unique(np.round(coords,10),axis=0)
    k=(np.max(abs(p),axis=1)<=L/2-.5+1e-8)
    for A,H in ob:
        k &= np.max(p@A.T-H,axis=1)>=-6e-10
    p=p[k]
    if not len(p):return p
    from scipy.sparse import coo_matrix
    i,j=cKDTree(p).query_pairs(1.415,output_type='ndarray').T
    k=np.max(abs(p[i]-p[j]),axis=1)<1-2e-10;i,j=i[k],j[k]
    degree=np.bincount(np.r_[i,j],minlength=len(p))
    N=coo_matrix((np.ones(len(i)*2),(np.r_[i,j],np.r_[j,i])),shape=(len(p),len(p))).tocsr()
    best=[]
    for scale in (0.,.9,1.8,3.8):
        for t in range(1 if scale==0 else 8):
            seq=np.argsort(np.log1p(degree)+scale*rng.gumbel(size=len(p)),kind='stable')
            dead=np.zeros(len(p),bool);ids=[]
            for x in seq:
                if dead[x]:continue
                ids.append(x);i0,i1=N.indptr[x:x+2]
                dead[N.indices[i0:i1]]=True
            if len(ids)>len(best):best=ids
    return p[best]
def packed(P,fn):
    r,w=check(repair_uniform(P)[0]);assert r is not None
    return dict(count=len(P),side=w,route=gate(fn,len(P),r))
def positive(O):
    L=2+1/math.sqrt(2)+2e-6
    m=np.array([[-.5,-.5],[-.5,.5],[.5,-.5],[.5,.5]])
    first=dict(m=1,n=1);center=np.zeros(2);theta=np.pi/4
    A,H=obstacle(first,center,theta)
    # A second artificial rectangle is remote so this analytic single-diamond
    # fixture specifically covers the marker clipping and full constructive fill.
    D,U=obstacle(first,np.array([20.,20.]),.2)
    nn,C=cells(m,L,(A,H),(D,U),True)
    p=greeds(L,C,[(A,H),(D,U)],np.random.default_rng(8155))
    assert nn==4 and len(p)==4
    return packed(np.r_[grain_rows(first,center,theta),np.c_[p,np.zeros(len(p))]],O/'control5.csv')
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--out',required=True)
    arg=a.parse_args()
    o=Path(arg.out);o.mkdir(parents=True,exist_ok=True)
    al=json.loads((S/'joint.json').read_text())
    out=dict(control=positive(o),cases=[])
    for r in al:
        L=r['L'];n=r['n'];k=math.floor(L)
        g=np.arange(k)-(k-1)/2
        m=np.array(list(itertools.product(g,g)))
        delta=(1-(L-k))*.41
        phases=[(0.,0.),(delta,delta),(-delta,delta),(delta,-delta),(-delta,-delta)]
        cases=[];plans=[]
        for i,z in enumerate(r['surviving']):
            p,q=z['a'],z['b'];cc=z['best']
            c1,c2=np.asarray(cc['centerA']),np.asarray(cc['centerB'])
            t1,t2=cc['angular']
            b1,b2=obstacle(p,c1,t1),obstacle(q,c2,t2)
            heights=[]
            for u in phases:
                A,C=cells(m+u,L,b1,b2)
                heights.append(A+p['area']+q['area'])
            row=dict(index=i,marker_phase_conditional_uppers=heights,best_upper=min(heights))
            cases.append(row);plans.append((row['best_upper'],i,b1,b2,p,q,c1,c2,t1,t2))
        top=[]
        for b,i,A,B,p,q,c1,c2,t1,t2 in sorted(plans,key=lambda z:-z[0])[:min(7,len(plans))]:
            coords=[]
            for u in phases:
                _,C=cells(m+u,L,A,B,True)
                if C is not None:coords.append(C)
            if not coords:continue
            pp=greeds(L,np.vstack(coords),[A,B],np.random.default_rng(n*329+i))
            pts=np.r_[grain_rows(p,c1,t1),grain_rows(q,c2,t2),np.c_[pp,np.zeros(len(pp))]]
            top.append(dict(i=i,count=len(pts),points=pts))
        best=max(top,key=lambda z:z['count']) if top else None
        R=dict(n=n,L=L,cases=cases,fixed_pose_count=len(cases),max_fixed_pose_upper=max((z['best_upper'] for z in cases),default=None))
        if best is not None:
            R['best_constructed']=packed(best['points'],o/f'witness_{n}.csv')
            R['best_constructed']['placement_index']=best['i']
        out['cases'].append(R)
        print({q:v for q,v in R.items() if q not in ('cases','best_constructed')},R.get('best_constructed',{}).get('count'),flush=True)
        (o/'receipt.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
