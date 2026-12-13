"""n190 vacancy-label contact grammar. No fixed centers in its proof."""
import argparse,hashlib,itertools,json,math
from collections import deque
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_array,eye_array,hstack,vstack
from scipy.spatial import cKDTree
from ..ultra_318.strike import V20,fold,sat_pairs,validate

K=14
N=190
WIDTH=(14.,13.992)
AMP_MAX=math.tan(math.pi/8)
EPS=3e-8
PATTERNS={
    'corners_center':((0,0),(13,13),(0,13),(13,0),(5,6),(8,7)),
    'rim_cycle':((0,3),(3,13),(13,10),(10,0),(5,5),(8,8)),
    'offset_six':((1,1),(3,9),(5,5),(8,11),(10,3),(12,7)),
    'paired_cross':((1,6),(6,12),(12,7),(7,1),(4,5),(9,8)),
    'diagonal_waist':((0,0),(2,2),(5,5),(8,8),(11,11),(13,13)),
}
FIELDS=('longitudinal','transverse','skew')
OWNERS=('small','large','weave')
FOCUS=8
NODES=66

def labels(pattern,field):
    holes=PATTERNS[pattern]
    ij=np.array([p for p in itertools.product(range(K),repeat=2) if p not in holes],dtype=int)
    charges=np.array([1.,-1.,1.,-1.,1.,-1.])
    def cx(P):return P[:,0]+1j*P[:,1]
    d=cx(ij)[:,None]-cx(np.asarray(holes))[None,:]
    field_val=(1./d)@charges
    if field=='longitudinal':f=field_val.real
    elif field=='transverse':f=field_val.imag
    elif field=='skew':
        f=(field_val.real+field_val.imag)/np.sqrt(2)+.052*(ij[:,0]-ij[:,1])
    else: raise ValueError(field)
    f=f-np.median(f)
    q=np.round(np.clip(f/np.quantile(abs(f),.86),-1.,1.),5)
    assert len(ij)==N and np.max(abs(q))<=1.
    return ij,q

def skeleton(ij,q,owner,diags=False):
    edges=[]
    D={tuple(z):i for i,z in enumerate(ij)}
    for ax in (0,1):
        for lane in range(K):
            row=np.flatnonzero(ij[:,1-ax]==lane)
            row=row[np.argsort(ij[row,ax])]
            edges.extend((i,j,ax) for i,j in zip(row[:-1],row[1:]))
    if diags:
        ref=2*np.arctan(.27*q)
        for k,(i,j) in enumerate(ij):
            for d in (-1,1):
                e=D.get((i+1,j+d))
                if e is None:continue
                theta=(ref[k]+ref[e])*.5
                dloc=np.array([1.,d])@np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
                ax=int(abs(dloc[1])>abs(dloc[0]))
                edges.append((e,k,ax) if ax==1 and d==-1 else (k,e,ax))
    edges=np.asarray(edges,int)
    i,j,ax=edges.T
    if owner=='small':k=np.where(abs(q[i])<=abs(q[j]),i,j)
    elif owner=='large':k=np.where(abs(q[i])>=abs(q[j]),i,j)
    elif owner=='weave':k=np.where((ij[i].sum(axis=1)+ax)%2==0,i,j)
    else:raise ValueError(owner)
    return np.c_[edges,k,np.ones(len(edges),int)]

def angular_discount(q,t):
    theta=abs(2*np.arctan(q*t));w=np.cos(theta)+np.sin(theta)
    return float(np.sum((w-1)/(w+1)))

def minamp(q,L):
    # At any L'<14 the slice inequality with thirteen unit-spaced
    # vertical lines gives discount at least N-13L'. L is an upper bound.
    c=N-(K-1)*L
    if angular_discount(q,AMP_MAX)<c-1e-8:return None
    a,b=0.,AMP_MAX
    for _ in range(57):
        m=(a+b)*.5
        if angular_discount(q,m)<c-2e-8:a=m
        else:b=m
    return max(0.,a-3e-10)

class Grammar:
    def __init__(self,ij,q,ee,L):
        self.ij,self.q,self.ee,self.L=ij,q,np.asarray(ee,int),L
        self.i,self.j,self.ax,self.own,self.sign=self.ee.T
        self.N=len(q);self.n=len(ee)
        self.rad=(L-1)*.5+EPS
        r=np.arange(self.n)
        self.ri=np.r_[np.repeat(r,4),self.n+np.arange(4*N)]
        self.ci=np.r_[np.c_[2*self.i,2*self.i+1,2*self.j,2*self.j+1].ravel(),np.repeat(np.arange(2*N),2)]
        self.walls=np.tile([1.,-1.],2*N)
        self.t_col=coo_array((np.ones(self.n+4*N),(np.arange(self.n+4*N),np.zeros(self.n+4*N,int))),shape=(self.n+4*N,1)).tocsc()
    def angle(self,t):
        th=2*np.arctan(self.q*t)
        d=2*self.q/(1+(self.q*t)**2)
        return th,d
    def coeff(self,t):
        th,dth=self.angle(t)
        sign=np.sign(self.q)
        radius=.5*(np.cos(th)+sign*np.sin(th))
        dr=.5*(-np.sin(th)+sign*np.cos(th))*dth
        z=th[self.own]+self.ax*np.pi/2
        n=self.sign[:,None]*np.c_[np.cos(z),np.sin(z)]
        dn=dth[self.own,None]*self.sign[:,None]*np.c_[-np.sin(z),np.cos(z)]
        dt=th[self.j]-th[self.i];sg=np.sign(self.q[self.j]-self.q[self.i]);dd=dth[self.j]-dth[self.i]
        h=.5*(1+np.cos(dt)+sg*np.sin(dt))
        dh=.5*(-np.sin(dt)+sg*np.cos(dt))*dd
        c=np.r_[np.c_[n,-n].ravel(),self.walls]
        cp=np.r_[np.c_[dn,-dn].ravel(),np.zeros(4*N)]
        b=np.r_[-h+EPS,np.repeat(self.L/2-radius+EPS,4)]
        bp=np.r_[-dh,np.repeat(-dr,4)]
        shape=(self.n+4*N,2*N)
        A=coo_array((c,(self.ri,self.ci)),shape=shape).tocsc()
        Ap=coo_array((cp,(self.ri,self.ci)),shape=shape).tocsc()
        return A,b,Ap,bp
    def second(self,hi,w):
        mag=abs(self.q);qm=np.maximum(mag[self.i],mag[self.j]);dif=abs(self.q[self.j]-self.q[self.i])
        normal=4*mag**2+4*mag**3*hi
        # |theta_j'-theta_i'| <=2|qj-qi|;
        # |theta_j''-theta_i''| <=12 hi qmax² |qj-qi|.
        hit=(4*dif*dif+12*hi*qm*qm*dif)/np.sqrt(2)
        db=np.r_[hit,np.repeat(normal/np.sqrt(2),4)]
        a2=w[:self.n]*normal[self.own]
        slope=np.bincount(self.i,weights=a2,minlength=N)+np.bincount(self.j,weights=a2,minlength=N)
        return float(w@db),np.repeat(slope,2)
    def stress(self,t):
        A,b,Ap,bp=self.coeff(t)
        lin=hstack([A,self.t_col]).tocsc()
        D=2*N
        z=linprog(np.r_[np.zeros(D),-1.],A_ub=lin,b_ub=b,
                bounds=[(-self.rad,self.rad)]*D+[(None,None)],method='highs',
                options=dict(primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9))
        if not z.success:raise RuntimeError(('stress program',z.message))
        w=np.maximum(0.,-np.asarray(z.ineqlin.marginals))
        return float(z.x[-1]),w,z.x[:-1].reshape(-1,2),(A,b,Ap,bp)
    def panel(self,lo,hi,w,c=None):
        mid=(lo+hi)*.5;r=(hi-lo)*.5
        A,b,Ap,bp=self.coeff(mid) if c is None else c
        u=A.T@w;up=Ap.T@w
        z=float(b@w);zp=float(bp@w)
        eps2,v=self.second(hi,w)
        U=max(z+sg*r*zp+self.rad*np.sum(abs(u+sg*r*up)) for sg in (-1,1))
        return float(U+.5*r*r*(eps2+self.rad*np.sum(v))+1e-7)
    def pull(self,t,archetype=True):
        """Feasible centers, optionally tie-broken constructively by L1 distance."""
        A,b,_,_=self.coeff(t);n=2*N
        if not archetype:
            z=linprog(np.zeros(n),A_ub=A,b_ub=b,bounds=[(-self.rad,self.rad)]*n,method='highs')
        else:
            I=eye_array(n,format='csc')
            Z=coo_array((A.shape[0],n)).tocsc()
            mat=vstack([hstack([A,Z]),hstack([I,-I]),hstack([-I,-I])]).tocsc()
            label=(self.ij-6.5).ravel()*.96
            z=linprog(np.r_[np.zeros(n),np.ones(n)],A_ub=mat,b_ub=np.r_[b,label,-label],
                       bounds=[(-self.rad,self.rad)]*n+[(0,None)]*n,method='highs',
                       options=dict(primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9))
        if not z.success:return None
        return np.c_[z.x[:n].reshape(-1,2)+self.L/2,self.angle(t)[0]]

def stats(P,L):
    if P is None:return None
    ij=cKDTree(P[:,:2]).query_pairs(1.415,output_type='ndarray')
    i,j=ij.T;g=sat_pairs(P,P,i,j)
    w=.5*(abs(np.cos(P[:,2]))+abs(np.sin(P[:,2])))
    side=np.ptp(np.r_[P[:,:2]-w[:,None],P[:,:2]+w[:,None]],axis=0).max()
    return dict(pairs=len(g),overlaps=int(np.sum(g<-1e-7)),max_overlap=float(max(0.,-np.min(g))),
        width=float(side),min_wall_margin=float(np.min(np.minimum(P[:,:2],L-P[:,:2])-w[:,None])))

def close(grammar,lo,hi,out=None):
    nodes=[(lo,hi,0)];panels=[];open0=[];done=0
    candidate=[]
    while nodes and done<NODES:
        a,b,d=nodes.pop(0);t=(a+b)*.5
        slack,w,x,c=grammar.stress(t);done+=1
        z=grammar.panel(a,b,w,c)
        if z<0:
            s=np.flatnonzero(w>1e-13)
            panel=dict(lo=a,hi=b,upper=z,mid_slack=slack,owners=s.tolist(),weight=w[s].tolist())
            # Digital decimal certificate uses the archived finite weights.
            # Thresholding changes the bound slightly, so verify again.
            clean=np.zeros_like(w);clean[s]=w[s]
            panel['upper']=grammar.panel(a,b,clean,c)
            if panel['upper']<0:
                panels.append(panel)
                continue
        if slack>=5e-8:
            candidate.append((slack,t))
            # Do not keep bisecting a definitely feasible relaxed interval
            # just to inflate the interval counter.
            if d>=3:open0.append((a,b,d));continue
        if d>=13:open0.append((a,b,d));continue
        nodes.extend([(a,t,d+1),(t,b,d+1)])
    return dict(nodes=done,closed=panels,unresolved=[*open0,*nodes],lo=lo,hi=hi,
                candidate=[list(z) for z in sorted(candidate,reverse=True)[:5]],
                closed_length=sum(p['hi']-p['lo'] for p in panels))

def row_data(record,L,diags=None):
    ij,q=labels(record['pattern'],record['field'])
    if diags is None:diags=bool(record.get('diagonals',False))
    return Grammar(ij,q,skeleton(ij,q,record['owner'],diags),L)

def coast(g,t):
    P=g.pull(t)
    return stats(P,g.L),P

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('out',type=Path);args=a.parse_args();out=args.out
    out.mkdir(exist_ok=True,parents=True)
    assert hashlib.sha256(Path('autoresearch/common/official_v20.ipynb').read_bytes()).hexdigest()==V20
    record=[]
    for pat,field,owner in itertools.product(PATTERNS,FIELDS,OWNERS):
        r=dict(pattern=pat,field=field,owner=owner)
        g=row_data(r,14.)
        lo=minamp(g.q,14.)
        if lo is None:continue
        curve=[]
        for t in np.linspace(lo,AMP_MAX,9):
            slack,w,x,_=g.stress(t)
            curve.append([float(t),slack])
        t,s=max(curve,key=lambda z:z[1])
        r.update(lo=lo,wide_band_edges=g.n,curve=curve,best_lambda=t,best_sample_slack=s)
        record.append(r)
        if len(record)%5==0:print('coarse scans',len(record),'best',max(y['best_sample_slack'] for y in record),flush=True)
    (out/'screen.json').write_text(json.dumps(record,indent=2)+'\n')
    checks=[]
    # Distinct geometry among high scoring families, not repeated signs from one.
    seen=set()
    for r in sorted(record,key=lambda r:-r['best_sample_slack']):
        sign=(r['pattern'],r['field'])
        if sign in seen:continue
        seen.add(sign)
        checks.append(r)
        if len(checks)>=FOCUS:break
    panels=[];witnesses=[]
    for r in checks:
        g=row_data(r,14.)
        d=close(g,r['lo'],AMP_MAX)
        r2=dict(meta=r,L=14.,band=d)
        # Clear diagnostics of whether the rank-only relaxed layout has
        # unmodelled collisions; no nonlinear completed pose search here.
        tests=[]
        T=np.unique([r['best_lambda'],*[k[1] for k in d['candidate']]])
        for t in T[:5]:
            if g.stress(t)[0]<1e-8:continue
            u,P=coast(g,t)
            tests.append(dict(amplitude=float(t),stats=u))
        if tests:r2['relaxation_diagnostic']=tests
        panels.append(r2)
        print('panels',r['pattern'],r['field'],r['owner'],'nodes',d['nodes'],'closed',len(d['closed']),'unresolved',len(d['unresolved']),
              'diag overlap',min((v['stats']['overlaps'] for v in tests if v['stats'] is not None),default=None),flush=True)
        (out/'panels.json').write_text(json.dumps(panels,indent=2)+'\n')
    print('preflight complete',flush=True)
if __name__=='__main__':main()
