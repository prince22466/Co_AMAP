"""Sealed n182-only distributed center profile calibration with a true SAT graph."""
import argparse,csv,heapq,itertools,math,warnings
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from autoresearch.common.geometry import bounds
from autoresearch.temp8.dotty_1.n115_material_transport.transport import exact,gaps,routes
from autoresearch.temp8.dotty_1.interior_excision.cut import SOURCE,h,inp
from autoresearch.temp8.dotty_1.n86_cavity.cavity import sat,sha,save

ROOT=Path(__file__).parent
N=182
W=12.977053
W0=12.97705
C=(1.18,1.48,1.86)
EPS=3e-9
RIG=2e-7
BITS=(1<<N)-1
ARMS=('adaptive_rank','uniform_window','sharp_straight','global_linear')
def sealed_source(path):
    assert sha(path)==SOURCE
    raw=[]
    with path.open('rb') as f:
        assert next(f).startswith(b'id,n,square_id')
        for line in f:
            # Other configurations are never parsed, indexed by angle, or exposed to the search.
            fields=line.strip().split(b',',2)
            n=int(fields[1])
            if n==N:
                k,*v=fields[2].decode().split(',')
                assert int(k)==len(raw)
                raw.append(tuple(v))
            elif n>N:
                break
    assert len(raw)==N
    p,ds=inp(np.asarray(raw,float))
    return raw,p,ds
def phases(P,k,L,delta):
    x=P[:,k];R=h(P[:,2]);u=np.r_[x-R-delta/2,x+R+delta/2]
    knots=np.linspace(2.2,L-2.2,9)
    ans=[]
    for a,b in zip(knots[:-1],knots[1:]):
        z=np.unique(np.clip(np.r_[u,a,b,(a+b)*.5],a+1e-5,b-1e-5))
        z=np.r_[z,(z[1:]+z[:-1])*.5]
        overlap=np.maximum(0.,np.minimum(x[None,:]+R[None,:],z[:,None]+delta/2)
                         -np.maximum(x[None,:]-R[None,:],z[:,None]-delta/2))
        value=(overlap>1e-8).sum(1)+.0001*np.sum(overlap,axis=1)
        ix=min(range(len(z)),key=lambda i:(value[i],abs(z[i]-(a+b)/2),z[i]))
        ans.append(float(z[ix]))
    assert len(ans)==8
    return ans
def profile(P,a,L,center,opposite,d0,d1):
    x=P[:,a];y=P[:,1-a];R=h(P[:,2]);K=np.linspace(0,L,9)
    off=np.linspace(-.76,.76,9);D=center+off
    occup=np.maximum(0.,np.minimum(x[None,:]+R[None,:],D[:,None]+d0/2)
           -np.maximum(x[None,:]-R[None,:],D[:,None]-d0/2))/(2*R[None,:])
    SHARE=1.-.52*np.maximum(0.,1.-abs(y-opposite)/(.90+d1/2))
    loc=np.maximum(0.,1.-abs(y[None,:]-K[:,None])/2.0)
    cost=(loc*SHARE[None,:])@occup.T+.26*abs(off)[None,:]
    transition=abs(off[:,None]-off[None,:]);A=.60*transition+.40*transition**2
    A[transition>.390001]=np.inf
    opt=cost[0];prev=[]
    for b in cost[1:]:
        c=opt[:,None]+A
        prev.append(np.argmin(c,axis=0));opt=b+c.min(0)
    j=int(opt.argmin());path=[j]
    for v in reversed(prev):j=int(v[j]);path.append(j)
    return np.interp(y,K,D[path[::-1]]),[float(k)for k in D[path[::-1]]]
def mono(t):
    # Unit cumulative trapezoid, derivative <=1/.88 with C1 shoulders.
    u=np.clip(t,0.,1.)
    eps=.12
    return np.where(u<eps,u*u/(2*eps),
          np.where(u>1-eps,1-eps-(1-u)*(1-u)/(2*eps),u-eps/2))/(1-eps)
def map_centers(P,sp,d,x,y,z,arm,knots):
    Q=P.copy()
    if arm=='global_linear':
        Q[:,:2]*=W0/sp
    else:
        for a,c in enumerate((x,y)):
            A=P[:,a]-c
            if arm=='sharp_straight':F=(A>=0).astype(float)
            elif arm=='uniform_window':F=mono(.5+A/(z*d[a]))
            else:F=mono(.5+(P[:,a]-knots[a])/(z*d[a]))
            Q[:,a]-=d[a]*F
    R=h(Q[:,2]);Q[:,:2]=np.clip(Q[:,:2],R[:,None]+8e-9,W0-R[:,None]-8e-9)
    return Q
def listbit(k):
    while k:
        v=k&-k;yield v.bit_length()-1;k^=v
def adj(E):
    g=[0]*N
    for i,j in E:
        i=int(i);j=int(j)
        g[i]|=1<<j;g[j]|=1<<i
    return g
def indep(G,Q,tag):
    a=tuple(abs(Q[:,2]));b=tuple(np.max(abs(Q[:,:2]-W0*.5),axis=1));R=[]
    for mode in range(3):
        live=BITS;A=[]
        while live:
            v=min(listbit(live),key=lambda j:(((G[j]&live).bit_count()),(a[j]if mode==0 else (b[j]if mode==1 else -b[j])),j))
            live&=~(G[v]|(1<<v));A.append(v)
        R.append(tuple(sorted(A)))
    return max(R,key=lambda ij:(len(ij),ij))
def match(E,Q,t):
    # Any explicitly disjoint set of penetrations entails that many removals.
    G=adj(E)
    a=np.asarray([v.bit_count()for v in G])
    B=[]
    for key in (lambda k:(a[k[0]]+a[k[1]],k[0],k[1]),
                lambda k:(-t[k],a[k[0]]+a[k[1]],k[0],k[1]),
                lambda k:(min(a[k[0]],a[k[1]]), max(a[k[0]],a[k[1]]),k[1],k[0])):
        Z=0;C=[]
        for i,j in sorted(E,key=key):
            bits=(1<<i)|(1<<j)
            if bits&Z:continue
            Z|=bits;C.append((i,j))
        # One matched edge i-j may be replaced by two to distinct free physical labels.
        for k,(i,j) in enumerate(tuple(C)):
            L=(G[i]&~Z);R=(G[j]&~Z)
            if L and R and (L|R).bit_count()>1:
                a0=next(listbit(L));R&=~(1<<a0)
                if not R:a0=next(listbit(L&~R&~(1<<a0)));R=G[j]&~Z&~(1<<a0)
                b0=next(listbit(R));Z|=(1<<a0)|(1<<b0)
                C[k]=(min(i,a0),max(i,a0));C.append((min(j,b0),max(j,b0)))
        B.append(tuple(sorted(C)))
    return max(B,key=lambda p:(len(p),p))
def analyze(Q,k):
    e,g=gaps(Q);e0=e[g>EPS];e1=[tuple(map(int,t))for t in e[g>RIG]]
    G=adj(e0)
    r=indep(G,Q,k)
    M=match(e1,Q,{t:float(v)for t,v in zip(e1,g[g>RIG])})
    return dict(graph_edges=len(e0),certain_conflicts=len(e1),retained=len(r),matching_upper=N-len(M),
       raw_SAT_peak=float(max(g,default=0.)),shape_preserved_count=len(Q)),r,M,e0
def optimize(e,old):
    if not len(e):return old,'empty_graph'
    a=np.arange(len(e))
    G=coo_matrix((np.ones(2*len(e)),(np.repeat(a,2),e.ravel())),shape=(len(e),N)).tocsc()
    obj=1.+np.arange(N)*1e-8
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options detected')
        q=milp(obj,integrality=np.ones(N),bounds=Bounds(0.,1.),
           constraints=LinearConstraint(G,1.,np.inf),options=dict(time_limit=.22,node_limit=32,threads=1))
    if q.x is None:return old,f'no_primal_status_{q.status}'
    keep=q.x<.5
    if np.any(keep[e[:,0]]&keep[e[:,1]]):return old,'invalid_primal_discarded'
    r=tuple(np.flatnonzero(keep).tolist())
    return (r if len(r)>=len(old)else old),f'status_{q.status}'
def extension(Q,J):
    F=Q[list(J)];missing=sorted(set(range(N))-set(J))
    C=[];I=[]
    off=np.array(list(itertools.product([-.23,-.09,0.,.09,.23],repeat=2)))
    for i in missing:
        row=Q[i]
        for a in sorted(set([float(row[2]),0.,np.pi/4,-np.pi/4])):
            r=h(a)
            x=np.clip(row[None,:2]+off,r+3e-6,W0-r-3e-6)
            C.extend(np.c_[x,np.full(len(x),a)]);I.extend([i]*len(x))
    if not C:return None
    C=np.asarray(C)
    v=np.concatenate([sat(c,F).min(1)for c in np.array_split(C,1+len(C)//160)])
    wall=(np.minimum(C[:,:2],W0-C[:,:2])-h(C[:,2])[:,None]).min(1)
    K=np.minimum(v,wall);i=int(K.argmax())
    r=dict(tested=len(C),pose=C[i].tolist(),from_discarded_label=I[i],true_base_SAT_gap=float(v[i]),
           true_wall_gap=float(wall[i]),passing=bool(K[i]>=1e-6))
    return r,np.r_[F,C[i][None,:]]if r['passing']else None
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("baseline",type=Path);a.add_argument("out",type=Path);z=a.parse_args();D=z.out
    D.mkdir(parents=True,exist_ok=True)
    raw,P,sp=sealed_source(z.baseline);d=sp-W0
    H=[phases(P,k,sp[k],d[k])for k in (0,1)]
    banks={k:[]for k in ARMS}
    tested=[]
    for i,(x,y) in enumerate(itertools.product(*H)):
        qx,kx=profile(P,0,sp[1],x,y,d[0],d[1])
        qy,ky=profile(P,1,sp[0],y,x,d[1],d[0])
        for a,s in [('sharp_straight',1.),*itertools.product(ARMS[:2],C),*([('global_linear',1.)]if i==0 else [])]:
            Q=map_centers(P,sp,d,x,y,s,a,(qx,qy))
            g,r,m,E=analyze(Q,i)
            g.update(arm=a,cut_anchors=[x,y],case=i,width_multiplier=s,
                rank_profile_knots=[kx,ky]if a=='adaptive_rank'else None)
            banks[a].append((Q,r,m,E,g))
            tested.append(g)
    print('scanned',[(a,len(v),max(g['retained']for Q,r,m,E,g in v),max(g['matching_upper']for Q,r,m,E,g in v))for a,v in banks.items()],flush=True)
    raw_control=exact(P,13.972,D,'warm_original_n182')
    assert raw_control['side']
    output=[]
    passed=[]
    for a,v in banks.items():
        # Prioritize the tightest detected proof envelopes among largest physical survivors.
        S=sorted(v,key=lambda e:(e[4]['retained'],e[4]['matching_upper'],-e[4]['graph_edges'],-e[4]['case']),reverse=True)[:6]
        test=[]
        for Q,J,M,E,g in S:
            sol,status=optimize(E,J)
            assert len(sol)<=g['matching_upper']
            test.append((Q,sol,M,g,status))
        rr=[]
        for Q,J,M,g,status in sorted(test,key=lambda q:(len(q[1]),q[3]['matching_upper'],-q[3]['case']),reverse=True)[:2]:
            seq=f"{a}_{g['case']}_{g['width_multiplier']}".replace('.','p')
            V=Q[list(J)];e,t=gaps(V)
            assert max(t,default=0.)<=EPS+1e-12
            E=exact(V,W,D,seq)
            assert E['side'] and E['side']<=W
            r=dict(spec=g,exact=E,kept_original_labels=list(J),near_wall_actual_minimum_clearance=float(np.min(np.minimum(V[:,:2],W0-V[:,:2])-h(V[:,2])[:,None])),
              solver_status=status,disjoint_hit_edges_for_this_transform=M,extension=None)
            H0=extension(Q,J)
            if H0 is not None:
                D0,C0=H0
                r['extension']=D0
                if C0 is not None:
                    B=exact(C0,W,D,seq+'_full_entrant')
                    assert B['side'] and B['side']<=W
                    D0['exact']=B
            gate=(E['n']>=156 or (E['n']>=154 and r['extension'] and r['extension'].get('exact')))
            r['passes_benchmark_gate']=bool(gate and a=='adaptive_rank')
            if r['passes_benchmark_gate']:passed.append(r)
            rr.append(r)
        output.extend(rr)
        print(a,[(r['exact']['n'],r['exact']['side'],(r['extension']or {}).get('true_base_SAT_gap'))for r in rr],flush=True)
    save(D/'receipt.json',dict(spec_sha256=sha(ROOT/'preregister.json'),parent_sha256=SOURCE,baseline_n182_routes=routes(N,raw),
        source_span=sp.tolist(),wall=W,model_wall=W0,benchmark_n156_side_scalar=12.9770530875,source_control=raw_control,
        tested_center_profiles=tested,exact_results=output,passed=passed,read_n156_pose_rows=False,
        fits_run=False,scope='certified maximum compatible subset upper only where fixed-map robust matching supports it'))
if __name__=='__main__':main()
