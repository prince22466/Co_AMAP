"""Herringbone shear and rigorous all-bearing entrant test, S13 n172 only."""
import sys,json,hashlib,math,csv,warnings
from pathlib import Path
from itertools import product,combinations
import numpy as np
from scipy.optimize import linprog,milp,Bounds,LinearConstraint
from scipy.sparse import coo_matrix
from autoresearch.temp8.dotty_1.n115_material_transport.transport import routes,wrap,exact
from autoresearch.temp8.dotty_1.vacancy_relax import repair_uniform

def save(f,o):f.write_text(json.dumps(o,indent=2,allow_nan=False,default=lambda t:t.tolist())+'\n')
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def polygon(q,w):
    corners=.5*np.array([[-1,-1],[-1,1],[1,1],[1,-1]])
    u=np.stack((np.cos(q[:,2]),np.sin(q[:,2])),axis=1)
    axes=np.stack((u,u[:,::-1]*[-1,1]),axis=1);pts=q[:,None,:2]+corners@axes
    i,j=np.triu_indices(len(q),1)
    A=np.concatenate((axes[i],axes[j]),axis=1).transpose(0,2,1)
    a=pts[i]@A;b=pts[j]@A
    sep=np.maximum(a.min(1)-b.max(1),b.min(1)-a.max(1)).max(1)
    span=(pts.max((0,1))-pts.min((0,1))).max()
    return dict(SAT=sep.min(),all_pairs=len(sep),wall=(w-span)/2,span=span)



ROOT=Path(__file__).resolve().parent
SPEC=json.loads((ROOT/'scope.json').read_text())
S=10**9; RAD=40000000; WEAK=3000
W=SPEC['working'];BOUND=SPEC['gate']

def baseline():
    for path in [ROOT.parents[1]/'submission_13.csv',ROOT.parents[3]/'submissions'/'submission_13.csv']:
        if path.is_file():break
    assert sha(path)==SPEC['source_sha']
    raw=[]
    for r in csv.DictReader(path.open()):
        if r['n']=='172':
            assert int(r['square_id'])==len(raw)
            raw.append(tuple(r[k]for k in ('x','y','angle')))
        if len(raw)==172:break
    return raw
raw=baseline()
p=np.asarray(raw,float);t=wrap(p[:,2]);p[:,2]=t
h=.5*(np.cos(t)+abs(np.sin(t)))
p[:,:2]-=np.min(p[:,:2]-h[:,None],axis=0)
L=float((p[:,:2]+h[:,None]).max());G=np.flatnonzero(abs(t)>.01)
AX=np.setdiff1d(np.arange(172),G)
q=p.copy();q[G,:2]-=.5*(L-W)
right=(np.abs(p[AX,:2]-np.floor(p[AX,:2])-.5)>.24).astype(int);q[AX,:2]-=right*(L-W)
assert len(AX)==123 and len(G)==49 and abs(L-SPEC['nominal'])<1e-10


Q=np.rint(q[:,:2]*S).astype('int64').tolist()
MOB=np.sort(np.r_[G,14])
FIX=np.setdiff1d(AX,[14])
CARRIER=G[abs(abs(np.rad2deg(t[G]))-44.217583)<.001]
assert len(CARRIER)==40
ANCHOR=[[1,1]for x in range(172)]
for i,y in zip(AX,right.tolist()): ANCHOR[i]=[2*k for k in y]
ANCHOR[108]=[0,0]
TRIPLES=[(44,2,5,8,61),(60,7,11,15,111),(120,16,19,23,132),
         (123,22,26,30,118),(73,31,35,38,143),(153,40,41,106,119)]
RBOX=((3900000000,4450000000),(4800000000,5500000000))
STRICT=(0,5001001); STAGE=(0,1100)
def bearings(mode='changed',beta=None):
    a=t.copy()
    if mode=='changed':a[CARRIER]=np.sign(t[CARRIER])*math.radians(43.56)
    else:assert mode=='held'
    if beta is not None:a[108]=math.radians(beta)
    return a
def system(mode,ids,soft=WEAK,radius=RAD,interval=None,beta=None,size=S,free=False):
    """Translations and all SAT faces. For free entrance, #108 unrestricted inside outer center cover."""
    a=bearings(mode,beta)
    NS=np.rint(np.c_[np.cos(a),np.sin(a)]*S).astype('int64').tolist()
    U=list(map(int,ids));idx={x:i for i,x in enumerate(U)}
    bounds=[(-radius,radius)]*(2*len(U))
    if free:
        assert 108 in idx and size<=S
        for k,(m,n) in enumerate(RBOX):bounds[2*idx[108]+k]=(m-Q[108][k],n-Q[108][k])
    if interval is not None:
        assert free or 108 not in idx
        assert interval[0]>=0 and interval[1]<=6000000
    assert radius<=RAD
    if interval is not None:bounds.append(interval)
    rows=[];must=[];clauses=[]
    dim=len(bounds)
    def box(a):return sum(max(v*x,v*y)for v,(x,y) in zip(a,bounds))
    def push(cc):
        allowed=[]
        for a,b,nm in cc:
            if box([-v for v in a])<=-S*b:return
            if box(a)>=S*b:
                allowed.append(len(rows));rows.append((a,b,nm))
        if not allowed: # no SAT alternative survives box bounds
            allowed.append(len(rows));rows.append(([0]*dim,S,cc[0][2]))
        if len(allowed)==1:must.extend(allowed)
        else:clauses.append(allowed)
    for x in U:
        c,s=NS[x];hh=(abs(c)+abs(s))*(size if x==108 else S)//(2*S)
        for a in range(2):
            for side in (-1,1):
                r=[0]*dim;r[2*idx[x]+a]=side*S
                if interval is not None:r[-1]=(ANCHOR[x][a] if side==1 else 2-ANCHOR[x][a])*S//2
                b=hh-soft-side*Q[x][a]-(int(math.ceil(W*S))if side==-1 else 0)
                push([(r,b,(x,1000+a,side))])
    for x,y in list(combinations(U,2))+list(product(U,FIX.tolist())):
        # Outside a coordinate gap of 2 even a free #108 can move by <.48, a
        # retained tile by <.047. 2-.48-.047 > sqrt(2), so non-overlap is certain.
        if max(abs(Q[x][k]-Q[y][k])for k in range(2))>2*S:continue
        c,s=NS[x];d,e=NS[y]
        mixed=abs(c*d+s*e)+abs(c*e-s*d)
        lx=size if x==108 else S;ly=size if y==108 else S
        dirs=[(c,s),(-s,c)]
        if (d,e)!=(c,s) or lx!=ly:dirs.extend([(d,e),(-e,d)])
        cc=[]
        for v,(v1,v2)in enumerate(dirs):
            aa,bb=(lx,ly)if v<2 else (ly,lx)
            span=(aa*S*S+bb*mixed)//(2*S*S)
            for sign in (-1,1):
                a=[0]*dim;u=[sign*v1,sign*v2]
                b=span-soft+sum((Q[x][i]-Q[y][i])*u[i]for i in range(2))//S
                for i in range(2):
                    a[2*idx[x]+i]=-u[i]
                    if y in idx:a[2*idx[y]+i]=u[i]
                if interval is not None:a[-1]=sum((ANCHOR[y][i]-ANCHOR[x][i])*u[i] for i in range(2))//2
                cc.append((a,b,(x,y,v,sign)))
        push(cc)
    return rows,must,clauses,bounds

def dualgap(P,bounds,selected,weights):
    a=[0]*len(bounds); b=0
    assert weights
    for idx,lam in weights:
        assert idx in selected and type(lam)==int and lam>0
        u,w,n=P[idx];b+=lam*w
        for j,c in enumerate(u):a[j]+=c*lam
    x=S*b-sum(max(m*c,n*c)for (m,n),c in zip(bounds,a))
    assert x>0,x
    return x/(S*S*sum(w for _,w in weights))

def search(V,maxlp=2200):
    """LPs only suggest multipliers/branch order. Resolve out prior decisions,
       memoizing subproofs applicable even after discarded decisions change."""
    P,F,B,bounds=V
    a=np.asarray([u for u,b,n in P],float)/S
    y=np.asarray([b for u,b,n in P],float)/S
    d=len(bounds);A=-np.c_[a,np.ones(len(y))]
    opt=np.r_[np.zeros(d),1.]
    limits=[(m/S,n/S)for m,n in bounds]+[(None,None)]
    calls=0;nodes=[];conditional=[]
    signature=[min(rows,key=lambda i:y[i])for rows in B]
    active_set=F+signature
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore')
        ret=linprog(opt,A_ub=A[active_set],b_ub=-y[active_set],bounds=limits,method='highs',
              options={'threads':1,'presolve':False,'primal_feasibility_tolerance':1e-10,'dual_feasibility_tolerance':1e-10})
    wgt=-ret.ineqlin.marginals[len(F):] if ret.success else np.zeros(len(B))
    def record(node,prem):
        i=len(nodes);nodes.append(node)
        if len(prem)<13:conditional.append((prem,i))
        return prem,i,None
    def rec(selected,remaining,active):
        nonlocal calls
        for need,i in conditional:
            if need<=active:return need,i,None
        calls+=1
        if calls>maxlp:raise ValueError("budget")
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',message='Unrecognized options detected')
            M=linprog(opt,A_ub=A[selected],b_ub=-y[selected],bounds=limits,method='highs',
              options={'threads':1,'presolve':False,'primal_feasibility_tolerance':1e-10,'dual_feasibility_tolerance':1e-10})
        assert M.success
        if M.fun>2e-8:
            w=[[i,round(-float(z)*S)] for i,z in zip(selected,M.ineqlin.marginals) if round(-float(z)*S)>0]
            dualgap(P,bounds,selected,w)
            return record([0,w],{i for i,l in w}&active)
        D=a@M.x[:-1]-y
        val,j=min([(max(D[B[j]])*(1+200*wgt[j]),j)for j in remaining] or [(1,-1)])
        if val>=-2e-8:return set(),None,M.x[:2*(d//2)].reshape(-1,2)
        nxt={};prem=set()
        for i in sorted(B[j],key=lambda r:-D[r]):
            key,n,x=rec(selected+[i],remaining-{j},active|{i})
            if x is not None or i not in key:return key,n,x
            prem|=key-{i};nxt[i]=n
        return record([1,j,[nxt[i]for i in B[j]]],prem)
    need,last,dx=rec(F,set(range(len(B))),set())
    assert not need
    if dx is not None:return None,dx
    # Export only nodes used in root proof.
    live=set([last])
    for i in range(last,-1,-1):
        if i in live and nodes[i][0]==1:live.update(nodes[i][2])
    ix={i:j for j,i in enumerate(sorted(live))}
    proof=[nodes[i]if nodes[i][0]==0 else [1,nodes[i][1],[ix[j]for j in nodes[i][2]]] for i in sorted(live)]
    return proof,None

def check(V,nodes):
    P,F,B,bounds=V
    req=[];leaves=[];used=set()
    allowed=set(F+sum(B,[]))
    for node in nodes:
        if node[0]==0:
            w=node[1];r={i for i,l in w}
            leaves.append(dualgap(P,bounds,allowed,w))
            used.update(u for i in r for u in P[i][2][:2]if u<1000)
            req.append(r-set(F))
        else:
            c,j,nxt=node
            assert c==1 and 0<=j<len(B) and len(nxt)==len(B[j])
            prem=set()
            for row,i in zip(B[j],nxt):
                assert 0<=i<len(req)
                prem|=req[i]-{row}
            req.append(prem)
    assert req[-1]==set()
    return dict(leaves=len(leaves),nodes=len(req),min_margin=min(leaves),used=sorted(used))


def outer_cover():
    """Exclude any entrant >=.970 outside RBOX via disjoint interior inballs."""
    # For any width in [W,L], registered fixed positions vary by <=.005003.
    # Free labeled centers vary by <=.045003 including the #14 shim.
    assert W+STRICT[1]/S>L and W+STAGE[1]/S>BOUND
    domains=[(i,Q[i],45003000 if i in MOB else 5003000) for i in range(172)if i!=108]
    # If two centers are strictly closer than (.970+1)/2 the disks overlap.
    tally=[0,0,0]
    def walk(box,depth):
        tally[2]=max(depth,tally[2])
        if all(r<=a<=b<=s for (a,b),(r,s)in zip(box,RBOX)):
            tally[1]+=1;return
        for i,c,r in domains:
            d2=sum((max(abs(a-x),abs(b-x))+r)**2 for (a,b),x in zip(box,c))
            if d2<985000000**2:
                tally[0]+=1;return
        if depth>=36: raise ValueError(('unclosed inball cover',box))
        k=max(range(2),key=lambda j:box[j][1]-box[j][0]);a,b=box[k];m=(a+b)//2
        for rng in ((a,m),(m,b)):
            bb=box.copy();bb[k]=rng;walk(bb,depth+1)
    walk([(485000000,math.ceil(W*S)+STRICT[1]-485000000)]*2,0)
    return dict(excluded_boxes=tally[0],entry_boxes=tally[1],max_depth=tally[2],surviving_box=RBOX)

D90=90*2**20
def upper(D,mode,target,width,replay=False):
    """Cover [0,90 deg] sphere of bearings by contained smaller midpoint squares."""
    f=D/(mode+'.json')
    cert=json.loads(f.read_text()) if replay else {}
    used=[];segments=[];record=[]
    def visit(lo,hi):
        tag=str(lo)+'_'+str(hi)
        mid=(lo+hi)*45/D90
        # Half arc in radians <= (hi-lo)*355/(4*113*D90)
        den=4*113*D90
        size=target*den//(den+355*(hi-lo))
        if (tag in cert if replay else size>=880000000):
            V=system('changed',MOB,beta=mid,size=size,interval=width,free=True)
            if replay:proof=cert[tag]
            else:
                try:proof,_=search(V,maxlp=220)
                except ValueError as e:
                    if str(e)!='budget':raise
                    proof=None
            if proof is not None:
                cert[tag]=proof;used.append(tag)
                r=check(V,proof);record.append(r)
                segments.append(dict(left=lo*90/D90,right=hi*90/D90,mid=mid,
                   inner_size=size/S,leaves=r['leaves'],margin=r['min_margin']))
                return
        assert hi-lo>90,('unclosed',mode,lo*90/D90,hi*90/D90)
        z=(lo+hi)//2
        visit(lo,z);visit(z,hi)
    visit(0,D90)
    assert set(used)==set(cert)
    if not replay:f.write_text(json.dumps(cert,separators=(',',':'))+'\n')
    print(mode,target/S,len(cert),'segments',sum(r['leaves']for r in record),'proof leaves',flush=True)
    return dict(segments=segments,target=target/S,width_delta=[z/S for z in width],sha=sha(f),
               leaves=sum(r['leaves']for r in record),nodes=sum(r['nodes']for r in record),
               min_margin=min(r['min_margin']for r in record))

def certs(D,replay=False):
    D.mkdir(exist_ok=True,parents=True)
    rec={'center_cover':outer_cover(),'held_chains':[]}
    sets=[]
    for i,c in enumerate(TRIPLES):
        f=D/f'chain_{i}.json'
        V=system('held',c[1:-1],interval=STAGE)
        if not replay:
            z,d=search(V);assert z is not None
            f.write_text(json.dumps(z,separators=(',',':'))+'\n')
        r=check(V,json.loads(f.read_text()))
        assert set(c)==set(r['used'])and not any(set(c)&s for s in sets)
        sets.append(set(c))
        rec['held_chains'].append(dict(chain=c,sha=sha(f),**r))
    # Secondary longitudinal lock through #14: hold its upward travel to .0214.
    V=system('changed',[1,5,9,15,14],interval=STAGE)
    V[-1][9]=(-RAD,21400000)
    f=D/'shim.json'
    if not replay:
        z,d=search(V);assert z is not None
        f.write_text(json.dumps(z,separators=(',',':'))+'\n')
    rec['shim']=dict(sha=sha(f),shim_dy_upper=.0214,**check(V,json.loads(f.read_text())))
    rec['strict']=upper(D,'through_source',S,STRICT,replay)
    rec['gate']=upper(D,'at_gate',970000000,STAGE,replay)
    rec['integer_leaves']=rec['shim']['leaves']+rec['strict']['leaves']+rec['gate']['leaves']+sum(x['leaves']for x in rec['held_chains'])
    print(rec['center_cover'],'total leaves',rec['integer_leaves'],flush=True)
    if replay:assert json.loads(json.dumps(rec))==json.loads((D/'summary.json').read_text())
    else:save(D/'summary.json',rec)

def partition():
    # Nominal graph of exact parallel contacts in the southeast direction.
    from scipy.optimize import brentq
    A=CARRIER.tolist();F=FIX.tolist()
    def linked(x,y,alpha):
        n=np.array([math.cos(alpha),-math.sin(alpha)])
        return abs((p[y,:2]-p[x,:2])@n-.5*(1+abs(math.cos(t[x]-t[y]))+abs(math.sin(t[x]-t[y]))))<1e-7 and np.linalg.norm(p[x,:2]-p[y,:2])<1.46
    chains=[]
    for x in A:
        # Positive bearings use the orthogonal (sign-reversed) face.
        alpha=(-t[x] if t[x]<0 else np.pi/2-t[x])
        for l in F:
            if not linked(l,x,alpha):continue
            for y in A:
                if abs(t[y]-t[x])>1e-8 or not linked(x,y,alpha):continue
                for z in A:
                    if abs(t[z]-t[x])>1e-8 or not linked(y,z,alpha):continue
                    for r in F:
                        if linked(z,r,alpha):chains.append((l,x,y,z,r))
    assert set(chains)==set(TRIPLES)
    def slack(beta):
        a=math.radians(beta)
        return (W-11)*math.cos(a)+(W-12)*math.sin(a)-3
    root=brentq(slack,40.,45.)
    # Baseline face choices rank the candidate vacancy; the hard proof below
    # does not assume these choices. Model all 50 movable squares explicitly.
    P,F,B,bb=system('changed',MOB,soft=0)
    active=F+[min(b,key=lambda i:P[i][1])for b in B]
    A=np.asarray([P[i][0]for i in active],float)/S
    b=np.asarray([P[i][1]for i in active],float)/S
    tags=np.asarray([P[i][2][:2]for i in active])
    def test(d):
        ok=(tags!=d).all(1)
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore')
            r=linprog(np.r_[np.zeros(len(bb)),1.],A_ub=-np.c_[A[ok],np.ones(ok.sum())],b_ub=-b[ok],
                 bounds=[(x/S,y/S)for x,y in bb]+[(None,None)],method='highs',
                 options={'threads':1,'presolve':False,'primal_feasibility_tolerance':1e-10,'dual_feasibility_tolerance':1e-10})
        assert r.success
        return float(r.fun)
    rank=sorted((test(int(i)),int(i))for i in G)
    return dict(chains=chains,carrier=CARRIER.tolist(),old_projected_slack=slack(abs(math.degrees(t[1]))),
            transverse_root_degrees=root,changed_projected_slack=slack(43.56),old_face_screen=rank,all_labels_deficit=test(-1))

def signed_aperture(beta=43.56):
    P,F,B,bb=system('changed',MOB,beta=beta,soft=-350,radius=RAD-2000,free=True)
    n=len(bb);selected=F+[min(bb,key=lambda j:P[j][1])for bb in B]
    A=np.asarray([P[j][0]for j in selected],float)/S
    b=np.asarray([P[j][1]for j in selected],float)/S
    cost=np.zeros(len(b))
    theta=bearings('changed',beta)
    for k,j in enumerate(selected):
        x,y,v=P[j][2][:3]
        if x!=108 and y!=108:continue
        if (x==108 and v<2)or(y==108 and v>=2):cost[k]=.5
        else:cost[k]=.5*(abs(math.sin(theta[x]-theta[y]))+abs(math.cos(theta[x]-theta[y])))
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore')
        ret=linprog(np.r_[np.zeros(n),1.],A_ub=-np.c_[A,cost],b_ub=-b,bounds=[(u/S,v/S)for u,v in bb]+[(0,.2)],method='highs',
          options={'threads':1,'presolve':False,'primal_feasibility_tolerance':1e-10,'dual_feasibility_tolerance':1e-10})
    return 1-ret.fun if ret.success else 0,ret

def entry_check(x,z,m,width):
    """Independently project the subunit gauge against each saved hard unit."""
    def sat(u,v):
        c,s=math.cos(u[2]),math.sin(u[2]);d,e=math.cos(v[2]),math.sin(v[2])
        A=np.array([[c,s],[-s,c],[d,e],[-e,d]])
        g=np.array([[-.5,-.5],[-.5,.5],[.5,.5],[.5,-.5]])
        pu=(u[:2]+g@A[:2])@A.T; pv=(v[:2]+m*g@A[2:])@A.T
        return float(np.maximum(pu.min(0)-pv.max(0),pv.min(0)-pu.max(0)).max())
    dif=np.array([sat(row,z)for row in x])
    h=m*.5*(abs(math.cos(z[2]))+abs(math.sin(z[2])))
    edge=min(min(z[:2])-h,width-max(z[:2])-h)
    return dict(gauge_side=m,center=z[:2],angle=z[2],unit_pairs=len(dif),SAT_gap=dif.min(),wall_gap=edge,
                closest_indices=np.argsort(dif)[:7],gaps=dif[np.argsort(dif)[:7]])

def witness(D,mode):
    X=q.copy();X[:,2]=bearings(mode)
    if mode=='held':
        drop=[2,15,19,26,35,41]
        ids=np.setdiff1d(MOB,drop)
        zz,dx=search(system(mode,ids,soft=-350,radius=RAD-2000))
        assert dx is not None
        X[ids,:2]+=dx
    else:
        drop=[108];ids=np.setdiff1d(MOB,drop)
        span,ret=signed_aperture()
        assert span>=.96961
        X[MOB,:2]+=ret.x[:-1].reshape(-1,2)
    labels=np.r_[FIX,ids];x=X[labels];assert len(set(labels))==len(x)
    prior=polygon(x,W)
    assert prior['SAT']>-1e-9 and prior['wall']>-1e-9
    b,d=repair_uniform(x)
    e=exact(b,d,D,mode)
    assert e['side'] and e['side']<=BOUND
    saved=np.loadtxt(D/e['csv'],delimiter=',',skiprows=1,usecols=(3,4,5))
    geom=polygon(saved,e['side'])
    assert geom['SAT']>0 and geom['wall']>=-5e-13
    h=(abs(np.cos(saved[:,2]))+abs(np.sin(saved[:,2])))/2
    saved[:,:2]+=.5*(e['side']-(saved[:,:2]+h[:,None]).max(0)-(saved[:,:2]-h[:,None]).min(0))
    ref=q[labels,:2]+np.array([ANCHOR[i] if i!=108 else [1,1]for i in labels])*(e['side']-W)/2
    shift=saved[:,:2]-ref
    geom.update(max_registered_shift=np.max(abs(shift[:len(FIX)])),max_moving_shift=np.max(abs(shift[len(FIX):])),
                max_spin_error=np.max(abs(saved[:,2]-x[:,2])))
    assert geom['max_registered_shift']<5e-7 and geom['max_moving_shift']<RAD/S and geom['max_spin_error']<1e-8
    block=dict(mode=mode,retained=len(labels),missing=drop,labels=labels,polygon=geom,exact=e,
               shim_delta=shift[list(labels).index(14)],shim_delta_reference='relative to observed box registration')
    if mode=='changed':
        # The non-unit gauge is a diagnostic only, never included in the unit CSV.
        z=X[108].copy()
        gauge=entry_check(saved,z,.96961,e['side'])
        gauge['closest_labels']=labels[gauge['closest_indices']]
        assert min(gauge['SAT_gap'],gauge['wall_gap'])>1e-6
        block['subunit_gauge']=gauge
    print(mode,block['retained'],e['side'],geom['SAT'],block.get('subunit_gauge'),flush=True)
    return block

def trial(D):
    D.mkdir(parents=True,exist_ok=True)
    profile=partition()
    assert [i for v,i in profile['old_face_screen']if v<0]==[108]
    rec=dict(scope_sha=sha(ROOT/'scope.json'),src_exact=routes(172,raw),profile=profile,
            arms=[witness(D,m)for m in ('held','changed')],score=False)
    save(D/'receipt.json',rec)

if __name__=='__main__':
    dst=Path(sys.argv[1])
    if '--verify' in sys.argv:certs(dst/'proof',True)
    else:
        trial(dst/'trial')
        certs(dst/'proof')

