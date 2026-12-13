"""Continuous orthogonal wall gap transfers: upper and right cap preflight."""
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
S=10**9; RAD=350000000; WEAK=2000
W=SPEC['working'];T=W-10
Z=SPEC['cap_windows']
def baseline():
    for path in [ROOT.parents[1]/'submission_13.csv',ROOT.parents[3]/'submissions'/'submission_13.csv']:
        if path.is_file():break
    assert sha(path)==SPEC['source_sha']
    raw=[]
    for r in csv.DictReader(path.open()):
        if r['n']=='103':
            assert int(r['square_id'])==len(raw)
            raw.append(tuple(r[k]for k in ('x','y','angle')))
        if len(raw)==103:break
    return raw
raw=baseline()
p=np.asarray(raw,float);t=wrap(p[:,2]);p[:,2]=t
h=.5*(np.cos(t)+abs(np.sin(t)))
p[:,:2]-=np.min(p[:,:2]-h[:,None],axis=0)
L=float((p[:,:2]+h[:,None]).max());G=np.flatnonzero(abs(t)>.01)
AX=np.setdiff1d(np.arange(103),G)
q=p.copy();q[G,:2]-=.5*(L-W)
right=(np.abs(p[AX,:2]-np.floor(p[AX,:2])-.5)>.01).astype(int);q[AX,:2]-=right*(L-W)
assert len(AX)==65 and len(G)==38 and np.isclose(L,SPEC['nominal'])
NS=np.rint(np.c_[np.cos(t),np.sin(t)]*S).astype('int64').tolist()
Q=np.rint(q[:,:2]*S).astype('int64').tolist()
def chair(k,sg):
    return [0,101][k] if sg==1 else [2,89][k]

def system(k,sg,ids,lo,hi,soft=WEAK,radius=RAD):
    """Integer bounds. Last variable is signed-as-parameter positive seat travel."""
    move=chair(k,sg)
    U=list(map(int,ids));idx={x:i for i,x in enumerate(U)}
    bounds=[(-radius,radius)]*(2*len(U))+[(lo,hi)]
    rows=[];must=[];clauses=[]
    dim=len(bounds)
    def box(a):return sum(max(v*x,v*y)for v,(x,y) in zip(a,bounds))
    def push(cc):
        allowed=[]
        for a,b,nm in cc:
            if box([-v for v in a])<=-S*b:return
            if box(a)>=S*b:
                allowed.append(len(rows));rows.append((a,b,nm))
        if not allowed:raise ValueError(('empty',cc))
        if len(allowed)==1:must.extend(allowed)
        else:clauses.append(allowed)
    for x in U:
        c,s=NS[x];hh=(abs(c)+abs(s))//2
        for a in range(2):
            for side in (-1,1):
                r=[0]*dim;r[2*idx[x]+a]=side*S
                b=hh-soft-side*Q[x][a]-(int(math.ceil(W*S))if side==-1 else 0)
                push([(r,b,(x,1000+a,side))])
    for x,y in list(combinations(U,2))+list(product(U,AX.tolist())):
        c,s=NS[x];d,e=NS[y]
        span=(S*S+abs(c*d+s*e)+abs(c*e-s*d))//(2*S)
        dirs=[(c,s),(-s,c)]
        if (d,e)!=(c,s):dirs.extend([(d,e),(-e,d)])
        cc=[]
        for v,(v1,v2)in enumerate(dirs):
            for sign in (-1,1):
                a=[0]*dim;u=[sign*v1,sign*v2]
                b=span-soft+sum((Q[x][i]-Q[y][i])*u[i]for i in range(2))//S
                for i in range(2):
                    a[2*idx[x]+i]=-u[i]
                    if y in idx:a[2*idx[y]+i]=u[i]
                if y==move:a[-1]=sg*u[k]
                cc.append((a,b,(x,y,v,sign)))
        push(cc)
    return rows,must,clauses,bounds

def solve(k,sg,ids,lo,hi):
    P,F,B,bounds=system(k,sg,ids,lo,hi,-260,RAD-1000)
    N=len(bounds);K=N+sum(map(len,B))
    low=np.r_[np.array(bounds)[:,0]/S,np.zeros(K-N)]
    high=np.r_[np.array(bounds)[:,1]/S,np.ones(K-N)]
    M=[];Y=[]
    def add(i,j):
        a,b,_=P[i]
        w=np.zeros(K);w[:N]=np.asarray(a,float)/S;y=b/S
        big=max(0.,y-np.minimum(w*low,w*high).sum())
        if j>=0:w[j]=-big;y-=big
        M.append(w);Y.append(y)
    for i in F:add(i,-1)
    j0=N
    for bb in B:
        for i,j in enumerate(bb):add(j,j0+i)
        w=np.zeros(K);w[j0:j0+len(bb)]=1
        M.append(w);Y.append(1.);j0+=len(bb)
    c=np.zeros(K);c[N-1]=-1
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options detected')
        ret=milp(c,integrality=np.r_[np.zeros(N),np.ones(K-N)],bounds=Bounds(low,high),
                   constraints=LinearConstraint(coo_matrix(M),Y,np.inf),
                   options=dict(presolve=False,threads=1,time_limit=3,mip_rel_gap=0,mip_feasibility_tolerance=1e-8))
    assert ret.success,(k,sg,ret.message)
    assert np.min(np.array(M)@ret.x-Y)>-1.1e-8
    return dict(cap=k,direction=sg,labels=ids,move=chair(k,sg),travel=float(ret.x[N-1]),dx=ret.x[:N-1].reshape(-1,2))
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

def tree(V):
    P,F,B,bounds=V
    a=np.asarray([u for u,b,n in P],float)/S
    y=np.asarray([b for u,b,n in P],float)/S
    d=len(bounds)
    def rec(selected,remaining):
        M=linprog(np.r_[np.zeros(d),1.],A_ub=-np.c_[a[selected],np.ones(len(selected))],
            b_ub=-y[selected],bounds=[(m/S,n/S)for m,n in bounds]+[(None,None)],method='highs',
            options={'presolve':False,'primal_feasibility_tolerance':1e-10,'dual_feasibility_tolerance':1e-10})
        assert M.success
        if M.fun>1e-8:
            w=[[i,round(-float(z)*S)] for i,z in zip(selected,M.ineqlin.marginals) if round(-float(z)*S)>0]
            dualgap(P,bounds,selected,w)
            return [0,w]
        D=a@M.x[:-1]-y
        val,j=min((max(D[B[j]]),j)for j in remaining)
        assert val<-1e-8,('unclosed branch',val)
        return [1,j,[rec(selected+[i],remaining-{j})for i in B[j]]]
    return rec(F,set(range(len(B))))

def verify(V,node):
    P,F,B,bounds=V
    def visit(selected,remaining,x):
        if x[0]==0:return [dualgap(P,bounds,selected,x[1])]
        _,j,nxt=x
        assert j in remaining and len(nxt)==len(B[j])
        return sum([visit(selected|{k},remaining-{j},n)for k,n in zip(B[j],nxt)],[])
    vals=visit(set(F),set(range(len(B))),node)
    used={u for i in F+[r for b in B for r in b]for u in P[i][2][:2]if u<1000}
    return dict(leaves=len(vals),min_strict_margin=min(vals),support_labels=sorted(used))
UP=[[273700000,406900000],[249900000,58400000]]
def cap(k,sg,mode):
    if mode=='retained':return solve(k,1,Z[k],0,0)
    if mode=='moved':return solve(k,sg,Z[k],0,int(T*S))
    if mode=='shed':return solve(k,sg,Z[k][1:],round(S*T),round(S*T))
    raise RuntimeError(mode)

def witness(D,top,right,name):
    x=q.copy();labels=AX.tolist()
    for r in [top,right]:
        x[r['move'],r['cap']]+=r['direction']*r['travel']
        x[r['labels'],:2]+=r['dx']
        labels.extend(r['labels'])
    a=x[labels]
    assert len(set(labels))==len(a)
    before=polygon(a,W)
    assert before['SAT']>-1.2e-8 and before['wall']>-1.2e-8,(name,before)
    b,d=repair_uniform(a)
    e=exact(b,d,D,name)
    assert e['side'] and e['side']<=SPEC['gate']
    saved=np.loadtxt(D/e['csv'],delimiter=',',skiprows=1,usecols=(3,4,5))
    geom=polygon(saved,e['side'])
    assert geom['SAT']>0 and geom['wall']>=-5e-13
    h=(abs(np.cos(saved[:,2]))+abs(np.sin(saved[:,2])))/2
    saved[:,:2]+=.5*(W-(saved[:,:2]+h[:,None]).max(0)-(saved[:,:2]-h[:,None]).min(0))
    geom.update(max_upright_shift=np.max(abs(saved[:len(AX),:2]-a[:len(AX),:2])),
               max_cap_shift=np.max(abs(saved[len(AX):,:2]-q[labels[len(AX):],:2])),
               max_spin_error=np.max(abs(saved[:,2]-t[labels])))
    assert geom['max_upright_shift']<5e-7 and geom['max_cap_shift']<.35 and geom['max_spin_error']<1e-8
    return dict(case=name,labels=labels,cap_states=[top,right],initial=before,stored=geom,exact=e)

def trial(D):
    D.mkdir(parents=True,exist_ok=True)
    old=[cap(k,1,'retained')for k in range(2)]
    lower={};shed={}
    for k,sg in product((0,1),(-1,1)):
        lower[k,sg]=cap(k,sg,'moved');shed[k,sg]=cap(k,sg,'shed')
    out=[witness(D,*old,'retained')]
    for sg in (-1,1):
        lab='minus'if sg<0 else 'plus'
        out.append(witness(D,shed[0,sg],old[1],'top_only_'+lab))
        out.append(witness(D,old[0],shed[1,sg],'right_only_'+lab))
        for sy in (-1,1):
            tag=lab+('_minus' if sy<0 else '_plus')
            out.append(witness(D,lower[0,sg],lower[1,sy],'travelling_'+tag))
            out.append(witness(D,shed[0,sg],shed[1,sy],'full_'+tag))
    rec=[]
    for k,sg in product((0,1),(-1,1)):
        r=lower[k,sg]
        rec.append(dict(k=k,sg=sg,move=r['move'],travel=r['travel'],travel_exclusion_start=UP[k][int(sg>0)]/S))
    heads=[]
    for x,k in [(11,0),(99,1)]:
        dep=W-q[x,1-k]
        heads.append(dict(label=x,center_depth=dep,inward_travel=1+h[x]-dep,
            max_folded_angle_at_radius_030=45-math.degrees(math.acos((dep-.7)*math.sqrt(2)))))
    save(D/'receipt.json',dict(scope_sha=sha(ROOT/'scope.json'),src_exact=routes(103,raw),current_gap=T,
               full_transfer_necessary_motion=heads,arms=out,travel_records=rec,score=False))
    print('counts',[len(x['labels'])for x in out],rec,flush=True)

def certs(D,check=False):
    D.mkdir(parents=True,exist_ok=True)
    rec=[]
    for k,sg in product((0,1),(-1,1)):
        lo=UP[k][int(sg>0)];hi=math.ceil(T*S)
        V=system(k,sg,Z[k],lo,hi)
        f=D/f'cap{k}_sign{sg}.json'
        if not check:
            sol=tree(V);f.write_text(json.dumps(sol,separators=(',',':'))+'\n')
        z=verify(V,json.loads(f.read_text()))
        z.update(cap=k,sign=sg,move=chair(k,sg),travel=[lo/S,hi/S],sha=sha(f))
        print(z,flush=True);rec.append(z)
    for a in rec[:2]:
        for b in rec[2:]:assert not set(a['support_labels'])&set(b['support_labels'])
    if not check:save(D/'summary.json',rec)
    else:assert json.loads((D/'summary.json').read_text())==rec
if __name__=='__main__':
    d=Path(sys.argv[1])
    if '--verify' in sys.argv:certs(d/'cuts',True)
    else:
        trial(d/'trial')
        certs(d/'cuts')

