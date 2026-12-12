"""Paired bearing lock across the top and right pressure cups, S13 n103 only."""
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
S=10**9; RAD=120000000; WEAK=2000
W=SPEC['working'];BOUND=SPEC['gate']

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
assert len(AX)==65 and len(G)==38 and abs(L-10.679232047361314)<1e-10

UPPER=[20,21,22,31]; RIGHT=[87,96]
O=[11,12,23,33,42,52]; B=[12,22,32,41,52,53,64,74,75,85,87,96,98,99]
C=[20,31,32,41,42,54,55,65,76,86,87,96,98,99]
U=[11,12,21,22,31]; V=[78,87,88,96,97,98]; H=[21,22,23,33,42,52]
TIPS=[11,12,21,20,22,31,33,23,43,32,41,42,99,98,78,97,88,68,87,77,96,86,85,76]
Q=np.rint(q[:,:2]*S).astype('int64').tolist()
def bearings(mode):
    b=t.copy()
    if mode[0]=='1':b[UPPER]=math.radians(-40.4)
    if mode[1]=='1':b[RIGHT]=math.radians(-40.4)
    return b
def system(mode,ids,soft=WEAK,radius=RAD,interval=None):
    """Independent center translations and every separating face, units 1e-9."""
    a=bearings(mode)
    NS=np.rint(np.c_[np.cos(a),np.sin(a)]*S).astype('int64').tolist()
    U=list(map(int,ids));idx={x:i for i,x in enumerate(U)}
    bounds=[(-radius,radius)]*(2*len(U))
    anchor=dict(zip(AX.tolist(),right.tolist()))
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
        if not allowed:raise ValueError(('empty',cc))
        if len(allowed)==1:must.extend(allowed)
        else:clauses.append(allowed)
    for x in U:
        c,s=NS[x];hh=(abs(c)+abs(s))//2
        for a in range(2):
            for side in (-1,1):
                r=[0]*dim;r[2*idx[x]+a]=side*S
                if interval is not None:r[-1]=S//2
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
                if interval is not None and y in anchor:a[-1]=sum((2*vv-1)*vvv for vv,vvv in zip(anchor[y],u))//2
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
        val,j=min([(max(D[B[j]]),j)for j in remaining] or [(1,-1)])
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

def witness(D,mode,name,labels,r=RAD):
    """Use tightened SAT, then independent geometry & pinned v20 saved-byte checks."""
    labels=sorted(set(map(int,labels)));assert set(labels)<=set(G)
    src=system(mode,labels,-300,r-2000)
    _,dx=search(src)
    assert dx is not None,(mode,name)
    ids=AX.tolist()+labels
    x=q.copy();x[:,2]=bearings(mode)
    x[labels,:2]+=dx
    a=x[ids]
    before=polygon(a,W)
    assert before['SAT']>-1.2e-8 and before['wall']>-1.2e-8,(name,before)
    b,d=repair_uniform(a)
    e=exact(b,d,D,name)
    assert e['side'] and e['side']<=BOUND
    saved=np.loadtxt(D/e['csv'],delimiter=',',skiprows=1,usecols=(3,4,5))
    geom=polygon(saved,e['side'])
    assert geom['SAT']>0 and geom['wall']>=-5e-13
    h=(abs(np.cos(saved[:,2]))+abs(np.sin(saved[:,2])))/2
    saved[:,:2]+=.5*(W-(saved[:,:2]+h[:,None]).max(0)-(saved[:,:2]-h[:,None]).min(0))
    geom.update(max_upright_shift=np.max(abs(saved[:len(AX),:2]-a[:len(AX),:2])),
               max_tilt_shift=np.max(abs(saved[len(AX):,:2]-q[labels,:2])),
               max_spin_error=np.max(abs(saved[:,2]-a[:,2])))
    assert geom['max_upright_shift']<5e-7 and geom['max_tilt_shift']<r/S and geom['max_spin_error']<1e-8
    print(name,len(ids),e['side'],geom['max_tilt_shift'],flush=True)
    return dict(case=name,labels=ids,mode=mode,retained=len(ids),initial=before,stored=geom,exact=e)

DROPS={'00':[11,23,87],'10':[52,54,87],'01':[31,52,53],'11':[52,54]}
NAMES={'00':'held','10':'top','01':'right','11':'coupled'}
def trial(D):
    D.mkdir(exist_ok=True,parents=True)
    rec=[]
    for mode,drop in DROPS.items():
        rec.append(witness(D,mode,NAMES[mode],np.setdiff1d(G,drop)))
        gone=[u for k,u in enumerate([11,87]) if mode[k]=='0']
        rec.append(witness(D,mode,NAMES[mode]+'_cups',np.setdiff1d(TIPS,gone)))
    rec.append(witness(D,'11','coupled_alt',np.setdiff1d(G,[52,76])))
    rec.append(witness(D,'11','lock_escape',O,175300000))
    save(D/'receipt.json',dict(scope_sha=sha(ROOT/'scope.json'),src_exact=routes(103,raw),arms=rec,
         held_drops=DROPS,reference_centers=q[:,:2],angles_degrees={m:np.rad2deg(bearings(m))for m in DROPS},score=False))

STAGE=(-674231048,953) # W + interval*1e-9 contains [10, gate]
STRICT=(-674231048,5001001) # includes [10, original S13]
assert W+STAGE[0]/S<=10 and W+STAGE[1]/S>=BOUND and W+STRICT[1]/S>L

def caps(D,replay=False):
    D.mkdir(parents=True,exist_ok=True)
    records={};summary={}
    def cert(mode,tag,ids,interval=STAGE,radius=RAD):
        ids=sorted(map(int,ids))
        name=NAMES[mode]+'_'+tag
        V=system(mode,ids,radius=radius,interval=interval)
        f=D/(name+'.json')
        if not replay:
            proof,dx=search(V,maxlp=3000)
            assert proof is not None,('open',name)
            f.write_text(json.dumps(proof,separators=(',',':'))+'\n')
        rec=check(V,json.loads(f.read_text()))
        rec.update(ids=ids,mode=mode,interval=list(interval),radius=radius,sha=sha(f))
        records[name]=rec
        print(name,rec['leaves'],rec['min_margin'],flush=True)
        return set(rec['used'])
    # Three pressure cuts O,B,C suffice for the paired sharp upper bound.
    # Held and one-sided controls have additional independent cuts.
    for mode,cuts in [('00',dict(U=U,V=V,O=O,H=H)),('11',dict(O=O,B=B,C=C)),
                      ('10',dict(V=V,H=H,O=O,B=B)),('01',dict(U=U,H=H,O=O,B=B))]:
        windows=[cert(mode,n,ids) for n,ids in cuts.items()]
        need=len(DROPS[mode])
        if mode=='11':
            assert not set.intersection(*windows) # no single label including a frame label
        # A deletion must hit every already certified window. For residual
        # pairs prove a new conflict on the surviving labels with all faces.
        for drop in combinations(map(int,G),need-1):
            if all(set(drop)&z for z in windows):
                extra=cert(mode,'without_'+'_'.join(map(str,drop)),set(G)-set(drop))
                assert not set(drop)&extra
                windows.append(extra)
        assert not any(all(set(d)&w for w in windows)for d in combinations(map(int,G),need-1))
        assert all(set(DROPS[mode])&z for z in windows)
        summary[mode]=dict(ceiling=103-need,pressure_windows=len(windows),missing=DROPS[mode])
    cert('11','unchanged_lock_extended',O,radius=175200000)
    for mode in ['11','10','01']:cert(mode,'all_widths',G,STRICT)
    out=dict(arms=summary,proofs=records,total_integer_leaves=sum(r['leaves']for r in records.values()),
             total_nodes=sum(r['nodes']for r in records.values()),scope_sha=sha(ROOT/'scope.json'))
    print(summary,'proofs',len(records),'leaves',out['total_integer_leaves'],flush=True)
    if replay:assert out==json.loads((D/'summary.json').read_text())
    else:save(D/'summary.json',out)

if __name__=='__main__':
    d=Path(sys.argv[1])
    if '--verify' in sys.argv:caps(d/'proof',True)
    else:
        trial(d/'trial')
        caps(d/'proof')

