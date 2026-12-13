"""298: paired triple gate. Local hard counts only, no submission."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from time import process_time
tick=process_time()
import numpy as np,csv,json,hashlib
from pathlib import Path
from ..ultra_318.strike import verts,sat_pairs,V20
from ..ultra_58_phasehub.core import audit_control
W=17.7776
L=17.793636991743124
import lzma
def locate(p):
    p=str(p)
    if p=='submission_13.csv':return Path('submissions')/p
    if p.startswith('dotty_1/'):return Path(__file__).resolve().parent.parent/p.removeprefix('dotty_1/')
    return Path(p)
def sha(path):
    p=locate(path)
    return hashlib.sha256(p.read_bytes() if p.exists() else lzma.decompress(p.with_suffix(p.suffix+'.xz').read_bytes())).hexdigest()
pins={'submission_13.csv':'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',
      'autoresearch/common/official_v20.ipynb':V20,
      'autoresearch/common/score_official.py':'337989ee37f410314b732e246119cb23c3f7e8feaa773ddc5d9ee2fb18e9594f',
      'autoresearch/common/metric_v20.py':'e64816dda52934ac07b6c171e2131f75122f755cb4783891b642da718b393093',
      'dotty_1/astra63_recoverbound298/verifier.py':'240edc7168aacb4705d88a492b9ff98f24a61375ad6426e11005fe8b3b9b8fde'}
assert all(sha(k)==v for k,v in pins.items())
def donor(n):
    assert n in (299,)
    q=np.array([[float(r[k])for k in('x','y','angle')] for r in csv.DictReader(open('submissions/submission_13.csv')) if r['n']==str(n)])
    q[:,:2]-=verts(q).min((0,1))
    q[:,2]=(q[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
    return q
np.set_printoptions(precision=6,suppress=True,linewidth=150)
q=donor(299)
C=17.777594
def sat(H,P):
    i,j=np.indices((len(H),len(P)))
    return sat_pairs(H,P,i.ravel(),j.ravel()).reshape(len(H),len(P))
r=q-[L/2,L/2,0]

from scipy.optimize import linprog
from scipy.sparse import coo_matrix
def bearing(z):
    return np.stack((np.cos(z),np.sin(z)),axis=-1)
N=len(r)
from itertools import product
from collections import Counter,defaultdict
import warnings,sys,resource
warnings.filterwarnings('ignore',message='Unrecognized options detected.*')
src=Path('dotty_1/astra63_recoverbound298')
sys.path.insert(0,str(locate(src)))
portable={'replay.py': '565d81ac50e9c7c63729a7840c50c3a966a4ddd5667fa4fc61198e85ed7a41a8', 'checkpairs.py': 'b3da1da3a619e8138cadace8564ccf9d92ba765de25892b73d2d89af4e825607'}
for name,digest in [
        ('checkpairs.py','504764ba02a15c0963f814857747e8a117367987574509789be11f015d457735'),
        ('replay.py','b3a7afea95efdea548ed9f51ade4860516430a2a3e346c316f5205c074648ffe'),
        ('cert.json','05255c9928a19889fdfcdfe2ecd69bb9f3344bd974cc328b3cbe631db4d23689'),
        ('extras.json','ea234d720bd5b242e6567d98e33849b7348f2d8e36e70d7e8ee0aebdda481974'),
        ('pairproof.json','2eba7a1bda6383f808b1876f810250d53fca6d9bea48fd670443db1055917dfe')]:
    assert sha(src/name) in (digest,portable.get(name,digest))
    pins[str(src/name)]=digest
import checkpairs as c
def incidence():
    pats=[set(p['roles']) for p in c.replay(c.cert)['packets']]
    pats.extend(c.test_block(i,p)[0]for i,stage in enumerate(c.extra['stages'])for p in stage)
    sols=[]
    for i in range(299):
        sub=[p for p in pats if i not in p]
        for j in range(i+1,299):
            u=set.intersection(*(p for p in sub if j not in p))
            sols.extend((i,j,k)for k in sorted(u)if k>j)
    assert len(sols)==35004
    T=[u for u in sols if 127 in u]
    assert len(T)==15
    signs=np.array([[i in p for p in pats]for i in range(299)],dtype=np.int16)
    return signs,T,[u for u in sols if 127 not in u]

P,T,rest=incidence()
rep=[i for i in range(N)if i!=127 and (P[127]==P[i]).all()and abs(r[i,2]-r[127,2])<1e-8]
assert min(rep,key=lambda i:np.linalg.norm(r[i,:2]-r[127,:2]))==126
controls=[tuple(sorted(set(t)-{127}|{126}))for t in T]
assert all(t in rest for t in controls)
drops=T+controls
R=10**11
δ=.12
ρ=.0005
def get(z):return (z.l+z.h)/(2*c.K)
B0=np.array([[get(t)for t in v]for v in c.Q])


from functools import lru_cache as memo
K=c.K
pt=c.pt
def recast(i,j,sel):
    if i>=N:return []
    O=c.options(i,j)
    return list(O)if sel<0 else [t for t in range(8)if (1<<t)&sel]
def rounds(x):return int(round(x*R))
@memo(None)
def kernel(i,j,u):
    n,m,t=c.options(i,j)[u]
    x,y,a=c.Q[i]
    X,Y,b=c.Q[j]
    dx=X-x;dy=Y-y
    tangent=n*dy-m*dx
    mn=c.norm(n,m)
    err=2*c.δ*c.r*mn+(c.norm(dx,dy)+pt('2.829')*c.δ)*c.r*c.r/2+pt('.354')*(2*c.r)*(2*c.r)
    co,si=c.cs(a-b)
    sigma=min(R,max(-R,((tangent.l+tangent.h)*R*(1 if u<4 else -1)+K)//(2*K)))
    terms=[]
    for g in [-pt(1),pt(1),pt(sigma)/R]:
        f=(co+g*si)/2
        df=(g*co-si)/2
        ai=(tangent if u<4 else pt(0))-df
        aj=(tangent if u>=4 else pt(0))+df
        terms.append((pt('.5')+f-n*dx-m*dy-err,ai,aj))
    return n,m,t,terms
@memo(None)
def row(i,j,X,Y,A,B,sel=-1):
    assert 0<=i<=302 and 0<=j<N and all(isinstance(z,int) for z in [i,j,X,Y,A,B,sel])
    p=pt(X)/R;q=pt(Y)/R;g=pt(A)/R;h=pt(B)/R
    if i>=N:
        assert not A and sel==-1
        floor=c.row(i,j,X,Y)-(abs(h)*c.r).h
        x,y,a=c.Q[j]
        co,si=c.cs(a)
        for t in (-1,1):
            v=(co+si*t)/2-c.C/2-x*p-y*q-pt('.354')*c.r*c.r
            floor=max(floor,(v-c.r*abs(h+(co*t-si)/2)).l)
        return floor
    assert 0<=i<j
    options=recast(i,j,sel);assert options and (sel<0 or set(options)<=set(c.options(i,j)))
    lower=[]
    for u in options:
        n,m,t,terms=kernel(i,j,u)
        lo=c.one(n,m,t,p,q)-(c.r*c.norm(g,h)).h
        z=n*p+m*q
        if z.l>=0 and (c.norm(p-z*n,q-z*m)).l<pt('.1').h:
            loss=2*c.δ*c.norm(p-z*n,q-z*m)
            for rhs,ai,aj in terms:
                lo=max(lo,(z*rhs-loss-c.r*c.norm(g-z*ai,h-z*aj)).l)
        lower.append(lo)
    return min(lower)


from scipy.spatial import ConvexHull
def facets(i,j,sel=None):
    f=c.options(i,j)
    hs=np.array([[get(x)for x in t]for m,t in f.items()if sel is None or m in sel])
    D=np.array(list(product([-2*δ,2*δ],repeat=2)))
    keep=(D@hs[:,:2].T>=hs[:,2]-1e-9).any(axis=1)
    if keep.all():return []
    pts=D[keep].tolist()
    for x,y,z in hs:
        for t in (-2*δ,2*δ):
            if abs(y)>1e-10:
                m=(z-t*x)/y
                if abs(m)<2*δ+1e-9:pts.append([t,m])
            if abs(x)>1e-10:
                m=(z-t*y)/x
                if abs(m)<2*δ+1e-9:pts.append([m,t])
    if len(pts)<3:return []
    outs=[]
    for a,b,v in ConvexHull(pts).equations:
        if v+2*δ*(abs(a)+abs(b))>1.e-9:
            outs.append((-a,-b,v))
    return outs


def selection():
    base=[]
    branches=defaultdict(list)
    for i,j in sorted(set(tuple(t[:2])for t in c.cert['rows']if t[0]<N)):
        groups=defaultdict(list)
        for t,(x,y,z)in c.options(i,j).items():
            groups[round(get(x),9),round(get(y),9)].append(t)
        def supports(p,q,sel=-1):
            ids=recast(i,j,sel);normal=[]
            for u in ids:
                n,m,y,terms=kernel(i,j,u)
                if abs(get(n)-p)+abs(get(m)-q)>.05:continue
                l=max(terms,key=lambda t:t[0].l)
                a,b=(l if l[0].l>terms[2][0].l+K//100000 else terms[2])[1:]
                normal.append((get(a),get(b)))
            gradient={(0,0)}
            if normal:
                a,b=np.mean(normal,axis=0)
                gradient.add((rounds(a),rounds(b)))
            res=[]
            for A,B in sorted(gradient):
                key=(i,j,rounds(p),rounds(q),A,B,sel)
                res.append((key,row(*key)/K))
            return res
        for p,q,v in facets(i,j):
            base.extend(supports(p,q))
        if (i,j)==(14,35):
            for ids in groups.values():
                n,m,y=c.options(i,j)[ids[0]]
                branches[i,j].append(supports(get(n),get(m),sum(1<<u for u in ids)))
    for i,j,x,y in c.cert['rows']:
        if i>=N:
            for b in (-1,1):
                key=(i,j,x,y,0,rounds(.5*(np.sin(B0[j,2])-b*np.cos(B0[j,2]))),-1)
                base.append((key,row(*key)/K))
    return base,branches
class Stress:
  def __init__(self):
    rows,b=selection()
    self.nb=len(rows)
    self.branches={}
    for pair,menu in b.items():
        self.branches[pair]=[]
        for branch in menu:
            self.branches[pair].append(tuple(range(len(rows),len(rows)+len(branch))))
            rows.extend(branch)
    self.words=[k for k,y in rows]
    self.Y=-np.array([y for k,y in rows])
    u=np.array(self.words,dtype=int)
    self.ij=u[:,:2]
    i,j=self.ij.T
    z=u[:,2:6].astype(float)/R
    pay=np.c_[z[:,:2],-z[:,:2],-z[:,2:],-np.ones(len(rows))]
    ix=np.c_[2*i,2*i+1,2*j,2*j+1,2*N+i,2*N+j,np.full_like(j,3*N)]
    pay[i>=N,:2]=0
    self.X=coo_matrix((pay.ravel(),(np.arange(len(rows)).repeat(7),ix.ravel())),shape=(len(rows),3*N+4)).tocsr()[:,:3*N+1]
    self.X.eliminate_zeros()
    self.objective=np.r_[np.zeros(3*N),1]
    self.ranges=[(-δ,δ)]*(2*N)+[(-ρ,ρ)]*N+[(-.5,160)]
  def lp(self,D,extra=()):
    mask=~np.isin(self.ij,D).any(1)
    ix=np.r_[np.flatnonzero(mask[:self.nb]),np.array(extra,dtype=int)]
    o=linprog(self.objective,self.X[ix],self.Y[ix],bounds=self.ranges,method='highs-ds',options={'threads':1,'primal_feasibility_tolerance':1e-9})
    if o.status==2:
        return float('inf'),[],None
    assert o.success
    return o.fun,[],(o,ix)


import replay as rp
def set_angle(z):
    global ρ
    c.r=rp.r=pt(z);ρ=float(z)
    for func in [row,kernel,c.row,c.options]:func.cache_clear()
exclude=tuple(sorted(set().union(*drops)))
freq=Counter(i for t in (T+rest)for i in t)
def force(p,ban):
    tapes=[];active=set();gain=[]
    for br in p.branches[14,35]:
        z,v,(opt,ix)=p.lp(tuple(sorted(ban)),br)
        tape=[(*p.words[k],int(round(-w*R)))for k,w in zip(ix,opt.ineqlin.marginals)if w<-1.e-10]
        w=sum(m for i,*_,m in tape if i>=N)/R
        if w<1e-8 or z<=0:return None
        gain.append(W+2*z/w)
        tapes.append(tape)
        active.update(a for t in tape for a in t[:2]if a<N)
    return dict(lb=gain,active=sorted(active),tapes=tapes)
def narrow(p,seed,goal=17.7782):
    keep=set(seed['active'])
    for i in sorted(keep-{14,35},key=lambda i:(-freq[i],i)):
        if i not in keep:continue
        next=force(p,(set(range(N))-keep)|{i})
        if next and min(next['lb'])>goal:
            seed=next
            keep=set(seed['active'])
    return seed


def check_leaf(tape,sel):
    # Integer Farkas multiplier check. LP multipliers are untrusted.
    upper_d=Counter();upper_a=Counter()
    cash=wall=main=shared=summed=0
    active={14,35}
    for i,j,x,y,a,b,s,m in tape:
        assert type(m)is int and 0<m<=R+10
        assert s==-1 or ((i,j)==(14,35) and s==1<<sel)
        shared+=int(a!=0 or b!=0)
        summed+=m*(abs(a)+abs(b))
        main+=int(s!=-1)
        cash+=m*row(i,j,x,y,a,b,s)
        upper_d[j,0]+=m*x;upper_d[j,1]+=m*y
        upper_a[j]+=m*b
        active.add(j)
        if i>=N:wall+=m
        else:
            active.add(i)
            upper_d[i,0]-=m*x;upper_d[i,1]-=m*y
            upper_a[i]+=m*a
    assert main and wall>0
    total=c.δ.h*sum(map(abs,upper_d.values()))+c.r.h*sum(map(abs,upper_a.values()))
    gain=cash-(total+R-1)//R
    assert gain>0
    pm=c.digits(c.C.l+2*gain//wall)
    assert pm>17778174593053
    loose=c.δ.h*sum(map(abs,upper_d.values()))+c.r.h*summed
    sep=c.digits(c.C.l+2*(cash-(loose+R-1)//R)//wall)
    assert sep<=pm
    return dict(face=sel,rows=len(tape),shared_angle_rows=shared,roles=len(active),
                private_angle_charge_floor_pm=sep,width_floor_pm=pm),active

def check_packet(tapes):
    faces=sorted(c.options(14,35))
    assert faces==[3,7] and len(tapes)==2
    records=[check_leaf(tape,face)for tape,face in zip(tapes,faces)]
    active=set.union(*(u for t,u in records))
    assert not active.intersection(exclude)
    hit=[t for t in (T+rest) if not active.intersection(t)]
    assert all(t in hit for t in drops)
    return dict(branches=[t for t,_ in records],active=sorted(active),
                coverage=len(hit),selected=30,pair_control_63_215=not active.intersection([63,215]),
                floor_pm=min(t['width_floor_pm']for t,_ in records))

def primal(p,trial):
    # All labels affordable on the common rows; no chosen actual pair.
    assert len(trial)==3*N and max(map(abs,trial[:2*N]))*K<=c.δ.l*R
    assert max(map(abs,trial[2*N:]))*K<=c.r.l*R
    def slack(i,j,x,y,a,b,s):
        u,v=trial[2*j:2*j+2];t=trial[2*N+j]*b
        if i<N:
            u-=trial[2*i];v-=trial[2*i+1];t+=trial[2*N+i]*a
        return (u*x+v*y+t)*K//(R*R)-row(i,j,x,y,a,b,s)
    margin=min(slack(*rec)for rec in p.words[:p.nb])
    denied=[max(-slack(*p.words[k]) for k in br)for br in p.branches[14,35]]
    assert min(margin,*denied)>0
    return dict(rows=p.nb,margin_pm=c.digits(margin),pair_fail_pm=[c.digits(v)for v in denied],
                labels=N,not_geometry=True)

def audit(out,X,W=W,C=C):
    # Positive margins while preserving side-one squares.
    Z=np.c_[X[:,:2]*(1+2.e-7)+1.e-6,X[:,2]]
    i,j=np.triu_indices(len(Z),1)
    raw=sat_pairs(X,X,i,j)
    p=sat_pairs(Z,Z,i,j);V=verts(Z);wall=np.minimum(V,W-V).min()
    assert np.minimum(verts(X),C-verts(X)).min()>-1e-10 and raw.min()>-1e-10 and p.min()>1.9e-7 and wall>2.e-7
    rec=audit_control(out,Z,W)
    assert rec['n']==len(Z) and len(rec['routes'])==4 and rec['side']<W
    return dict(n=len(Z),upright=int((abs(Z[:,2])<1e-8).sum()),pairs=len(i),
        nominal_min=raw.min(),min_sat=p.min(),min_wall=wall,
        v20=rec,sha256=sha(out/rec['file']))


root=Path(__file__).parent


def physical():
    # Calibrations are explicitly wider. The two returned units and the
    # substrate all use true unit squares on the same poses after payment.
    out={}
    out['donor']=audit(root/'donor',q,L+.00001,L)
    for released,a,slide in [(127,T,.20),(126,controls,.10)]:
        role=str(released)
        D=tuple(sorted([released,92,166]))
        assert D in a
        H=q.copy()
        H[127,:2]+=slide*bearing(q[127,2])
        H[92,1]+=.008
        kept=[i for i in range(N)if i not in D]
        paid=[released,92]
        kept_poses=H[kept]
        returns=H[paid]
        budget=np.max(abs(kept_poses[:,:2]-L/2-B0[kept,:2]))
        assert budget<.1199 and min(sat(kept_poses,returns).ravel())>-1e-10
        pair=sat(returns,returns)[0,1]
        assert pair>0
        z=out[role]=dict(release=list(D),deleted=166,payers=paid,slide_127=slide,shift_92=.008,
                         max_orig_xy=budget,returns_pair_gap=pair,
                         host=audit(root/('host'+role),kept_poses,L+.00001,L),
                         complete=audit(root/('paid'+role),np.r_[kept_poses,returns],L+.00001,L))
        assert z['host']['n']==296 and z['complete']['n']==298
    return out

def run():
    assert __debug__ and P.shape==(299,33) and len(exclude)==20
    f=root/'receipt.json'
    replay='--verify' in sys.argv
    old=json.loads(f.read_text())if replay else {}
    out=dict(pins=pins,primary=T,matched=controls,roles_excluded=exclude,
             compare_incidence=P[127].tolist(),control_pair=[63,215],guards={},
             chart_origin='8.89681849',radius='.12',target_pm=[17777600000000,17778000000000],
             parent_scalar='17.77817459305204',guard_count=len(T)+len(rest),seed=None)
    sets=[]
    for angle in ['.0005','.0009']:
        set_angle(angle)
        model=None if replay and angle!='.0005' else Stress()
        if angle=='.0005':
            trial=(old['trial']if replay else [rounds(d)for d in model.lp(())[2][0].x[:-1]])
            out['trial']=trial
            out['common_only']=primal(model,trial)
            print('loose',out['common_only'])
        tapes=old['guards'][angle]['tapes']if replay else narrow(model,force(model,exclude))['tapes']
        check=check_packet(tapes)
        assert check['pair_control_63_215']
        sets.append(set(check['active']))
        print('guard',angle,len(sets[-1]),check['coverage'],[t['width_floor_pm']for t in check['branches']])
        out['guards'][angle]=dict(check=check,tapes=tapes)
    out['old_coverage_joint']=sum(any(not a.intersection(t)for a in sets)for t in T+rest)
    if replay:
        out['calibration']=old['calibration']
        for k,t in old['calibration'].items():
            for diag in (['host','complete']if k!='donor'else [None]):
                label=({'complete':'paid','host':'host'}[diag]+k)if diag else k
                info=t[diag]if diag else t
                path=root/label/info['v20']['file']
                assert sha(path)==info['sha256']
        assert old==json.loads(json.dumps(out,allow_nan=False))
    else:
        out['calibration']=physical()
        f.write_text(json.dumps(out,separators=(',',':'),sort_keys=True,allow_nan=False)+'\n')
    print(sha(f),'cpu_s',process_time()-tick,'peak_RSS_KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':run()
