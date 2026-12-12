"""Donor-only optimization. Deliberately cannot read any target layout/diagnostic."""
from run29 import *
import gzip
from collections import Counter
import itertools
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix
from refit import separating_axes
lib2=C.CDLL(str(Path(__file__).parent/'patch.so'));lib2.build.argtypes=[ptr,C.c_double,C.c_double,ptr];lib2.build.restype=C.c_double
def shape(n):
    def go(t,last):
        if t==0:yield ()
        for x in range(min(t,last),0,-1):
            for z in go(t-x,x):yield (x,*z)
    return [s for s in go(n,n) if max(len(s),max(s))<=3]
def write_banks(src,out):
    orig,b=read28(src);orig=align(orig);orig[:,:2]-=length(orig)/2;orig=np.r_[orig,[[0,0,-.42]]]
    rng=np.random.default_rng(140329);L=5.94
    allocations=[x for x in itertools.product(range(2,7),repeat=4) if sum(x)==15]
    choices={k:shape(k) for k in range(2,7)};candidates=[]
    for h in range(1250):
        ns=allocations[int(rng.integers(len(allocations)))];banks=[]
        for j,k in enumerate(ns):
            dims=choices[k][int(rng.integers(len(choices[k])))]
            xy=np.array([(x+.5-L/2,y+.5-L/2) for y,w in enumerate(dims) for x in range(w)])
            banks.extend(xy@ROT[j])
        bank=np.ascontiguousarray(banks);pairs=[]
        for spec in range(24):
            yf=(spec%8+rng.uniform(.05,.95))/8;q=float(rng.uniform(0,1));sg=(-1 if rng.random()<.5 else 1)
            angles=[sg*np.deg2rad(17+10*q),sg*np.deg2rad(36+9*q)]
            ar=[]
            for a in angles:
                x=np.zeros((14,2));cost=lib2.build(bank.ctypes.data_as(ptr),a,yf,x.ctypes.data_as(ptr));ar.append((cost,a,x))
            pairs.append((spec,yf,ar))
        # Reserve one best phase under each objective's initial angle regime;
        # both arms always receive BOTH of these same bank/phase IDs.
        ids={min(range(len(pairs)),key=lambda i:pairs[i][2][m][0]) for m in [0,1]}
        for eid in sorted(ids):
            spec,yf,ar=pairs[eid];candidates.append((h,spec,ns,bank.copy(),yf,ar))
    # Symmetric selection: union of per-arm 110 best, then alternating equally
    # many mutually favorable and broad geometrical draws.
    by=[[i for i in np.argsort([v[-1][m][0] for v in candidates],kind='stable')] for m in (0,1)]
    ids=set(by[0][:110])|set(by[1][:110])
    joint=np.argsort([max(v[-1][0][0],v[-1][1][0]) for v in candidates]);ids.update(joint[:110])
    ids.update(rng.choice(len(candidates),80,replace=False).tolist())
    rows=[];pp=[[],[]];groups=[[],[]]
    for index in sorted(ids):
        h,spec,ns,axis,yf,arms=candidates[index]
        rows.append([h,spec,list(ns),yf,*[a[0] for a in arms]])
        for m,(cost,ang,x) in enumerate(arms):
            target=np.r_[np.c_[axis,np.zeros(15)],np.c_[x,np.full(14,ang)]]
            # Assign the actual donor plus full entrant to the 29 sites. Preserve
            # 3% of original center/bearing displacement so this is not a
            # wholesale coordinate substitution. No external poses can enter.
            _,ix=linear_sum_assignment(cdist(orig[:,:2],target[:,:2]))
            assigned=target[ix];seed=orig.copy();seed[:,:2]+=.97*(assigned[:,:2]-orig[:,:2]);delta=(assigned[:,2]-orig[:,2]+np.pi/4)%(np.pi/2)-np.pi/4;seed[:,2]+=delta*.97
            # Preserve correspondence of design sites for coherent angle updates.
            pp[m].append(seed);groups[m].append(ix)
    arr=np.array(pp);ix=np.array(groups);np.savez(out/'shared_seeds.npz',p=arr,ids=ix)
    reg=dict(donor_sha256=hashlib.sha256(b).hexdigest(),rng=140329,bank_generations=1250,phase_draws=24,arm_starts=len(rows),seed_sha256=hashlib.sha256(arr.astype('<f8').tobytes()+ix.astype('<i8').tobytes()).hexdigest(),method='moderate=[17,27] degrees vs high=[36,45]; matched banks, counts, sign, fractional-angle draw and wall phase; connected 14-site patch in both; shared three stages and loss',caps=[200,380,320],target=GATE)
    (out/'registration.json').write_text(json.dumps(reg,indent=2));(out/'seed_specs.json.gz').write_bytes(gzip.compress(json.dumps(rows).encode(),mtime=0));print(reg,flush=True)
def stats(q):
    p=align(q);a=np.abs((p[:,2]+np.pi/4)%(np.pi/2)-np.pi/4);t=a>np.deg2rad(5);i,j=np.triu_indices(29,1);u,h=separating_axes(p,i,j);g=((p[i,:2]-p[j,:2])*u).sum(1)-h
    good=g<1e-5;A=np.zeros((29,29),bool);A[i[good],j[good]]=True;A|=A.T.copy()
    if not t.any():return dict(tilted=0)
    nr,lab=connected_components(csr_matrix(A[t][:,t]));ht=half(p[t,2,None]);L=length(p)
    return dict(tilted=int(t.sum()),tilted_edges=int(A[t][:,t].sum()//2),tilted_largest=int(np.bincount(lab).max()),tilted_components=nr,tilted_touches_wall=bool(min((p[t,:2]-ht).min(),(L-p[t,:2]-ht).min())<1e-5),
                axis_edges=int(A[~t][:,~t].sum()//2),mixed_edges=int(A[t][:,~t].sum()),signed_degrees=np.round(np.rad2deg((p[t,2]+np.pi/4)%(np.pi/2)-np.pi/4),2).tolist())
def run(out,m):
    z=np.load(out/'shared_seeds.npz');reg=json.loads((out/'registration.json').read_text());rr=[];best=None
    for it,(q,si) in enumerate(zip(z['p'][m],z['ids'][m])):
        q=q.copy();tilt=si>=15;angle=q[np.where(tilt)[0][0],2];angle=(angle+np.pi/4)%(np.pi/2)-np.pi/4
        if abs(angle)<.12:raise AssertionError(angle)
        st=[];bestq=None
        for stage,(L,num) in enumerate(zip([5.96,5.920,5.940447],reg['caps'])):
            if stage==0:
                x=np.r_[q[:,:2].ravel(),angle];q[~tilt,2]=0
                def obj(x):
                    q[:,:2]=x[:-1].reshape(-1,2);q[tilt,2]=x[-1];f,g,s=ev(q,L,1);return f,np.r_[g[:,:2].ravel(),g[tilt,2].sum()]
            else:
                x=q.ravel().copy()
                def obj(x):
                    q[:]=x.reshape(-1,3);f,g,s=ev(q,L,1);return f,g.ravel().copy()
            res=minimize(obj,x,method='L-BFGS-B',jac=True,options=dict(maxiter=num,maxfun=num,ftol=1e-16,gtol=1e-9,maxls=22));obj(res.x)
            t=align(q);t[:,:2]+=1e-6;r=refit(t,6.6,.6,clearance=8e-8);st.append([res.nfev,None if r is None else r[0]])
            if r is not None and (bestq is None or r[0]<bestq[0]):bestq=r
        rec=dict(it=it,stages=st,side=None if bestq is None else bestq[0])
        if bestq is not None and (best is None or bestq[0]<float(best[0])+4e-7 or bestq[0]<GATE):
            bb=serialize(bestq[1]);v=verify(bb,29)
            if all(x['reason']=='ok' for x in v.values()):
                side=max(DD(x['side']) for x in v.values());rec.update(measured=str(side),v20=v)
                if best is None or side<best[0]:
                    best=(side,it,v,hashlib.sha256(bb).hexdigest(),stats(bestq[1]));(out/f'best_{m}.csv').write_bytes(bb)
        rr.append(rec)
        if it%40==0:print(m,it,None if best is None else float(best[0]),flush=True)
    (out/f'rows_{m}.json.gz').write_bytes(gzip.compress(json.dumps(rr).encode(),mtime=0));(out/f'arm_{m}.json').write_text(json.dumps(dict(best=[str(best[0]),*best[1:]],passed=best[0]<=DD(str(GATE)),evals=sum(s[0] for r in rr for s in r['stages']),starts=len(rr)),indent=2))
if __name__=='__main__':
    src,out=map(Path,sys.argv[1:3])
    if sys.argv[3]=='prepare':out.mkdir(parents=True,exist_ok=True);write_banks(src,out)
    else:run(out,int(sys.argv[3]))
