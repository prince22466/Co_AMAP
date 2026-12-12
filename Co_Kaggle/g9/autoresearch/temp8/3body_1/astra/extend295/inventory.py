"""668f276a. Test material and an actual full-count upright frame before any continuation."""
import sys, csv, io, json, hashlib, warnings, math, time
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from transfer_patch import serialize,verify,group
from transfer import length
from refit import separating_axes
from cavity import half
from choose import align

INC='17.698042929'
R=.25
MOUNTS=[(1,1),(1,-1),(-1,1),(-1,-1)]
def sha(b):return hashlib.sha256(b).hexdigest()

def source(src):
    raw=group(src,262)
    rows=sorted(csv.DictReader(io.StringIO(raw.decode())),key=lambda r:int(r['square_id']))
    assert [int(r['square_id']) for r in rows]==list(range(262))
    return align(np.array([[float(r[j]) for j in ('x','y','angle')] for r in rows])),sha(raw)

def mount(p,sg):
    a=p.copy();a[:,:2]*=sg;a[:,2]*=sg[0]*sg[1]
    return align(a)

def plain(a):
    L=length(a)
    out=np.arange(16)+.5+(L-16)/2
    return np.r_[a,[[L+.5,x,0.] for x in out],[[x,L+.5,0.] for x in out],[[L+.5,L+.5,0.]]]

def guarded(q,o,nm):
    z=q.copy();z[:,:2]*=1+3e-8
    b=serialize(z)
    v=verify(b,len(z));assert all(t['reason']=='ok' for t in v.values())
    (o/nm).write_bytes(b)
    return dict(file=nm,sha256=sha(b),count=len(q),v20=v)

def matrix(p,clearance=0.,special=()):
    # Hold a single true source separating normal per neighboring pair.
    # A box trust radius R on each center coordinate excludes all omitted pairs.
    n=len(p);m=2*n
    i,j=cKDTree(p[:,:2]).query_pairs(1.415+2*np.sqrt(2)*R,output_type='ndarray').T
    u,h=separating_axes(p,i,j)
    for a,b,v in special:
        assert a<b
        row=(i==a)&(j==b);assert row.sum()==1
        u[row]=-np.asarray(v);h[row]=1
    k=len(i)
    rr=np.r_[np.arange(k).repeat(4),k+np.arange(m),(k+m+np.arange(m)).repeat(2)]
    cc=np.r_[np.c_[2*i,2*i+1,2*j,2*j+1].ravel(),np.arange(m),np.c_[np.arange(m),np.full(m,m)].ravel()]
    vv=np.r_[np.c_[-u,u].ravel(),-np.ones(m),np.tile([1.,-1.],m)]
    A=coo_matrix((vv,(rr,cc)),shape=(k+2*m,m+1)).tocsr()
    rhs=-np.r_[h,np.tile(np.repeat(half(p[:,2]),2),2)]-clearance
    bounds=[*zip(p[:,:2].ravel()-R,p[:,:2].ravel()+R),(0,length(p)+.1)]
    return A,rhs,bounds

def solve(A,rhs,bounds):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return linprog(np.r_[np.zeros(len(bounds)-1),1.],A_ub=A,b_ub=rhs,bounds=bounds,
              method='highs',options={'threads':1,'time_limit':1.2,'primal_feasibility_tolerance':1e-9,
                                         'dual_feasibility_tolerance':1e-9})

def routings(q,k,L):
    # e is the outward donor face normal. Shift by e + t*perp(e).
    # At t=0 the equal-bearing follower just touches the donor's full edge.
    ax=np.eye(2)[k];z=1-k;tt=q[2]
    normals=np.array([[np.cos(tt),np.sin(tt)],[-np.sin(tt),np.cos(tt)]])
    alln=np.r_[normals,-normals]
    e=alln[np.argmax(alln@ax)]
    c=e[k];t=np.array([-e[1],e[0]])
    deg=np.degrees(np.arccos(np.clip(c,-1,1)))
    h=half(tt)
    rec=dict(angle=float(deg),normal=e.tolist(),tangent=t.tolist(),projection=2*h,
             normal_gain=1-c,slack_after_15=float(L-2*h-15),slots=[])
    if not (2-1e-9<=deg<=30+1e-9):return rec
    # Analytic continuous slide intervals. Nonzero face overlap (no corner-only
    # contacts). The chosen witness maximizes face contact among interior slides.
    center=q[:2]+e
    for b in range(16):
        lo,hi=-1+1e-5,1-1e-5
        for d,low,high in [(k,h,L+1-h),(z,b+h,L-(15-b)-h)]:
            v=(low-center[d])/t[d];w=(high-center[d])/t[d]
            lo=max(lo,min(v,w));hi=min(hi,max(v,w))
        if hi>=lo:
            slide=float(np.clip(0,lo,hi))
            rec['slots'].append(dict(before=b,lo=lo,hi=hi,slide=slide,contact=1-abs(slide),
                              depth=c+slide*t[k]))
    return rec

def admission(p):
    n=len(p);L=length(p)
    A,b,bd=matrix(p);res=solve(A,b,bd)
    assert res.success,res.message
    dual=-res.ineqlin.marginals[-2*n:].reshape(n,2)
    assert abs(dual.sum()-1)<1e-6
    v=p[:,:2]+half(p[:,2,None]);legs=[]
    for k in (0,1):
        ids=np.flatnonzero(L-v[:,k]<=1e-7)
        supports=[]
        for i in ids:
            r=routings(p[i],k,L)
            r.update(id=int(i),pressure=float(dual[i,k]),residual=float(L-v[i,k]))
            supports.append(r)
        live=[r for r in supports if r['pressure']>1e-7]
        angled=[r for r in live if 2-1e-9<=r['angle']<=30+1e-9]
        eligible=[r for r in angled if r['slots']]
        legs.append(dict(axis=k,geometric=len(ids),loaded=len(live),tilted_loaded=len(angled),
                         admissible=len(eligible),details=supports))
    return dict(legs=legs,gate=all(x['admissible']>0 for x in legs),width_lp=res.fun,
            width_donor=L,dual_total=float(dual.sum()),model_residual=float(max(A@res.x-b)))

def main(src,o):
    p,dig=source(src)
    w=length(p)
    assert abs(w-16.698115019)<1e-6
    result=dict(registration='668f276a',source_sha=dig,side=w,incumbent=INC,initial_side=w+1,
                source=guarded(p,o,'donor.csv'),mounts=[],contact_gate='both legs; angle [2,30]; upper wall pressure >1e-7; finite slide')
    for s,sg in enumerate(MOUNTS):
        q=mount(p,sg)
        v=guarded(plain(q),o,'plain%d.csv'%s)
        r=admission(q)
        r.update(mount=s,signs=sg,control=v)
        result['mounts'].append(r)
        print(s,sg,v['v20']['decimal']['side'],r['width_lp'],r['gate'],
            [(i['geometric'],i['loaded'],i['tilted_loaded'],i['admissible']) for i in r['legs']])
        for leg in r['legs']:
            print(leg['axis'],[(d['id'],round(d['angle'],5),round(d['pressure'],5),len(d['slots'])) for d in leg['details'] if d['pressure']>1e-7])
    result.update(gate=any(r['gate'] for r in result['mounts']),cpu=time.process_time())
    (o/'inventory.json').write_text(json.dumps(result,indent=2)+'\n')
    print('gate',result['gate'],'CPU',result['cpu'])
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
