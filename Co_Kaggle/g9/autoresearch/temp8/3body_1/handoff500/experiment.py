"""One fixed dual-rank handoff menu; no angle search or discretionary fits."""
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from decimal import Decimal as D
import hashlib,sys,io,csv,warnings,json,time
from transfer_patch import serialize,verify,group

BOARD='8ec68169def9b731d68d4931e99a6016c900549d'
SRC='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616'
REF={'selection.json':'4f46adfe2442d6067c55454f94b87a345c85e5272725a07ff57549d146895fc9',
     'inventory.json':'1c0e3aa43aec380f5e1d16df1937ee6229d56a45e48f69bf2a039ae8d3de6f65'}
RANK=[(434,136),(66,54),(227,92),(72,83),(87,91),(181,413),(76,250),(305,123),(183,423),(245,98)]
N=500; W=2*N; R=.125; BASE=D('22.843134851048567');GATE=BASE-D('.001'); PAD=2e-8
sha=lambda b:hashlib.sha256(b).hexdigest()
clk=time.process_time
counts=dict(direct=0,drop=0,restored=0,apex=0)

def save(o,k,d):
    (o/k).write_text(json.dumps(d,indent=2,default=lambda v:v.item(),allow_nan=False)+'\n')

def checked(o,name,bb):
    (o/name).write_bytes(bb);v=verify(bb,N)
    ok=all(u['reason']=='ok' for u in v.values())
    return dict(file=name,sha=sha(bb),routes=v,legal=ok,
            worst=str(max(D(u['side'])for u in v.values())) if ok else None)

def read(bb):
    rows=list(csv.DictReader(io.StringIO(bb.decode())))
    assert [int(r['square_id']) for r in rows]==list(range(N)) and all(int(r['n'])==N for r in rows)
    return np.array([[float(r[k])for k in ('x','y','angle')]for r in rows])

def orient(ang):
    c=np.cos(ang);s=np.sin(ang)
    return np.stack((np.c_[c,s],np.c_[-s,c]),axis=1)

def allpairs(p,ee,dims):
    i,j=np.triu_indices(N,1)
    u=np.concatenate((ee[i],ee[j]),axis=1)
    sep=np.einsum('ix,ikx->ik',p[i]-p[j],u)
    u*=np.where(sep<0,-1.,1.)[:,:,None]
    g=abs(sep)
    for ids in (i,j):
        g-=.5*np.einsum('ijk,ik->ij',abs(np.einsum('iax,ibx->iab',u,ee[ids])),dims[ids])
    return i,j,u,g

def sup(ee,dims,index,u):
    return .5*(abs(np.einsum('ix,ijx->ij',u,ee[index]))*dims[index]).sum(axis=1)

def half(ee,dims):
    return .5*np.einsum('ikx,ik->ix',abs(ee),dims)

def get_material(src,d,o):
    assert set(REF)=={k for k,t in REF.items() if sha((d/k).read_bytes())==t}
    assert sha(src.read_bytes())==SRC
    q=next(t for t in json.loads((d/'selection.json').read_bytes())['screen'] if t['n']==N)
    ranks=sorted([a for a in q['pairs'] if a['dual']>1e-6],key=lambda a:-a['dual'])
    assert len(ranks)==17 and [tuple(a['ij'])for a in ranks[:10]]==RANK
    b=group(src,N);data=read(b);raw=checked(o,'raw.csv',b)
    ee=orient(data[:,2]);unit=np.ones((N,2));h=half(ee,unit)
    offset=((data[:,:2]-h).min(0)+(data[:,:2]+h).max(0))/2
    p=data[:,:2]-offset
    min0=allpairs(p,ee,unit)[3].max(1).min()
    f=1.+1e-9 if not raw['legal'] or min0<1e-12 else 1.
    start=checked(o,'start.csv',serialize(np.c_[p*f,data[:,2]]))
    assert start['legal'] and abs(D(start['worst'])-BASE)<D('.000001')
    data=read((o/'start.csv').read_bytes());p=data[:,:2]
    ee=orient(data[:,2]);i,j,u,g=allpairs(p,ee,unit)
    assert min(g.max(axis=1))>0.
    keep=np.linalg.norm(p[i]-p[j],axis=1)<=1.80
    ii,jj=i[keep],j[keep];g=g[keep];u=u[keep]
    orig=g.argmax(1);ids=np.arange(len(ii))
    ux=u[ids,orig];lookup={tuple(pair):k for k,pair in enumerate(zip(ii,jj))}
    alt={};rankinfo=[]
    for h,(a,b) in enumerate(RANK):
        r=lookup[tuple(sorted((a,b)))]
        assert (ii[r] if orig[r]<2 else jj[r])==a
        options=[2,3] if a<b else [0,1]
        new=options[int(np.argmax(g[r,options]))]
        alt[r]=u[r,new]
        rankinfo.append(dict(rank=h+1,pair=[a,b],row=r,archive_dual=ranks[h]['dual'],
                    orig_axis=orig[r],orig_gap=g[r,orig[r]],alt_axis=new,alt_gap=g[r,new]))
    source=dict(board=BOARD,plan=sha(Path(__file__).with_name('PLAN.md').read_bytes()),
       archive=REF,s13=SRC,raw=raw,start=start,factor=f,raw_min_float=min0,
       source_W=max(2*(abs(p)+half(ee,unit)).ravel()),ranks=rankinfo,near=len(ii),
       far=keep.size-len(ii),far_margin=1.8-2*R*np.sqrt(2)-np.sqrt(2*np.cosh(.24)))
    assert source['far_margin']>0 and source['source_W']<=float(BASE)+1e-5
    np.savez_compressed(o/'graph.npz',i=ii,j=jj,old=ux,alt=np.array(list(alt.values())))
    save(o,'source.json',source)
    return source,dict(data=data,p=p,ee=ee,i=ii,j=jj,old=ux,alt=alt)

def logdims(m,indices,a):
    z=np.zeros(N)
    for r in indices:
        i,j=m['i'][r],m['j'][r]
        if (j,i) in RANK:i,j=j,i
        assert (i,j) in RANK
        for t,sign in ((i,1),(j,-1)):
            ax=np.argmax(abs(m['ee'][t]@m['old'][r]))
            z[t]=a*sign*(1-2*ax)
    return np.c_[z,-z]

def constraints(m,indices,stage,a):
    ids=np.array(indices,dtype=int);i,j=m['i'],m['j']
    u=m['old'].copy();ee=m['ee'];dims=np.exp(logdims(m,ids,a))
    pad=0 if stage=='drop' else PAD
    if stage=='drop':
        i,j,u=(np.delete(v,ids,axis=0)for v in (i,j,u))
    elif stage in ('restored','apex'):
        i,j=np.r_[i,i[ids]],np.r_[j,j[ids]]
        u=np.vstack((u,[m['alt'][r]for r in ids]))
    b=-sup(ee,dims,i,u)-sup(ee,dims,j,u)-pad
    if stage=='restored':
        # turn original g>=pad into g<=-1e-5 (additional hard guard).
        b[ids]=-b[ids]-1e-5-2*pad
        u[ids]*=-1
    k=len(i)
    rr=np.r_[np.arange(k).repeat(4),(k+np.arange(2*W)).repeat(2)]
    cc=np.r_[np.c_[2*i,2*i+1,2*j,2*j+1].ravel(),
             np.c_[np.tile(np.arange(W),2),np.full(2*W,W)].ravel()]
    vv=np.r_[np.c_[-u,u].ravel(),
             np.c_[np.repeat([-1.,1.],W),np.full(2*W,-.5)].ravel()]
    A=coo_matrix((vv,(rr,cc)),shape=(k+2*W,W+1)).tocsr()
    rhs=np.r_[b,-np.tile(half(ee,dims).ravel(),2)-pad]
    cen=m['p'].ravel()
    return A,rhs,np.r_[cen-R,0.],np.r_[cen+R,float(BASE)+.6]

def solve(m,o,tag,ids,stage,a=0.):
    st=clk();counts[stage]+=1
    A,b,lb,ub=constraints(m,ids,stage,a);c=np.r_[np.zeros(W),1.]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res=linprog(c,A_ub=A,b_ub=b,bounds=list(zip(lb,ub)),method='highs',
              options=dict(threads=1,time_limit=.36,primal_feasibility_tolerance=1e-9,
                           dual_feasibility_tolerance=1e-9))
    rec=dict(tag=tag,indices=ids,stage=stage,a=a,status=res.status,msg=res.message,side=res.fun,cpu=clk()-st)
    if not res.success: return rec,None
    lam=np.maximum(-res.ineqlin.marginals,0.);rr=c+A.T@lam
    lower=-b@lam+np.minimum(rr*lb,rr*ub).sum()
    assert lower<=res.fun+1e-8
    rec.update(dual_lower=lower,minimum_margin=(b-A@res.x).min(),
        nonzero_duals=np.count_nonzero(lam),xmax=np.max(abs(res.x[:W]-m['p'].ravel())))
    np.savez_compressed(o/(tag+'.npz'),x=res.x,nz=np.flatnonzero(lam),weight=lam[lam>0])
    return rec,res.x

def audit_pose(m,x,ids,a):
    ee=m['ee'];dims=np.exp(logdims(m,ids,a));c=x[:W].reshape(N,2)
    g=allpairs(c,ee,dims)[3].max(1)
    walls=x[W]/2-abs(c)-half(ee,dims)
    return dict(checked=len(g),min_sat=min(g),min_wall=walls.min(),positive=bool(min(g)>0 and walls.min()>0))

def one_case(m,o,groupid,which,ids):
    name=f'arm{groupid}_{which}'
    case=dict(name=name,indices=ids,apex=[],path=False,goal=False)
    dr,x=solve(m,o,name+'_drop',ids,'drop');case['drop']=dr
    if x is None or dr['side']>float(GATE):return case
    ret,x=solve(m,o,name+'_end',ids,'restored');case['restored']=ret
    if x is None:return case
    ret['sat']=audit_pose(m,x,ids,0.)
    c=x[:W].reshape(N,2)
    ret['checked']=checked(o,name+'_end.csv',serialize(np.c_[c,m['data'][:,2]]))
    end=ret['checked']
    if not(ret['sat']['positive'] and end['legal'] and D(end['worst'])<=GATE and ret['side']<=float(GATE)):return case
    case['goal']=True
    for t,a in enumerate((0.,.04,-.04,.08,-.08,.12,-.12)):
        v,x=solve(m,o,name+f'_apex{t}',ids,'apex',a)
        if x is not None:v['sat']=audit_pose(m,x,ids,a)
        case['apex'].append(v)
    zero=case['apex'][0]
    if zero['status']==0 and zero['dual_lower']>float(BASE)+.001:
        for v in case['apex'][1:]:
            if (v['status']==0 and v['sat']['positive'] and v['side']<=float(BASE)+.00001
                and v['side']<=zero['dual_lower']-.001):case['path']=True
    return case

def main(src,d,o):
    sr,m=get_material(src,d,o)
    print('admission',sr['raw']['legal'],sr['factor'],sr['near'],sr['source_W'])
    direct,x=solve(m,o,'direct',[],'direct')
    assert x is not None
    direct['sat']=audit_pose(m,x,[],0.)
    direct['checked']=checked(o,'direct.csv',serialize(np.c_[x[:W].reshape(N,2),m['data'][:,2]]))
    assert direct['sat']['positive'] and direct['checked']['legal']
    print('direct',direct['side'])
    rec=dict(board=BOARD,gate=str(GATE),counts=counts,direct=direct,cases=[])
    for h in range(2):
        full=[t['row']for t in sr['ranks'][h*5:h*5+5]]
        for k,r in enumerate([[i]for i in full]+[full]):
            ret=one_case(m,o,h,k,r);rec['cases'].append(ret)
            print(ret['name'],ret['drop']['side'],ret.get('restored',{}).get('side'),ret['path'])
            save(o,'result.json',rec)
    assert sum(counts.values())<=109 and clk()<60
    rec['cpu']=clk();save(o,'result.json',rec);print(counts,clk())
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
