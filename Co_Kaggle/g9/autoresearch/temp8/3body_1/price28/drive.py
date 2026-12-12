"""One count-column pilot. No coordinate inputs; the only arguments are output paths."""
import hashlib, json, sys, time, warnings
from decimal import Decimal
from pathlib import Path
import numpy as np
from scipy.optimize import linprog, milp, Bounds, LinearConstraint
from scipy.sparse import vstack, csr_matrix
from scipy.spatial import cKDTree
from transfer_patch import serialize,verify

B=5.81199
WALL=1e-7
PAIR=2e-9
R=.5-2e-11
ANGLES=np.arctan([0,.25,-.25,.5,-.5,.75,-.75,1.])
CPU=time.process_time
sha=lambda b:hashlib.sha256(b).hexdigest()
raw=lambda x:sha(np.array(x,dtype='<f8',order='C').tobytes())
def save(o,k,d):
    (o/k).write_text(json.dumps(d,indent=2,allow_nan=False,default=lambda t:t.item())+'\n')
def key(q):return tuple(np.rint(np.asarray(q)*1e9).astype(int))
def dedup(q):
    _,ix=np.unique(np.rint(q*1e9).astype(np.int64),axis=0,return_index=True)
    return q[np.sort(ix)]
def h(a):return .5*(abs(np.cos(a))+abs(np.sin(a)))

def graph(q):
    i,j=np.triu_indices(len(q),1)
    a=q[:,2]
    A=np.c_[a[i],a[i]+np.pi/2,a[j],a[j]+np.pi/2]
    x,y=(q[i,:2]-q[j,:2]).T
    g=np.max(abs(np.cos(A)*x[:,None]+np.sin(A)*y[:,None]),axis=1)-.5-h(a[i]-a[j])
    return i,j,g

def wall(q,b):
    return min(np.minimum(q[:,:2],b-q[:,:2]).min(1)-h(q[:,2]))

def legal(o,name,q,b):
    assert len(set(map(key,q)))==len(q)
    gap=min(graph(q)[2]); edge=wall(q,b)
    assert gap>=PAIR and edge>=WALL-2e-11
    data=serialize(q);v=verify(data,len(q))
    assert all(t['reason']=='ok'for t in v.values())
    worst=max(Decimal(t['side'])for t in v.values())
    assert worst<Decimal(str(b))
    (o/(name+'.csv')).write_bytes(data)
    return dict(name=name+'.csv',n=len(q),sha=sha(data),routes=v,worst=str(worst),
                gap=gap,wall=edge)

def inside(q,m):
    x,y=(m[None,:,:]-q[:,None,:2]).transpose(2,0,1)
    c=np.cos(q[:,2,None]);s=np.sin(q[:,2,None])
    return (abs(c*x+s*y)<R)&(abs(s*x-c*y)<R)

def seeds():
    p=1.0000002; grid=[]; picked=[]
    for sx,sy in [(0,1),(1,0),(0,0),(1,1)]:
        for i in range(5):
            for j in range(5):
                if (sx!=sy and i+j<=3)or(sx==sy and i==j==0):
                    picked.append(len(grid))
                x=p*(i+.5);y=p*(j+.5)
                grid.append([B-x if sx else x,B-y if sy else y,0.])
    for s in (1,-1):
        for k in range(-2,3):
            if k==0 and s<0:continue
            if s==1:picked.append(len(grid))
            d=k*p/np.sqrt(2)
            grid.append([B/2+d,B/2+s*d,np.pi/4])
    q=np.array(grid)
    assert len(q)==len(dedup(q))==109 and len(picked)==27
    return q,picked

def extra(q):
    i,j,g=graph(q)
    order=np.lexsort((j,i,g,q[i,2]==q[j,2]))
    mids=[];pairs=[];seen=set()
    for r in order:
        if g[r]>=0:continue
        a,b=i[r],j[r];z=.5*(q[a,:2]+q[b,:2])
        if key(z) in seen:continue
        if not inside(q[[a,b]],z[None,:]).all():continue
        seen.add(key(z));mids.append(z);pairs.append([int(a),int(b)])
        if len(pairs)==24:break
    return np.array(mids).reshape(-1,2),pairs

def markers(menus=()):
    m=np.array([(.339+.5*i,.372+.5*j) for i in range(11)for j in range(11)])
    pairs=[]
    for q in menus:
        z,p=extra(q)
        pairs.append(p);m=np.vstack((m,z))
    return dedup(m),pairs

def prices(q,m):
    t=CPU();A=inside(q,m).astype(float);assert np.all(A.sum(1)>0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r=linprog(np.ones(len(m)),-A,-np.ones(len(q)),method='highs',
                  options=dict(threads=1,time_limit=2.,dual_feasibility_tolerance=1e-9,
                               primal_feasibility_tolerance=1e-9))
    assert r.success
    y=np.maximum(r.x,0)
    dual=np.maximum(-r.ineqlin.marginals,0)
    d=(1/A.sum(1))@A
    assert min(A@y)>1-1e-7 and max(dual@A)<1+1e-7
    assert abs(sum(y)-sum(dual))<1e-6 and min(A@d)>=1-1e-8
    return dict(y=y.tolist(),column_dual=dual.tolist(),uniform=d.tolist(),
        sum_optimum=y.sum(),sum_control=d.sum(),lp_cpu=CPU()-t,
        optimum_status=r.message,minimum_coverage=min(A@y),active=int((y>1e-8).sum()))

def event_set(m,a,b):
    c,s=np.cos(a),np.sin(a)
    M=np.array([[c,-s],[s,c]])
    p=m@M;u,v=np.vstack((p+.5,p-.5)).T
    lo=h(a)+WALL;hi=b-lo
    groups=[np.array([[b/2,b/2],[lo,lo],[lo,hi],[hi,lo],[hi,hi]])]
    groups.append(np.stack(np.meshgrid(u,v),-1).reshape(-1,2)@M.T)
    for k in range(2):
        for z in (lo,hi):
            for normal,t in ((M[:,0],u),(M[:,1],v)):
                if abs(normal[1-k])<1e-12:continue
                q=np.empty((len(t),2))
                q[:,k]=z;q[:,1-k]=(t-z*normal[k])/normal[1-k]
                groups.append(q)
    q=np.vstack(groups)
    q=q[((q>=lo-2e-11)&(q<=hi+2e-11)).all(1)].clip(lo,hi)
    q=dedup(q)
    return np.c_[q,np.full(len(q),a)],p,q@M

def tally(p,z,weights):
    # Weighted rectangle queries on the projected markers in O(M² + events log M).
    x,y=p.T
    i,j=np.argsort(x),np.argsort(y)
    s=np.zeros((len(p)+1,len(p)+1))
    s[1+np.argsort(i),1+np.argsort(j)]=weights
    s=s.cumsum(0).cumsum(1)
    a=np.searchsorted(x[i],z[:,0]-R,side='right');b=np.searchsorted(x[i],z[:,0]+R,side='left')
    c=np.searchsorted(y[j],z[:,1]-R,side='right');d=np.searchsorted(y[j],z[:,1]+R,side='left')
    return s[b,d]+s[a,c]-s[a,d]-s[b,c]

def choose(q,events,p,z,m,pr,control):
    y=np.array(pr['y']);d=np.array(pr['uniform'])
    cp=tally(p,z,y);ce=tally(p,z,d)
    dist=cKDTree(q[:,:2]).query(events[:,:2],workers=1)[0]
    x,w=events[:,:2].T
    order=np.lexsort((np.arange(len(x)),w.round(9),x.round(9),-dist.round(9),(ce if control else cp).round(9)))
    prev=set(map(key,q));chosen=[]
    for k in order:
        if key(events[k]) in prev:continue
        if any((x[k]-x[r])**2+(w[k]-w[r])**2<.18**2 for r in chosen):continue
        chosen.append(int(k))
        if len(chosen)==6:break
    A=inside(events[chosen],m)
    assert np.allclose(A@y,cp[chosen],atol=2e-9,rtol=0.)
    assert np.allclose(A@d,ce[chosen],atol=2e-9,rtol=0.)
    return dict(ids=chosen,cost=cp[chosen].tolist(),control_cost=ce[chosen].tolist(),
        closest=dist[chosen].tolist(),zero_opt=int((cp<1e-8).sum()),
        zero_control=int((ce<1e-8).sum()),under_one_opt=int((cp<1-1e-8).sum()))

def integer(q,m,prior,sec):
    t=CPU();n=len(q);assert len(dedup(q))==n
    i,j,g=graph(q)
    bad=g<PAIR
    A=inside(q,m).astype(float)
    K=A.T[A.sum(0)>=2]
    uncovered=bad&((A@A.T)[i,j]<.5)
    ij=np.stack([i[uncovered],j[uncovered]],1)
    rows=csr_matrix((np.ones(ij.size),(np.arange(len(ij)).repeat(2),ij.ravel())),shape=(len(ij),n))
    C=vstack([csr_matrix(K),rows],format='csr')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r=milp(-np.ones(n),integrality=np.ones(n),bounds=Bounds(0,1),
               constraints=LinearConstraint(C,-np.inf,1),
               options=dict(threads=1,time_limit=float(sec),node_limit=1024,mip_rel_gap=0.))
    found=[]
    if r.x is not None:
        assert abs(r.x-np.rint(r.x)).max()<1e-6
        found=np.flatnonzero(r.x>.5).tolist()
        assert len(found)<2 or min(graph(q[found])[2])>=PAIR
    chosen=prior if len(prior)>=len(found) else found
    assert min(graph(q[chosen])[2])>=PAIR
    if r.success:assert len(found)>=len(prior)
    return dict(offers=len(q),n_edges=int(bad.sum()),hash_edges=sha(np.packbits(bad).tobytes()),
        cliques=len(K),binary_pair_rows=len(ij),cpu=CPU()-t,
        status=r.message,optimal=bool(r.success),nodes=r.mip_node_count,
        found=found,kept=chosen,prior_used=(chosen is prior))

def fixture(o):
    b=2.72;r=.5+WALL
    q=np.array([[b-r,r,0.],[r,b-r,0.],[b-r,b-r,0.],[1.2,1.2,0.]])
    m=q[:,:2]+[.46,-.46]
    assert np.array_equal(inside(q,m),np.eye(4,dtype=bool))
    pr=prices(q,m)
    allq=[q]
    for a in (0,np.pi/4):
        e,p,z=event_set(m,a,b)
        assert np.allclose(tally(p,z,pr['y']),inside(e,m)@pr['y'])
        allq.append(e)
    q=dedup(np.vstack(allq))
    ids=[list(map(key,q)).index(key(p))for p in ([r,r,0],[b/2,b/2,np.pi/4])]
    assert not inside(q[ids],m).any()
    assert all(min(graph(q[[3,j]])[2])<0 for j in ids)
    assert min(graph(q[[0,1,2]+ids])[2])>PAIR
    r=integer(q,m,[0,1,2,3],2)
    assert len(r['kept'])==5 and 3 not in r['kept']
    return dict(pr=pr,q=q.tolist(),m=m.tolist(),zeros=ids,count=r,
                result=legal(o,'fixture5',q[r['kept']],b))

def main(o):
    rec=dict(plan=sha(Path(__file__).with_name('PLAN.md').read_bytes()),pairs=[])
    rec['fixture']=fixture(o)
    print('fixture',rec['fixture']['result']['worst'])
    q,known=seeds();m,_=markers()
    rec['known27']=legal(o,'known27',q[known],B)
    print('known 27',rec['known27']['worst'])
    init=integer(q,m,known,4)
    rec['start']=dict(q=q.tolist(),known=known,count=init,
                      result=legal(o,'start',q[init['kept']],B))
    save(o,'result.json',rec)
    kept=[init['kept']]*2
    Q=[q,q]
    for step in range(6):
        if max(map(len,kept))>=28:break
        if CPU()>98:break
        m,pairs=markers(Q);assert 121<=len(m)<=169
        arms=[dict(price=prices(q,m),picks=[])for q in Q]
        rd=dict(markers=m.tolist(),sources=pairs,arms=arms,shared=[])
        add=[[],[]]
        for a in ANGLES:
            e,p,z=event_set(m,a,B)
            pick=[choose(Q[i],e,p,z,m,arms[i]['price'],i==1)for i in range(2)]
            k=min(len(t['ids'])for t in pick)
            rd['shared'].append(dict(angle=a,size=len(e),hash=raw(e),k=k))
            for i,t in enumerate(pick):
                add[i].append(e[t['ids'][:k]])
                arms[i]['picks'].append(t)
        for i in range(2):
            new=np.vstack(add[i]);Q[i]=np.vstack([Q[i],new]);q=Q[i]
            assert len(q)<=397 and wall(q,B)>=WALL-2e-11
            r=integer(q,m,kept[i],4);kept[i]=r['kept']
            endpoint=legal(o,f'r{step+1}_a{i}',q[kept[i]],B)
            arms[i].update(add=new.tolist(),count=r,result=endpoint)
            print('r',step+1,'arm',i,'offers',len(q),'LP',arms[i]['price']['sum_optimum'],
                  'nodes',r['nodes'],'found',len(r['found']),'best',len(kept[i]),
                  'optimal',r['optimal'],'CPU',CPU())
        rec['pairs'].append(rd)
        save(o,'result.json',rec)
    rec['cpu']=CPU();rec['best']=max(map(len,kept))
    rec['reason']='full_count' if rec['best']>=28 else ('round_limit' if len(rec['pairs'])==6 else 'cpu_stop')
    save(o,'result.json',rec)
if __name__=='__main__': main(Path(sys.argv[1]))
