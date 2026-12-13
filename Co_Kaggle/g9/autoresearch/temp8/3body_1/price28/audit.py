"""Static checks only: no LP, new nominations, integer solver or geometric fit."""
import numpy as np
from pathlib import Path
from decimal import Decimal as D
from mpmath import mp
import json, csv, io, hashlib, sys, collections
import pandas as pd
from transfer_patch import verify,serialize
from drive import event_set # Reconstruct the frozen common event coordinates only.

sha=lambda x:hashlib.sha256(x).hexdigest()
L=np.longdouble
T=np.arange(11)/2
BASE=np.array([[x+.339,y+.372]for x in T for y in T])
B=5.81199
mp.dps=55
def key(q):return tuple(np.rint(q*1e9).astype('int64'))

def owners(q,m):
    x,y,a=q.astype(L).T
    dx=m[:,0]-x[:,None];dy=m[:,1]-y[:,None]
    u=np.cos(a[:,None]);v=np.sin(a[:,None])
    return np.maximum(abs(u*dx+v*dy),abs(u*dy-v*dx))<L('.49999999998')

def audit_price(q,m,price):
    A=owners(q,m).astype(float);assert (A.sum(1)>0).all()
    y=np.array(price['y']);z=np.array(price['column_dual']);d=np.array(price['uniform'])
    assert min(y)>=0 and min(z)>=0 and min(A@y)>=1-1e-8 and max(z@A)<=1+1e-8
    assert abs(sum(y)-sum(z))<1e-7 and abs(sum(y)-price['sum_optimum'])<1e-7
    assert np.max(abs((A/A.sum(1)[:,None]).sum(0)-d))<1e-9 and min(A@d)>1-1e-9

def geometry(q,m,c,b=B):
    # Independent: all four vertices of each square against both pairs of axes.
    n=len(q);assert n==c['offers']==len(set(map(key,q)))
    x,y,a=q.astype(L).T
    r=np.stack([np.cos(a),np.sin(a)],axis=1)
    mat=np.stack([r,r[:,::-1]*[-1,1]],axis=1)
    box=q[:,:2,None].transpose(0,2,1)+np.array([[.5,.5],[.5,-.5],[-.5,-.5],[-.5,.5]],dtype=L)@mat
    assert min(np.min(box),b-np.max(box))>L('.000000098')
    i,j=np.triu_indices(n,1)
    axes=np.concatenate((mat[i],mat[j]),axis=1).transpose(0,2,1)
    A=box[i]@axes;C=box[j]@axes
    gaps=np.maximum(A.min(1)-C.max(1),C.min(1)-A.max(1)).max(1)
    edge=gaps<L('2e-9')
    assert sha(np.packbits(edge).tobytes())==c['hash_edges']and edge.sum()==c['n_edges']
    own=owners(q,m);shared=(own.astype(int)@own.T)[i,j]>0
    assert not np.any(shared&~edge)
    assert np.sum(edge&~shared)==c['binary_pair_rows']
    assert np.sum(own.sum(0)>=2)==c['cliques']
    M=np.zeros((n,n),dtype=float)
    M[i,j]=M[j,i]=gaps
    assert c['optimal'] and c['nodes']<=1024
    for g in ('found','kept'):
        k=c[g]
        assert len(set(k))==len(k) and min(k)>=0 and max(k)<n
        assert np.min(M[np.ix_(k,k)]+np.eye(len(k)))>=2e-9
    assert len(c['found'])==len(c['kept'])
    return M

def readers(x):
    yield 'decimal',list(csv.DictReader(io.StringIO(x.decode())))
    for a in ('round_trip','default'):
        yield a,pd.read_csv(io.BytesIO(x),float_precision=None if a=='default' else a).astype(str).to_dict('records')

def check_csv(o,r,q,report):
    x=(o/r['name']).read_bytes()
    n=len(q)
    assert x==serialize(q) and sha(x)==r['sha'] and r['n']==n
    vv=verify(x,n)
    assert all(v['reason']=='ok'and v['side']==r['routes'][k]['side']for k,v in vv.items())
    assert max(D(v['side'])for v in vv.values())==D(r['worst'])<D('5.812')
    checks={}
    for route,rows in readers(x):
        assert len(rows)==n and [int(t['square_id'])for t in rows]==list(range(n))
        assert all(int(r['id'])==n*(n-1)//2+i and int(r['n'])==n for i,r in enumerate(rows))
        pts=[];ds=[];gap=mp.inf
        for t in rows:
            z=mp.mpc(t['x'],t['y']);u=mp.exp(mp.j*mp.mpf(t['angle']))
            ds.append(u)
            pts.append([z+u*mp.mpc(a,c)/2 for a in (-1,1) for c in (-1,1)])
        for i in range(n):
            for j in range(i):
                best=-mp.inf
                for d in (ds[i],ds[j]):
                    d=d.conjugate()
                    e=[z*d for z in pts[i]];f=[z*d for z in pts[j]]
                    for fn in (mp.re,mp.im):
                        v=list(map(fn,e));w=list(map(fn,f))
                        best=max(best,min(v)-max(w),min(w)-max(v))
                gap=min(best,gap)
        span=max(max(map(f,sum(pts,[])))-min(map(f,sum(pts,[]))) for f in (mp.re,mp.im))
        assert gap>0 and abs(mp.mpf(str(vv[route]['side']))-span)<mp.mpf('1e-12')
        checks[route]=dict(min_gap=mp.nstr(gap,17),width=mp.nstr(span,17),pairs=n*(n-1)//2)
    report['endpoints'][r['name']]=checks

def check_events(e,m,q,arm,i,nom):
    # Independent ranking replay on the registered menu: direct dot tests, not prefix sums.
    a=e[0,2];d=np.array([np.cos(a),np.sin(a)]);u=np.array([d,[-d[1],d[0]]])
    pr=np.array([arm['price']['y'],arm['price']['uniform']]).T
    cost=[];dist=[]
    for offset in range(0,len(e),256):
        pos=e[offset:offset+256,:2]
        gap=np.abs((m@u.T)[None,:,:]-(pos@u.T)[:,None,:])
        hit=(gap.max(2)<.5-2e-11)
        cost.append(hit@pr)
        dist.append(np.sqrt(((pos[:,None,:]-q[None,:,:2])**2).sum(2).min(1)))
    cost=np.vstack(cost);d=np.concatenate(dist)
    ids=nom['ids'];m0=set(map(key,q))
    assert np.max(abs(cost[ids,0]-nom['cost']))<1e-8
    assert np.max(abs(cost[ids,1]-nom['control_cost']))<1e-8
    assert np.max(abs(d[ids]-nom['closest']))<1e-8
    assert nom['zero_opt']==int(np.sum(cost[:,0]<1e-8))
    assert nom['zero_control']==int(np.sum(cost[:,1]<1e-8))
    assert nom['under_one_opt']==int(np.sum(cost[:,0]<1-1e-8))
    order=np.lexsort((np.arange(len(e)),e[:,1].round(9),e[:,0].round(9),-d.round(9),cost[:,i].round(9)))
    count=0
    for t in order:
        if key(e[t]) in m0:continue
        if any(np.linalg.norm(e[t,:2]-e[k,:2])<.18 for k in ids[:count]):continue
        assert ids[count]==t
        count+=1
        if count==6:break
    assert count==len(ids)==6
    return e[ids]

def main(o):
    d=json.loads((o/'result.json').read_text())
    assert sha(Path(__file__).with_name('PLAN.md').read_bytes())==d['plan']
    out=dict(endpoints={},rounds=[])
    f=d['fixture'];q=np.array(f['q']);m=np.array(f['m'])
    audit_price(q[:4],m,f['pr'])
    g=geometry(q,m,f['count'],2.72)
    assert np.array_equal(owners(q[:4],m),np.eye(4,dtype=bool))
    k=f['zeros'];assert not owners(q[k],m).any()
    assert min(g[k[0],k[1]],np.min(g[k,:3]))>0 and max(g[k,3])<0
    assert sorted(f['count']['kept'])==sorted([0,1,2]+k)
    check_csv(o,f['result'],q[f['count']['kept']],out)
    st=d['start'];base=np.array(st['q']);k=st['known']
    assert len(base)==109 and len(k)==27
    geometry(base,BASE,st['count'])
    check_csv(o,d['known27'],base[k],out)
    check_csv(o,st['result'],base[st['count']['kept']],out)
    Q=[base,base]
    assert len(d['pairs'])==6 and d['reason']=='round_limit'and d['best']==27 and d['cpu']<120
    events=0
    for rd in d['pairs']:
        m=np.array(rd['markers']);assert len(m)<=169
        union=set(map(key,BASE))
        for i,arm in enumerate(rd['arms']):
            q=Q[i];audit_price(q,m,arm['price'])
            assert len(rd['sources'][i])<=24
            pts=set()
            for u,v in rd['sources'][i]:
                p=q[[u,v],:2].mean(0)
                assert owners(q[[u,v]],p[None,:]).all()
                pts.add(key(p))
            assert len(pts)==len(rd['sources'][i])
            union.update(pts)
        assert len(union)==len(m) and union==set(map(key,m))
        add=[[],[]]
        assert len(rd['shared'])==8
        for j,r in enumerate(rd['shared']):
            a=r['angle']
            assert abs(a-np.arctan([0,.25,-.25,.5,-.5,.75,-.75,1][j]))<1e-12
            e=event_set(m,a,B)[0]
            assert sha(e.astype('<f8').tobytes())==r['hash'] and r['size']==len(e) and r['k']==6
            events+=len(e)
            for i,arm in enumerate(rd['arms']):
                add[i].append(check_events(e,m,Q[i],arm,i,arm['picks'][j]))
        rr=[]
        for i,arm in enumerate(rd['arms']):
            x=np.vstack(add[i]);assert np.array_equal(x,arm['add'])
            Q[i]=q=np.vstack([Q[i],x])
            c=arm['count'];g=geometry(q,m,c)
            assert len(c['found'])==27
            check_csv(o,arm['result'],q[c['kept']],out)
            if len(q)==397:
                g0=g[109:,k]
                out['arm%d'%i]=dict(unique=len(q),intersections=dict(sorted(collections.Counter((g0<0).sum(axis=1).tolist()).items())),
                    smallest_worst_penetration=float((-g0.min(1)).min()),edges=c['n_edges'],
                    edges_not_stabbed=c['binary_pair_rows'],min_distance_to_guard=float(np.min(abs(g0-2e-9))))
                own=owners(q,m).astype(int)
                ix=np.triu_indices(len(q),1)
                missed=(own@own.T)[ix]==0
                out['arm%d'%i]['substantive']={str(lev):dict(all=int((g[ix]<-lev).sum()),
                    missed=int(((g[ix]<-lev)&missed).sum())) for lev in (1e-8,.01)}
            rr.append(dict(offers=len(q),new_to_solver=sum(x>=109 for x in c['found']),
                price_zero=sum(z<1e-8 for p in arm['picks']for z in p['cost']),
                price_lp=arm['price']['sum_optimum'],count=len(c['found'])))
        out['rounds'].append(rr)
    out.update(shared_events=events,unique_union=len(set(map(key,np.vstack(Q)))),
               common_offers=len(set(map(key,Q[0]))&set(map(key,Q[1]))))
    s=json.dumps(out,indent=2)+'\n';f=o/'audit.json'
    if f.exists():assert f.read_text()==s
    else:f.write_text(s)
    print('validated',len(out['endpoints']),'x3; events',events,'unique union',out['unique_union'])
    for a in ('arm0','arm1'):print(a,out[a])
if __name__=='__main__':main(Path(sys.argv[1]))
