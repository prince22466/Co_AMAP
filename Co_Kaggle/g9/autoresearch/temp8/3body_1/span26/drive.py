"""Generate solely from analytical counts and the registration. No external geometries."""
import csv, ctypes as C, hashlib, io, json, math, sys, time, warnings, resource
from pathlib import Path
from decimal import Decimal as D
import numpy as np
from scipy.optimize import linprog
from transfer_patch import serialize,verify

N=26; Q=10**7; G=D('5.610'); W0=3.5+3/np.sqrt(2); U=np.pi/960
I,J=np.triu_indices(26,1);P=len(I)
sha=lambda b:hashlib.sha256(b).hexdigest()
clk=time.process_time

def make(w,short):
    grid=[];names=[]
    for z in range(4):
        for y in range(3 if z<2 else 2):
            for x in range((3 if z<2 else 2)-y):
                if z==0 and (x,y)==(2,0):continue
                if short and z<2 and (x,y) in ((0,2),(1,1)):continue
                grid.append([(x+.5-w/2)*(1-2*(z%2)),(y+.5-w/2)*(1-2*(z//2)),0.])
                names.append((z,x,y))
    for u in (-1,0,1):
        for v in (-1,0,1):
            grid.append([(u-v)/np.sqrt(2),.5-(W0-w)+(u+v)/np.sqrt(2),np.pi/4])
            names.append((4,u,v))
    assert len(grid)==(22 if short else 26)
    return np.array(grid),names

def save(o,k,d):
    (o/k).write_text(json.dumps(d,indent=2,allow_nan=False,default=lambda t:t.item())+'\n')

def allsat(p):
    i,j=np.triu_indices(len(p),1)
    ang=p[:,2]
    A=np.c_[ang[i],ang[i]+np.pi/2,ang[j],ang[j]+np.pi/2]
    x,y=(p[i,:2]-p[j,:2]).T
    return np.max(abs(np.cos(A)*x[:,None]+np.sin(A)*y[:,None]),axis=1)-.5-half(ang[i]-ang[j])

def half(t):return .5*(abs(np.cos(t))+abs(np.sin(t)))

def check(o,name,p):
    b=serialize(p); (o/name).write_bytes(b)
    rows=verify(b,len(p)); ok=all(t['reason']=='ok'for t in rows.values())
    return dict(name=name,n=len(p),sha=sha(b),routes=rows,legal=ok,min_sat=float(min(allsat(p))),
         worst=str(max(D(t['side'])for t in rows.values())) if ok else None)

def lp(seed,root,node,lab,o,name):
    ang=U*node[:,4:].mean(1)
    A=ang[np.where(lab<4,I,J)]+np.pi/2*(lab%4)
    u=np.c_[np.cos(A),np.sin(A)]
    m=52
    a=np.zeros((P+2*m,m+1)); b=np.zeros(len(a))
    for d in (0,1):
        a[np.arange(P),2*I+d]=-u[:,d];a[np.arange(P),2*J+d]=u[:,d]
    b[:P]=-.5-half(ang[I]-ang[J])
    a[P:,:m]=np.r_[np.eye(m),-np.eye(m)]
    a[P:,m]=-.5
    b[P:]=-np.tile(half(ang).repeat(2),2)
    c=seed[:,:2].ravel()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore');t=clk()
        r=linprog(np.r_[np.zeros(m),1.],a,b-2e-8,bounds=[*zip(c-.24,c+.24),(0.,6.5)],
             method='highs',options=dict(threads=1,time_limit=.7,primal_feasibility_tolerance=1e-9,
                                         dual_feasibility_tolerance=1e-9))
    rec=dict(message=r.message,status=r.status,objective=r.fun,cpu=clk()-t,success=False)
    if r.success:
        p=np.c_[r.x[:m].reshape(N,2),ang]
        v=check(o,name+'.csv',p);initial=allsat(seed);last=allsat(p)
        changes=np.flatnonzero(((initial<1e-6)&(last>1e-4))|((last<1e-6)&(initial>1e-4)))
        rec.update(v,changed_pairs=np.c_[I[changes],J[changes]].tolist(),
                    success=bool(v['legal'] and D(v['worst'])<=G and len(changes)>0))
    return rec

def pivot(root,rank,trig,var,fn,o,seed):
    start=clk()
    stats=np.zeros(11,np.int32);out=np.zeros((16,6*N+P+2),np.int32)
    cost=np.zeros(16,float)
    ptr=lambda v: C.c_void_p(v.ctypes.data)
    k=fn(ptr(root),ptr(rank),ptr(trig),int(var),ptr(stats),ptr(out),ptr(cost))
    assert 0<=k<=16 and stats[10]<=4096
    note=['survived','wall','direction','component','angle','endmask','sweeps','max_depth',
          'dropped_by_rank','unchecked','attempted']
    rec=dict(tilt=var,cpu_contract=clk()-start,counts=dict(zip(note,stats.tolist())),probes=[])
    print('contract',rec)
    assert sum(stats[:6])==stats[10]
    np.savez_compressed(o/f'arm{var}.npz',domain=root,rank=rank,candidates=out[:k],cost=cost[:k])
    for h in range(k):
        n=out[h,:6*N].reshape(N,6);lab=out[h,6*N:-2]
        diag=lp(seed,root,n,lab,o,f'arm{var}_d{h}')
        diag.update(id=int(out[h,-2]),depth=int(out[h,-1]),penalty=float(cost[h]))
        rec['probes'].append(diag)
        print(var,h,diag['status'],diag.get('worst'),len(diag.get('changed_pairs',[])))
    rec['cpu']=clk()-start
    return rec

def main(o):
    seed,names=make(W0,False);small,_=make(float(G)-1e-7,True)
    rec=dict(board='09c6d87dac73392c0f58caf765397d99b5d64680',
             plan=sha(Path(__file__).with_name('PLAN.md').read_bytes()),nominal=W0,labels=names)
    for count,p in [(26,seed),(22,small)]:
        q=p.copy();q[:,:2]*=1+2e-9
        v=check(o,f'control{count}.csv',q)
        print('controls',count,v)
        assert v['legal'] and v['min_sat']>0 and (D(v['worst'])<=(G if count==22 else D(str(W0))+D('.0000001')))
        rec[str(count)]=v
    save(o,'control.json',rec)
    # Opposite end tiles and their facing bank teeth, then the remaining IDs.
    priority=[(4,-1,0),(4,1,0),(4,0,-1),(4,0,1),(0,1,1),(3,1,0),(1,1,1),(2,1,0)]
    rank=np.array([names.index(z) for z in priority]+[i for i,z in enumerate(names) if z not in priority],np.int32)
    assert sorted(rank)==list(range(26))
    a=U*np.arange(1920)
    trig=np.floor(np.c_[np.cos(a),half(a)]*Q).astype(np.int32)-2
    lib=C.CDLL(str((o/'span.so').resolve()));fn=lib.run
    fn.restype=C.c_int;fn.argtypes=[C.c_void_p]*3+[C.c_int]+[C.c_void_p]*3
    for v in (0,1):
        root=np.empty((26,6),np.int32)
        root[:,0:4:2]=np.floor((seed[:,:2]-.24)*Q)-1
        root[:,1:4:2]=np.ceil((seed[:,:2]+.24)*Q)+1
        t=np.rint(seed[:,2]/U).astype(np.int32)
        root[:,4]=t-64*v;root[:,5]=t+64*v
        rec[f'arm{v}']=pivot(root,rank,trig,v,fn,o,seed)
        rec['cpu']=clk();save(o,'result.json',rec)
    print('finished',clk())
if __name__=='__main__':main(Path(sys.argv[1]))
