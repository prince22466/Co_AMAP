"""One fixed-budget cold C4 feasibility search. No input packing files."""
from pathlib import Path
import sys, time, hashlib, warnings, gzip, json
from decimal import Decimal
import numpy as np
from scipy.optimize import linprog
from transfer_patch import serialize,verify

G=1.e-7
ACCEPT=G-2.e-9
J=np.array([[0.,-1.],[1.,0.]])
ROT=[np.linalg.matrix_power(J,j)for j in range(4)]
MENU=[v for a in (1/80,1/10,1/5,1/3)for v in ((0,0,a),(0,a,-a),(0,a,a))]
MENU+=[(1/80,-1/10,1/5),(1/10,-1/5,1/3),(1/20,1/10,1/5),(1/5,-1/3,np.tan(np.pi/8))]
CPU=time.process_time
sha=lambda b:hashlib.sha256(b).hexdigest()
def save(o,x):
    (o/'result.json').write_text(json.dumps(x,indent=2,allow_nan=False,default=lambda t:t.item())+'\n')

def basis(a):
    c,s=np.cos(a),np.sin(a)
    return np.array([[c,-s],[s,c]])
def support(a):return .5*(np.abs(np.cos(a))+np.abs(np.sin(a)))

def model(t,b,fixed):
    # For each physical test, rows [A,b] represent the OR of A p >= b+G.
    ang=2*np.arctan(np.array(t));R=list(map(basis,ang))
    bnd=np.c_[np.zeros(6),np.repeat(b/2-support(ang)-G,2)]
    if fixed is not None:
        assert (fixed.ravel()>=0).all() and (fixed.ravel()<=bnd[2:,1]).all()
        bnd[2:]=fixed.reshape(-1,1)
    groups=[]
    for i,r in enumerate(R):
        A=np.zeros((4,7))
        A[:,2*i:2*i+2]=np.array([[1.,1.],[1.,-1.],[-1.,1.],[-1.,-1.]])@r.T
        A[:,6]=1
        groups.append(A)
    for i,j in [(0,1),(0,2),(1,2)]:
        n=R[i].T
        if t[i]!=t[j]:n=np.vstack([n,R[j].T])
        n=np.vstack([n,-n])
        for rot in ROT:
            A=np.zeros((len(n),7))
            A[:,2*i:2*i+2]=n
            A[:,2*j:2*j+2]=-n@rot
            A[:,6]=.5+support(ang[i]-ang[j])
            groups.append(A)
    assert len(groups)==15
    M=np.vstack(groups)
    index=np.r_[0,np.cumsum(list(map(len,groups)))]
    return bnd,index,M

def check(o,label,xyz,t,b):
    # Expand the representatives, computing all 66 independent physical gaps.
    ang=2*np.arctan(t)
    q=np.array([[*(r@p),a]for a,p in zip(ang,xyz.reshape(3,2))for r in ROT])
    wall=np.min(b/2-np.max(abs(q[:,:2]),axis=1)-support(q[:,2]))
    i,j=np.triu_indices(12,1)
    u=np.c_[q[i,2],q[i,2]+np.pi/2,q[j,2],q[j,2]+np.pi/2]
    dx,dy=(q[i,:2]-q[j,:2]).T
    gap=np.max(abs(dx[:,None]*np.cos(u)+dy[:,None]*np.sin(u)),axis=1)-.5-support(q[i,2]-q[j,2])
    if min(min(gap),wall)<ACCEPT-1e-12:return None
    bb=serialize(q)
    routes=verify(bb,12)
    if not all(x['reason']=='ok'for x in routes.values()):return None
    worst=max(Decimal(x['side'])for x in routes.values())
    if worst>Decimal(str(b)):return None
    (o/(label+'.csv')).write_bytes(bb)
    return dict(name=label+'.csv',sha=sha(bb),reps=xyz.ravel().tolist(),worst=str(worst),
              routes=routes,min_self=min(gap[i//4==j//4]),min_cross=min(gap[i//4!=j//4]),
              min_wall=wall)

def search(o,label,t,b,cap,worst,fixed=None):
    begin=CPU()
    bounds,index,M=model(t,b,fixed)
    stack=[()];trace=[];unsure=[];dead=0;branched=0;sol=None
    options=dict(threads=1,time_limit=.25,dual_feasibility_tolerance=1e-9,primal_feasibility_tolerance=1e-9)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        while stack and len(trace)<cap and CPU()<87:
            node=stack.pop()
            rows=M[list(node)] if node else None
            lp=linprog(np.zeros(6),-rows[:,:6] if node else None,
                       -rows[:,6]-G if node else None,bounds=bounds,method='highs',options=options)
            if lp.status==2:
                trace.append(2);dead+=1;continue
            if not lp.success:
                trace.append(dict(status=lp.status,why=lp.message))
                unsure.append(node);continue
            p=lp.x
            values=M[:,:6]@p-M[:,6]
            bad=(p<bounds[:,0]-2e-9).any()or(p>bounds[:,1]+2e-9).any()
            if bad or (node and min(values[list(node)])<ACCEPT):
                trace.append(dict(status='precision',p=p.tolist()))
                unsure.append(node);continue
            best=np.maximum.reduceat(values,index[:-1])
            violated=np.flatnonzero(best<ACCEPT)
            if not len(violated):
                sol=check(o,label,p,t,b)
                trace.append(dict(status='ok' if sol else 'rejected',p=p.tolist()))
                if sol:break
                unsure.append(node);continue
            i=int(np.argmin(best)if worst else violated[0])
            assert not any(index[i]<=row<index[i+1]for row in node)
            by_gap=sorted(range(index[i],index[i+1]),key=lambda row:-values[row])
            trace.append([p.tolist(),i,by_gap])
            stack.extend(node+(r,)for r in reversed(by_gap))
            branched+=1
    evidence=dict(trace=trace,queued=stack,unresolved=unsure)
    blob=gzip.compress(json.dumps(evidence,separators=(',',':')).encode(),mtime=0)
    archive=label+'.json.gz';(o/archive).write_bytes(blob)
    why='hit' if sol else ('node_limit' if stack and len(trace)>=cap else 'cpu_stop' if stack else
              'unresolved' if unsure else 'numerical_exhaustion')
    result=dict(name=label,half_tangents=t,box=b,worst=worst,
             fixed=None if fixed is None else fixed.tolist(),cap=cap,lp=len(trace),
             infeasible=dead,splits=branched,pending=len(stack),unresolved=len(unsure),
             cpu=CPU()-begin,outcome=why,end=sol,evidence=archive,sha=sha(blob))
    print(label,why,'LP',len(trace),'queued',len(stack),'CPU',round(CPU(),3))
    return result

def main(o):
    t=(1/80,0.,0.);c=6399/6401;s=160/6401;h=c+s
    b=2+2*h+.0001
    analytic=np.array([[(c-s)/2,h/2],[.5,h+.5],[h+.5,.5]])*(1+2e-6)
    d=dict(plan=sha(Path(__file__).with_name('PLAN.md').read_bytes()),analytic=check(o,'analytic',analytic,t,b),pairs=[])
    save(o,d)
    assert d['analytic']
    d['fixed']=search(o,'fixed',t,b,64,True,analytic[1:])
    save(o,d)
    if d['fixed']['end']:
        d['cold']=search(o,'cold',t,b,4096,True)
        save(o,d)
    if not d.get('cold',{}).get('end'):
        d['stop']='failed_prerequisite'
    else:
        d['stop']='menu_end'
        for i,triple in enumerate(MENU):
            if CPU()>=82:d['stop']='cpu';break
            pair=[search(o,'case%02d_%d'%(i+1,arm),triple,3.992,512,arm==0)for arm in (0,1)]
            d['pairs'].append(pair);save(o,d)
            if any(x['end']for x in pair):
                d['stop']='hit';break
    d['cpu']=CPU()
    d['lp']=sum(d.get(k,{}).get('lp',0)for k in ('fixed','cold'))+sum(a['lp']for p in d['pairs']for a in p)
    assert d['lp']<=20544
    save(o,d)
    print(d['stop'],d['lp'],d['cpu'])
if __name__=='__main__':main(Path(sys.argv[1]))
