"""One fixed-57 exploratory wall support exchange. No packing input."""
import math, json, time, sys, hashlib
from pathlib import Path
from decimal import Decimal
import numpy as np
from scipy.optimize import minimize,linprog
from transfer_patch import serialize,verify

W=8.779999; d=math.sqrt(.5); G=1+3e-8
l=.5-d; R=(W-1)*d; C=(1.5*W-5.5)*d; q=(2*W-9)*d; m=(W-3)*d
REG='5e2de5bbf41b6b2c801cd5b5f7e06f2458ca054e'
sha=lambda b:hashlib.sha256(b).hexdigest()
idx=np.arange(11)
lower=np.array([[.5,.5,0.]]*10+[[.5,.5,-np.pi/4]])
upper=np.array([[W-.5,W-.5,np.pi/2]]*10+[[W-.5,W-.5,np.pi/4]])

def xy(S,T,theta=np.pi/4):
    return [5-W/2+d*(S+T),W/2+d*(S-T),theta]

def banks():
    b=[]
    for east in (False,True):
        k=3 if east else 4
        for north in (False,True):
            for i in range(k):
                for j in range(k-i):
                    x=i+.5;y=j+.5
                    b.append([W-x if east else x,W-y if north else y,0.])
    b.extend(xy(i+.5,j+.5) for i in range(5) for j in range(5))
    return np.array(b)

def start(turn):
    c,s=(2499/2501,100/2501) if turn else (1.,0.)
    e=.5*(c+s-1); theta=np.pi/4+math.atan2(s,c)
    P=l+4.5+e; Q=q-(.5+s*(P-m))/c
    X=(c-s)*C-.5-d*c; Y=s*m+c*q-.5
    a,b=c*X+s*Y,-s*X+c*Y
    D=P-a
    def layout(t):
        A,B=(a,b) if t else (P,Q)
        raw=[[l+.5+j-j*t*D/4,R,np.pi/4] for j in range(4)]+[[A,B,theta]]
        arms=[xy(*z) for z in raw]+[xy(y,x,np.pi/2-z) for x,y,z in raw]
        return np.vstack((banks(),arms,[xy(C,C,0)]))
    event=dict(P=P,Q=Q,a=a,b=b,c=c,s=s,e=e,D=D,
               cap_u=c*(C-a)-s*(C-b)-.5-d*c,
               cap_old_s=C-a-d-.5*(c+s),
               bank_v=s*(m-a)+c*(q-b)-.5,
               bank_old_t=q-b-.5*(c+s),control_v=s*(m-P)+c*(q-Q)-.5)
    return layout(0), layout(1),event

def sign(x):
    return np.where(abs(x)<1e-12,0.,np.sign(x))

def assess(p,L=W,derivs=False):
    """Signed SAT plus wall margins. Gradient uses the winning owner and axis."""
    n=len(p);i,j=np.triu_indices(n,1)
    if derivs:
        keep=j>=57;i,j=i[keep],j[keep]
    a=p[:,2];ca=np.cos(a);sa=np.sin(a);delta=a[i]-a[j]
    dc=np.cos(delta);ds=np.sin(delta);h=.5*(1+abs(dc)+abs(ds))
    nx=np.stack([ca[i],-sa[i],ca[j],-sa[j]])
    ny=np.stack([sa[i],ca[i],sa[j],ca[j]])
    x=p[i,0]-p[j,0];y=p[i,1]-p[j,1]
    proj=nx*x+ny*y
    k=np.argmax(abs(proj),axis=0); cols=np.arange(len(k));best=proj[k,cols]
    gap=abs(best)-h
    radius=.5*(abs(ca)+abs(sa))
    walls=np.c_[p[:,:2],L-p[:,:2]]-radius[:,None]
    if not derivs:return gap,walls,i,j
    wr=walls[57:].ravel()
    g=np.r_[gap,wr]
    J=np.zeros((len(g),11,3))
    ux=nx[k,cols]*sign(best);uy=ny[k,cols]*sign(best)
    omega=-x*uy+y*ux
    dh=.5*(sign(ds)*dc-sign(dc)*ds)
    t_i=(k<2)*omega-dh;t_j=(k>=2)*omega+dh
    left=i>=57
    J[cols[left],i[left]-57]=np.stack([ux,uy,t_i],axis=1)[left]
    J[cols,j-57]=np.stack([-ux,-uy,t_j],axis=1)
    dr=.5*(sign(sa)*ca-sign(ca)*sa)
    for r in range(4):
        J[len(gap)+4*idx+r,idx,r%2]=1 if r<2 else -1
        J[len(gap)+4*idx+r,idx,2]=-dr[57:]
    return g,J.reshape(len(g),33)

def report(p,L=W):
    gap,walls,i,j=assess(p,L)
    v=np.maximum(0,-np.r_[gap,walls.ravel()])
    def desc(k):
        if k<len(gap):
            return dict(ids=[int(i[k]),int(j[k])],error=float(v[k]))
        a,b=divmod(k-len(gap),4)
        return dict(ids=[int(a)],wall=['-x','-y','+x','+y'][b],error=float(v[k]))
    return dict(worst=[desc(k) for k in np.argsort(-v,kind='stable')[:2]],
          min_gap=float(gap.min()), min_wall=float(walls.min()),
          conflicts=int((gap< -1e-8).sum()),outside=int((walls< -1e-8).sum()),
          sq=float(v@v))

def legal(p):
    z=report(p);return min(z['min_gap'],z['min_wall'])>=-1e-10

def guard(out,name,p):
    assert legal(p)
    z=p.copy();z[:,:2]=W/2+G*(z[:,:2]-W/2)
    raw=serialize(z)
    # The guarded 8.780 test box must be concentric with the nominal W box.
    centered=z.copy();centered[:,:2]+=(8.780-W)/2
    r=report(centered,8.780)
    v=verify(raw,len(z))
    (out/(name+'.csv')).write_bytes(raw)
    valid=bool(min(r['min_gap'],r['min_wall'])>1e-9 and all(
           a['reason']=='ok' and Decimal(a['side'])<=Decimal('8.780') for a in v.values()))
    return dict(file=name+'.csv',sha256=sha(raw),v20=v,guard=r,valid=valid)

def pilot(out,store):
    results={}
    for arm in ['straight','turned']:
        raw,dis,e=start(arm=='turned')
        base=raw[:-1]
        r=dict(event=e,base=report(base),raw=report(raw),distributed=report(dis))
        print(arm,'preflight',json.dumps(r),flush=True)
        assert abs(e['cap_u'])<1e-12 and abs(e['bank_v'])<1e-12 and abs(e['control_v'])<1e-12
        if arm=='turned':assert e['cap_old_s']<-.01 and e['bank_old_t']<-.005
        assert legal(base)
        r['parser']=guard(out,arm+'_control67',base)
        assert r['parser']['valid']
        assert r['distributed']['worst'][0]['error']<.03 and r['distributed']['outside']==0
        gap,walls,i,j=assess(dis)
        bad={(int(a),int(b)) for a,b in zip(i[gap< -1e-8],j[gap< -1e-8])}
        assert bad=={(k,k+1) for k in range(57,67) if k not in (61,66)}
        assert all(abs(t['error']-e['D']/4)<1e-10 for t in r['distributed']['worst'])
        assert r['raw']['conflicts']==2 and r['raw']['outside']==0
        results[arm]=r
        store[arm+'_raw_init']=raw;store[arm+'_distributed_init']=dis
    return results

def opt(seed,tag,store):
    fixed=seed[:57]
    full=lambda x:np.vstack((fixed,x.reshape(11,3)))
    best=[float('inf'),float('inf'),None];sqbest=[float('inf'),None]
    budget=0
    def inspect(z,g):
        t=np.minimum(g,0);worst=-float(t.min());sq=float(t@t)
        if (worst,sq)<tuple(best[:2]):best[:]=[worst,sq,z.copy()]
        if sq<sqbest[0]:sqbest[:]=[sq,z.copy()]
        return t,sq
    class Limit(Exception):pass
    def fun(z):
        nonlocal budget
        if budget>=240:raise Limit
        budget+=1
        g,J=assess(full(z),derivs=True)
        t,sq=inspect(z,g)
        return sq,2*t@J
    bounds=list(zip(lower.ravel(),upper.ravel()))
    try:
        res=minimize(fun,seed[57:].ravel(),jac=True,method='L-BFGS-B',bounds=bounds,
             options=dict(maxiter=240,maxfun=240,maxls=24,gtol=1e-12,ftol=1e-17,maxcor=18))
        status=str(res.message)
    except Limit:status='budget'
    rec=dict(tag=tag,start=report(seed),evals=budget,loss_status=status,steps=[])
    store[tag+'_loss']=full(sqbest[1]);rec['loss']=report(store[tag+'_loss'])
    assert abs(rec['loss']['sq']-sqbest[0])<1e-10
    z=best[2].copy()
    opts=dict(primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9)
    trust=.035
    for _ in range(20):
        if best[0]<1e-11:break
        g,J=assess(full(z),derivs=True)
        lo=np.maximum(lower.ravel()-z,-trust);hi=np.minimum(upper.ravel()-z,trust)
        lp=linprog(np.r_[np.zeros(33),1.],A_ub=np.c_[-J,-np.ones(len(g))],b_ub=g,
                   bounds=list(zip(lo,hi))+[(0.,None)],method='highs-ds',options=opts)
        item=dict(trust=trust,status=lp.status,accepted=False,before=best[0])
        if lp.success and max(abs(lp.x[:-1]))<=trust+2e-9:
            zz=np.clip(z+lp.x[:-1],lower.ravel(),upper.ravel())
            p=full(zz)
            score=report(p)
            after=score['worst'][0]['error']
            item.update(estimate=float(lp.fun),actual=after)
            if after<best[0]:
                item['accepted']=True
                z=zz;best[:]=[after,score['sq'],z.copy()]
        trust=min(.07,1.2*trust) if item['accepted'] else .5*trust
        rec['steps'].append(item)
    p=full(best[2]);store[tag+'_minimax']=p;rec['minimax']=report(p)
    g,J=assess(p,derivs=True)
    mask=np.flatnonzero(np.arange(33)%3!=2)
    bds=[(u-z0,v-z0) for (u,v),z0 in zip(bounds,best[2])]
    lp=linprog(np.zeros(22),A_ub=-J[:,mask],b_ub=g,
               bounds=[bds[u] for u in mask],method='highs-ds',options=opts)
    rec['hard_status']=lp.status
    if lp.success:
        z=best[2].copy();z[mask]+=lp.x
        proposal=full(np.clip(z,lower.ravel(),upper.ravel()))
        rec['hard']=report(proposal);store[tag+'_hard']=proposal
        if rec['hard']['worst'][0]['error']<rec['minimax']['worst'][0]['error']:p=proposal
    assert (p[57:]>=lower).all() and (p[57:]<=upper).all()
    rec['end']=report(p);store[tag+'_end']=p
    return rec,p

def main(out):
    store={}
    init=pilot(out,store)
    rec=dict(board=REG,W=W,G=G,preflight=init,trials=[])
    (out/'preflight.json').write_text(json.dumps(init,indent=2))
    for mode in ['raw','distributed']:
        for arm in ['straight','turned']:
            tag=arm+'_'+mode
            r,p=opt(store[tag+'_init'],tag,store)
            if legal(p):r['parser']=guard(out,tag+'_68',p)
            rec['trials'].append(r)
            print(tag,r['evals'],len(r['steps']),r['hard_status'],r['end'],flush=True)
    rec['cpu']=time.process_time();assert rec['cpu']<45
    rec['n68_accepted']=sum(x.get('parser',{}).get('valid',False) for x in rec['trials'])
    np.savez_compressed(out/'states.npz',**store)
    (out/'result.json').write_text(json.dumps(rec,indent=2))
    print(rec['cpu'],rec['n68_accepted'])

if __name__=='__main__':main(Path(sys.argv[1]))
