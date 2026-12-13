"""One unit of material, carried as four equal rigid pieces, then reassembled."""
import argparse,hashlib,io,itertools,json,math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from autoresearch.common.geometry import bounds,side,save_candidates,groups
from autoresearch.common.score_official import verify
from ..vacancy_relax import optimize,repair_fixed_axis,repair_uniform

V20_SHA='62a7f4f2d525a07643bfbee5dea1413e5829172b624046086824140e4b398703'
WIDTHS={5:(2.765,4.15),10:(3.745,5.35)}
SEEDS=(199,313,751,1223,1531,2029,2803,4507,7927,9973)
ARMS=('intact','single_porter','four_fragments')
STEPS=(115,115,130,150)
FINAL_STEPS=220
PORT=(.5,.67,.85,1.)
COH=((0.,0.),(.08,.02),(.4,.1),(2.2,.35))
PAD=6e-8
FACES=math.pi/2
SIGNS=np.array([[-.5,-.5],[.5,-.5],[.5,.5],[-.5,.5]])
OFFSETS=.5*SIGNS
PERM=np.array(list(itertools.permutations(range(4))),int)
def fold(a):return (a+math.pi/4)%FACES-math.pi/4
def unit(theta):return np.array([[math.cos(theta),math.sin(theta)],[-math.sin(theta),math.cos(theta)]])

def vertices(q,dims):
    a=q[:,2];u=np.c_[np.cos(a),np.sin(a)];v=np.c_[-u[:,1],u[:,0]]
    return q[:,None,:2]+dims[:,None,None]*(SIGNS[None,:,0,None]*u[:,None,:]+SIGNS[None,:,1,None]*v[:,None,:])

def center(q,dims,L):
    q=q.copy()
    p=vertices(q,dims).reshape(-1,2)
    q[:,:2]+=.5*(L-p.min(axis=0)-p.max(axis=0))
    return q

def pair_geometry(q,dims):
    a=q[:,2];u=np.c_[np.cos(a),np.sin(a)];v=np.c_[-u[:,1],u[:,0]]
    i,j=np.triu_indices(len(q),1);D=q[j,:2]-q[i,:2]
    S=np.stack((u[i],v[i],u[j],v[j]),axis=1)
    var=np.stack((v[i],-u[i],v[j],-u[j]),axis=1)
    pr=np.einsum('nk,nak->na',D,S)
    t=a[j]-a[i];C=np.cos(t);A=np.sin(t)
    h=.5*(abs(C)+abs(A))
    d_h=.5*(-A*np.sign(C)+C*np.sign(A))
    hi=dims[i]*.5+dims[j]*h;hj=dims[j]*.5+dims[i]*h
    h4=np.stack((hi,hi,hj,hj),axis=1)
    k=np.argmax(abs(pr)-h4,axis=1);r=np.arange(len(k))
    der=np.where(k<2,dims[j],dims[i])*d_h
    return i,j,D,S[r,k],var[r,k],pr[r,k],h4[r,k],der,k

def mingap(q,dims):
    if len(q)<2:return math.inf
    *_,pr,h,d,k=pair_geometry(q,dims)
    return float(np.min(abs(pr)-h))

def physical(q,dims,L):
    X=vertices(q,dims).reshape(-1,2)
    return dict(min_gap=mingap(q,dims),lo=X.min(axis=0).tolist(),hi=X.max(axis=0).tolist(),
        max_wall_penalty=float(max(0.,-np.min(X),np.max(X)-L)))

def discipline(path,L):
    [(n,direct)]=list(groups(path));d=np.ones(n)
    data={'direct_decimal':direct,'python_float':[[repr(float(v)) for v in x] for x in direct]}
    for k,m in [('pandas_default',None),('pandas_round_trip','round_trip')]:
        t=pd.read_csv(path,float_precision=m).to_csv(index=False)
        df=pd.read_csv(io.StringIO(t),dtype=str)
        data[k]=list(map(tuple,df[['x','y','angle']].to_numpy()))
    rr={}
    for k,raw in data.items():
        p=physical(np.asarray(raw,float),d,L);r=verify((n,raw))
        if p['min_gap']<4e-9 or p['max_wall_penalty']>0. or r[2] is None:raise AssertionError((path,k,L,p,r))
        rr[k]=dict(v20=r,**p)
    return dict(n=n,file=path.name,wall_box=L,side=max(float(v['v20'][2]) for v in rr.values()),
        routes=rr,sha256=hashlib.sha256(path.read_bytes()).hexdigest())

def cert(path,p,L=None,keep=False):
    if L is None:L=side(bounds(p))+7e-7
    if not keep:p=center(p,np.ones(len(p)),L)
    save_candidates(path,{len(p):[tuple(repr(float(t)) for t in s) for s in p]})
    return discipline(path,L)

def plant(out):
    L=4.3;source=np.array([.70,2.15]);goal=np.array([3.56,2.15])
    walls=np.array([[2.15,.500001,0.],[2.15,2.15,0.],[2.15,3.8-.000001,0.]])
    F=source+OFFSETS
    target=goal+OFFSETS
    records=[]
    # axis-aligned diagonal is not used; each segment has an exact swept rectangle.
    for i in [0,1,3,2]:
        lane=1.325 if OFFSETS[i,1]<0 else 2.975
        assert abs(F[i,1]-lane)>.5 and abs(target[i,1]-lane)>.5
        for toward in (np.array([F[i,0],lane]),np.array([target[i,0],lane]),target[i]):
            lo=np.minimum(F[i],toward)-.25;hi=np.maximum(F[i],toward)+.25
            assert np.min(lo)>=0 and np.max(hi)<=L
            rest=np.r_[walls[:,:2],np.delete(F,i,axis=0)]
            h=np.array([.5]*3+[.25]*3)
            left=rest-h[:,None];right=rest+h[:,None]
            over=np.minimum(right,hi)-np.maximum(left,lo)
            sep=-np.min(over,axis=1)
            if np.min(sep)<-5e-14:raise AssertionError((i, F.copy(), toward, sep))
            records.append(dict(piece=i,from_xy=F[i].tolist(),to_xy=toward.tolist(),
                swept_low=lo.tolist(),swept_high=hi.tolist(),min_separation=float(min(sep))))
            F[i]=toward
    assert np.max(abs(F-target))<1e-14
    # The four disjoint fragment interiors fill area 1, and their bounding
    # hull is exactly the same unit square, with no porter inflation.
    assert np.max(abs(np.ptp(F,axis=0)+.5-1.))<1e-14
    intervals=[(0.,walls[0,1]-.5)]+[(s[1]+.5,t[1]-.5) for s,t in zip(walls[:-1],walls[1:])]+[(walls[-1,1]+.5,L)]
    max_gate=max(j-i for i,j in intervals)
    assert .5<max_gate<1.
    start=cert(out/'planted_start.csv',np.r_[walls,[np.r_[source,0.]]],L,keep=True)
    end=cert(out/'planted_reassembled.csv',np.r_[walls,[np.r_[goal,0.]]],L,keep=True)
    rec=dict(container=L,wall_square_poses=walls.tolist(),source=source.tolist(),destination=goal.tolist(),
        slit_intervals=intervals,maximum_free_vertical_slice=max_gate,material_area=1.,
        fragment_ends=F.tolist(),sweeps=records,start=start,reassembled=end)
    print('plant',len(records),'sweeps; slit',max_gate,'side',end['side'],flush=True)
    return rec

def assignment(q):
    Z=q[-4:,:2]-q[-4:,:2].mean(axis=0)
    off=OFFSETS[PERM]
    dot=np.einsum('nki,ki->n',off,Z)
    cross=np.sum(off[:,:,0]*Z[None,:,1]-off[:,:,1]*Z[None,:,0],axis=1)
    i=int(np.argmax(np.hypot(dot,cross)))
    return off[i],math.atan2(cross[i],dot[i])

def numerical(x,dims,L,weights=None,offsets=None):
    if weights is None:q=x.reshape(-1,3)
    else:q=x[:-1].reshape(-1,3)
    a=q[:,2];xy=q[:,:2];C,S=np.cos(a),np.sin(a)
    h=.5*dims*(abs(C)+abs(S));dh=.5*dims*(-S*np.sign(C)+C*np.sign(S))
    lo=np.maximum(0.,h[:,None]+PAD-xy)
    hi=np.maximum(0.,h[:,None]+PAD+xy-L)
    val=float(np.sum(lo**2+hi**2))
    peak=float(max(np.max(lo),np.max(hi)))
    g=np.c_[2*(hi-lo),2*np.sum(lo+hi,axis=1)*dh]
    i,j,d,u,ur,pr,support,der,k=pair_geometry(q,dims)
    pen=np.maximum(0.,support+PAD-abs(pr))
    val+=np.dot(pen,pen);peak=max(peak,float(np.max(pen)))
    W=2*pen*np.sign(pr)
    gd=-W[:,None]*u
    rot=-W*np.einsum('nk,nk->n',d,ur)
    for f in (0,1):
        g[:,f]+=np.bincount(j,weights=gd[:,f],minlength=len(q))-np.bincount(i,weights=gd[:,f],minlength=len(q))
    g[:,2]+=np.bincount(i,weights=-2*pen*der+np.where(k<2,rot,0),minlength=len(q))
    g[:,2]+=np.bincount(j,weights= 2*pen*der+np.where(k>=2,rot,0),minlength=len(q))
    if weights is None:return val,g.ravel(),peak
    phi=x[-1];A=unit(phi);dA=unit(phi+FACES)
    O=offsets@A;D=q[-4:,:2]-q[-4:,:2].mean(axis=0)-O
    delta=q[-4:,2]-phi
    wc,wa=weights
    val+=wc*np.sum(D*D)+wa*np.sum(np.sin(2*delta)**2)
    g[-4:,:2]+=2*wc*(D-D.mean(axis=0))
    gp=2*wa*np.sin(4*delta)
    g[-4:,2]+=gp
    df=-gp.sum()-2*wc*np.sum(D*(offsets@dA))
    return val,np.r_[g.ravel(),df],peak

def gradient_controls():
    rng=np.random.default_rng(59171)
    out={}
    for kind in (0,1):
        errors=[]
        for _ in range(12):
            q=np.c_[rng.uniform(.2,2.8,(8,2)),rng.uniform(-.6,.6,8)]
            d=np.r_[np.ones(4),[.5]*4]
            w=(.3,.16) if kind else None;offs,t=assignment(q)
            x=np.r_[q.ravel(),t+.05] if kind else q.ravel().copy()
            dr=rng.normal(size=len(x));dr/=np.linalg.norm(dr)
            err=abs((numerical(x+dr*1e-6,d,3.3,w,offs)[0]-numerical(x-dr*1e-6,d,3.3,w,offs)[0])/(2e-6)-np.dot(dr,numerical(x,d,3.3,w,offs)[1]))
            errors.append(float(err))
        if max(errors)>2e-7:raise AssertionError((kind,errors))
        out[str(kind)]=errors
    return out

def polish(q,d,L,iters,weights=None,offs=None,phi=None):
    x=np.r_[q.ravel(),phi] if weights is not None else q.ravel().copy()
    f=lambda z:numerical(z,d,L,weights,offs)[:2]
    r=minimize(f,x,jac=True,method='L-BFGS-B',options=dict(maxiter=iters,ftol=1e-18,gtol=1e-10,maxls=40))
    _,_,peak=numerical(r.x,d,L,weights,offs)
    return (r.x[:-1].reshape(-1,3) if weights is not None else r.x.reshape(-1,3)),int(r.nit),float(peak), (float(r.x[-1]) if weights is not None else None)

def final(q,L):
    q[:,2]=fold(q[:,2])
    raw,it,err=optimize(center(q,np.ones(len(q)),L),L,FINAL_STEPS)
    cleaned=[]
    for p in (q,raw):
        t,w=repair_uniform(p)
        if w is not None and mingap(t,np.ones(len(t)))>4e-9:cleaned.append(t)
    t,w=repair_fixed_axis(raw)
    if w is not None and mingap(t,np.ones(len(t)))>4e-9:cleaned.append(t)
    if not cleaned:raise AssertionError(('irreparable numerical start',L,it,err))
    chosen=min(cleaned,key=lambda r:side(bounds(r)))
    chosen[:,2]=fold(chosen[:,2])
    return chosen,dict(steps=int(it),residuals=list(map(float,err)))

def run(p,L,arm,carry):
    p=p.copy()
    order=[i for i in range(len(p)) if i!=carry]+[carry]
    p=p[order]
    n=len(p);assembly=None;st=[]
    if arm=='four_fragments':
        R=unit(p[-1,2]);F=p[-1,:2]+OFFSETS@R
        q=np.r_[p[:-1],np.c_[F,np.repeat(p[-1,2],4)]]
        d=np.r_[np.ones(n-1),[.5]*4]
        assert sum(d[-4:]**2)==1.
    else:q=p.copy();d=np.ones(n)
    q=center(q,d,L)
    for k,steps in enumerate(STEPS):
        if arm=='four_fragments':
            off,phi=assignment(q)
            q,it,err,theta=polish(q,d,L,steps,COH[k],off,phi)
            cohesion=float(np.max(np.linalg.norm(q[-4:,:2]-q[-4:,:2].mean(axis=0)-off@unit(theta),axis=1)))
            orientation=float(np.max(abs(fold(q[-4:,2]-theta))))
            st.append(dict(max_iterations=steps,nit=it,peak_guarded_overlap_or_wall=err,cohesion=cohesion,bearing_residual=orientation,carrier_area=1.))
        else:
            d[-1]=PORT[k] if arm=='single_porter' else 1.
            q,it,err,_=polish(q,d,L,steps)
            st.append(dict(max_iterations=steps,nit=it,peak_guarded_overlap_or_wall=err,carrier_area=float(d[-1]**2)))
    if arm=='four_fragments':
        origin=q[-4:,:2].mean(axis=0);q=np.r_[q[:-4],np.r_[origin,theta][None,:]]
        assembly=dict(physical_shape='one rigid unit square',center=origin.tolist(),bearing=theta,
                      pre_merge_fragment_center_residual=cohesion,pre_merge_fragment_bearing_residual=orientation,
                      post_merge_raw_max_sat_violation=max(0.,-mingap(q,np.ones(n))))
    assert len(q)==n
    q,r=final(q,L)
    return q,dict(stages=st,assembly=assembly,ordinary_unit_polish=r)

def poisson(n,L0,seed):
    rng=np.random.default_rng(seed)
    P=[]
    for j in range(12000):
        a=rng.uniform(-math.pi/4,math.pi/4)
        h=.5*(abs(math.cos(a))+abs(math.sin(a)))
        point=np.r_[rng.uniform(h,L0-h,2),a]
        if len(P)==0 or mingap(np.r_[np.array(P),point[None,:]],np.ones(len(P)+1))>2e-4:P.append(point)
        if len(P)==n:return np.asarray(P),len(P)
    return None,len(P)

def cold(out):
    records=[]
    for n,(L,L0) in WIDTHS.items():
        for seed in SEEDS:
            p,placed=poisson(n,L0,seed+29*n)
            m=dict(n=n,strict_width=L,wide_source_box=L0,seed=seed,rngseed=seed+29*n,
                   placements=placed,sampler_budget=12000)
            if p is None:
                m['excluded_all_arms']=True;records.append(m)
                print('cold setup excluded',n,seed,placed,flush=True)
                continue
            # The carry identity is fixed by the sampler order, before seeing
            # any gate or alternative result. Same material tile in all arms.
            m['carry_id']=n-1
            m['wide_control']=cert(out/f'cold{n}_{seed}_source.csv',p)
            m['matched']=[]
            for arm in ARMS:
                q,r=run(p,L,arm,n-1)
                inside=side(bounds(q))<L-1e-8
                g=cert(out/f'cold{n}_{seed}_{arm}.csv',q,L if inside else None)
                m['matched'].append(dict(method=arm,gate=bool(g['side']<L),cert=g,**r))
            records.append(m)
            print('cold',n,seed,[(r['method'],round(r['cert']['side'],10),r['gate']) for r in m['matched']],flush=True)
    return records

def aggregate(rows):
    out={}
    for n,(L,L0) in WIDTHS.items():
        valid=[r for r in rows if r['n']==n and not r.get('excluded_all_arms')]
        excluded=[r for r in rows if r['n']==n and r.get('excluded_all_arms')]
        arms={}
        for arm in ARMS:
            records=[(r['seed'],[e for e in r['matched'] if e['method']==arm][0]) for r in valid]
            seed,w=min(records,key=lambda item:item[1]['cert']['side'])
            arms[arm]=dict(trials=len(records),passes=sum(r['gate'] for _,r in records),
                 hits=[s for s,r in records if r['gate']],winner_seed=seed,best=w['cert']['side'],
                 best_csv=w['cert']['file'])
        matches={}
        for m in ('intact','single_porter'):
            wins=[];deltas=[]
            for r in valid:
                k={v['method']:v for v in r['matched']}
                wins.append(int(k['four_fragments']['gate'])-int(k[m]['gate']))
                deltas.append(k[m]['cert']['side']-k['four_fragments']['cert']['side'])
            matches[m]=dict(fragment_only=wins.count(1),control_only=wins.count(-1),same=wins.count(0),
                 median_width_gain=float(np.median(deltas)),width_wins=sum(d>1e-6 for d in deltas),
                 width_losses=sum(d<-1e-6 for d in deltas))
        t=[r['assembly'] for row in valid for r in row['matched'] if r['method']=='four_fragments']
        out[n]=dict(strict_width=L,valid_sources=len(valid),excluded=excluded,arms=arms,matched=matches,
               max_terminal_pre_merge_fragment_center_error=max(s['pre_merge_fragment_center_residual'] for s in t),
               min_terminal_pre_merge_fragment_center_error=min(s['pre_merge_fragment_center_residual'] for s in t))
    return out

def audit(out):
    report=json.loads((out/'receipt.json').read_text())
    data=[report['plant']['start'],report['plant']['reassembled']]
    for r in report['cold']:
        if r.get('excluded_all_arms'):continue
        data.append(r['wide_control'])
        data.extend(a['cert'] for a in r['matched'])
    for p in data:
        r=discipline(out/p['file'],p['wall_box'])
        assert p['sha256']==r['sha256'] and abs(p['side']-r['side'])<1e-14
    print('audited',len(data),'witness CSVs through four parse routes',flush=True)

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('out',type=Path);a.add_argument('--audit-only',action='store_true');args=a.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    assert hashlib.sha256(Path('autoresearch/common/official_v20.ipynb').read_bytes()).hexdigest()==V20_SHA
    if args.audit_only:
        audit(args.out)
        return
    rec=dict(v20_sha=V20_SHA,plant=plant(args.out),gradients=gradient_controls(),cold=cold(args.out))
    (args.out/'receipt.json').write_text(json.dumps(rec,indent=2)+'\n')
    (args.out/'summary.json').write_text(json.dumps(aggregate(rec['cold']),indent=2)+'\n')
    audit(args.out)
if __name__=='__main__':main()
