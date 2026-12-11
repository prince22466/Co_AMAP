"""Full-pose Möbius transport and matched legal square diagnostics."""
import argparse,hashlib,io,json,math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from autoresearch.common.geometry import bounds,side,save_candidates,groups
from autoresearch.common.score_official import verify
from ..vacancy_relax import optimize

V20_SHA='62a7f4f2d525a07643bfbee5dea1413e5829172b624046086824140e4b398703'
QUARTER=math.pi/2
SIGNS=np.array([[-.5,-.5],[-.5,.5],[.5,.5],[.5,-.5]])
PAD=7e-8
COLD={5:(2.79,4.0),10:(3.76,5.15)}
SEEDS=(857,1203,1777,2791,3391,5311,7877,9539)
ETAS=(.17+.11j,-.17+.11j,.17-.11j,-.17-.11j)
ARMS=('conformal','frozen_bearings','affine_rms','antianalytic_rms','identity')

def xy(z):return np.c_[z.real,z.imag]
def ascomplex(x):return x[:,0]+1j*x[:,1]
def fold(a):return (a+math.pi/4)%QUARTER-math.pi/4

def pairs(q):
    i,j=np.triu_indices(len(q),1); D=q[j,:2]-q[i,:2];a,b=q[i,2],q[j,2]
    C=np.stack([a,a+QUARTER,b,b+QUARTER],axis=1)
    U=np.stack([np.cos(C),np.sin(C)],axis=2)
    proj=np.einsum('nk,nak->na',D,U)
    h=.5*(1+abs(np.cos(a-b))+abs(np.sin(a-b)))
    return i,j,U,proj,h

def sat(q):
    _,_,_,p,h=pairs(q)
    return float(np.min(np.max(abs(p),axis=1)-h))

def span(q):return side(bounds(q))
def verts(q):
    c=np.cos(q[:,2]);s=np.sin(q[:,2])
    u=np.c_[c,s];v=np.c_[-s,c]
    return (q[:,None,:2]+u[:,None,:]*SIGNS[None,:,0,None]+v[:,None,:]*SIGNS[None,:,1,None]).reshape(-1,2)

def proj(q,L):
    q=q.copy()
    V=verts(q);q[:,:2]+=.5*(L-V.max(axis=0)-V.min(axis=0))
    return q

def dilation(q):
    _,_,_,proj,h=pairs(q)
    z=np.max(abs(proj),axis=1)
    if np.min(z)<1e-10:return None,None
    k=max(1.,np.max((h+PAD)/z))
    r=q.copy()
    x=r[:,:2].mean(axis=0)
    r[:,:2]=x+(r[:,:2]-x)*k
    return r,float(k)

def tighten(q,permit=.14):
    # With all pair faces kept (not a truncated neighborhood), freeze
    # bearings and choose each current maximum signed separator.
    n=len(q);p=proj(q,span(q)+5e-7)
    ia,ib,U,S,h=pairs(p);m=np.argmax(abs(S),axis=1)
    present=np.arange(len(ia));v=U[present,m]*np.sign(S[present,m])[:,None]
    A=np.zeros((len(ia)+2*n,2*n+1));B=np.zeros(len(A))
    for k,i,j,d,hh in zip(present,ia,ib,v,h):
        A[k,2*i:2*i+2]=d;A[k,2*j:2*j+2]=-d;B[k]=-hh-PAD
    H=.5*(abs(np.cos(p[:,2]))+abs(np.sin(p[:,2])))+PAD
    for i,r in enumerate(np.repeat(H,2),start=len(ia)):
        A[i,i-len(ia)]=1;A[i,-1]=-1;B[i]=-r
    x=p[:,:2].ravel()
    lo=np.maximum(x-permit,np.repeat(H,2))
    hi=x+permit
    if np.any(hi<lo):return None
    opts=linprog(np.r_[np.zeros(2*n),1.],A_ub=A,b_ub=B,bounds=[*zip(lo,hi),(0,None)],method='highs',
        options=dict(primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9))
    if not opts.success:return None
    return np.c_[opts.x[:-1].reshape(-1,2),p[:,2]]

def route_audit(path,L):
    [(n,direct)]=list(groups(path))
    pp={'decimal':direct,'python':[[repr(float(v)) for v in x] for x in direct]}
    for k,m in [('pandas_default',None),('pandas_round_trip','round_trip')]:
        t=pd.read_csv(path,float_precision=m).to_csv(index=False)
        df=pd.read_csv(io.StringIO(t),dtype=str)
        pp[k]=list(map(tuple,df[['x','y','angle']].to_numpy()))
    rr={}
    for k,raw in pp.items():
        p=np.asarray(raw,float); V=verts(p); mygap=sat(p);r=verify((n,raw))
        if np.any(V.min(axis=0)<0) or np.any(V.max(axis=0)>L) or mygap<5e-8 or r[2] is None:
            raise AssertionError((path,k,L,V.min(axis=0),V.max(axis=0),mygap,r))
        rr[k]=dict(v20=r,wall_min_xy=V.min(axis=0).tolist(),wall_max_xy=V.max(axis=0).tolist(),min_gap=mygap)
    return dict(n=n,file=path.name,wall_box=L,side=max(float(v['v20'][2]) for v in rr.values()),
        routes=rr,sha256=hashlib.sha256(path.read_bytes()).hexdigest())

def cert(path,p,L=None):
    if L is None:L=span(p)+7e-7
    p=proj(p,L)
    n=len(p)
    save_candidates(path,{n:[tuple(repr(float(t)) for t in s) for s in p]})
    return route_audit(path,L)

def mobius(z,a,b,c):return (a*z+b)/(c*z+1)
def tangent(z,a,b,c):return (a-b*c)/(c*z+1)**2

def estimate_mob(z,w):
    return np.linalg.solve(np.stack((z,np.ones(len(z)),-w*z),axis=1),w)

def estimate_aff(z,w):
    return np.linalg.solve(np.c_[xy(z),np.ones(len(z))],xy(w))

def rotation(M):
    U,_,V=np.linalg.svd(M)
    R=U@V
    assert np.linalg.det(R)>0.
    return math.atan2(R[0,1],R[0,0])

def plant_pack(n):
    w=2+2**-.5
    p=[[a,b,0.] for a in (.5,w-.5) for b in (.5,w-.5)]
    p.append([w*.5,w*.5,math.pi/4])
    if n==10:
        p.extend([[x,w+.5,0.] for x in (.5,1.5,2.5)])
        p.extend([[w+.5,y,0.] for y in (.5,1.5)])
    r=np.asarray(p);S=span(r)
    r=proj(r,S)
    r[:,:2]=(r[:,:2]-S*.5)*(1+2e-7)
    assert sat(r)>PAD
    return r,S

def positive(out):
    records=[]
    W=np.array([-.5-.5j,.5-.5j,-.5+.5j])
    for n,eta in [(5,.28+.13j),(10,-.27+.17j)]:
        desired,L=plant_pack(n);gate=L+2.5e-5
        w=ascomplex(desired)/L
        X=w/(1-eta*w)
        pre=np.c_[xy(X)*L,fold(desired[:,2]-np.angle(tangent(X,1.,0.,eta)))]
        _,s=dilation(pre)
        pre[:,:2]*=s
        X*=s
        Z=s*W/(1-eta*W)
        abc=estimate_mob(Z,W);aff=estimate_aff(Z,W)
        t=rotation(aff[:2])
        y=L*mobius(X,*abc);y_aff=L*(np.c_[xy(X),np.ones(len(X))]@aff)
        Y=np.c_[xy(y),fold(pre[:,2]+np.angle(tangent(X,*abc)))]
        pairs_=[
            ('before',pre),
            ('conformal',Y),
            ('affine',np.c_[y_aff,fold(pre[:,2]+t)]),
            ('frozen_bearings',np.c_[xy(y),pre[:,2]])]
        err=float(max(np.max(abs(Y[:,:2]-desired[:,:2])),np.max(abs(fold(Y[:,2]-desired[:,2])))))
        if err>1e-11:raise AssertionError(err)
        control=dict(n=n,strict_width=gate,residual_target_err=err,
            conformal_landmark_err=float(np.max(abs(mobius(Z,*abc)-W))),
            affine_landmark_err=float(np.max(abs(np.c_[xy(Z),np.ones(len(Z))]@aff-xy(W)))),
            source_landmarks_xy=xy(Z).tolist(),target_landmarks_xy=xy(W).tolist(),
            source_centers_XY=pre.tolist(),
            parameters_xy=xy(abc).tolist(),states=[])
        # Verify the exact held-out physical source, not a secretly overlapping seed.
        for mode,coords in pairs_:
            curr=dict(stage=mode, raw_side=span(coords), raw_min_sat=sat(coords))
            if sat(coords)>=PAD-1e-10:
                curr['raw_gate']=cert(out/f'plant{n}_{mode}_raw.csv',coords,gate if span(coords)<gate-1e-8 else None)
            # Guarded fixed-bearing rigid translations are the same optional
            # secondary treatment for all competitors.
            q=tighten(coords)
            e,k=dilation(coords)
            if q is None or span(e)<span(q):q=e
            curr['rigid_repair']=cert(out/f'plant{n}_{mode}_fixed.csv',q,gate if span(q)<gate-1e-8 else None)
            control['states'].append(curr)
        records.append(control)
        print('plant',n,[(x['stage'],round(x['raw_side'],9),round(x['raw_min_sat'],9),round(x['rigid_repair']['side'],9)) for x in control['states']],flush=True)
    return records

class SeedExhausted(Exception):
    pass

def poisson(n,L0,seed):
    rng=np.random.default_rng(seed)
    P=[]
    for j in range(12000):
        a=rng.uniform(-math.pi/4,math.pi/4)
        h=.5*(abs(math.cos(a))+abs(math.sin(a)))
        point=np.r_[rng.uniform(h,L0-h,2),a]
        if len(P)==0 or sat(np.r_[np.array(P),point[None,:]])>2e-4:P.append(point)
        if len(P)==n:return np.asarray(P)
    raise SeedExhausted(n,L0,seed,len(P))

def raw_map(p,eta,method):
    L=span(p);mean=p[:,:2].mean(axis=0)
    q=p.copy()
    z=ascomplex(p[:,:2]-mean)/L
    if np.max(abs(eta*z))>.25:raise AssertionError(('near pole',eta,z))
    f=z/(1+eta*z)
    h=f-z;h-=h.mean()
    full_rms=math.sqrt(np.mean(abs(h)**2))
    if method=='conformal':
        q[:,:2]+=xy(h)*L
        q[:,2]=fold(p[:,2]+np.angle((1+eta*z)**-2))
    elif method=='frozen_bearings':q[:,:2]+=xy(h)*L
    elif method=='antianalytic_rms':
        q[:,:2]+=xy(np.conj(h))*L
        # Derivative of z+overline(h(z)) has symmetric trace-free perturbation;
        # positive-definite Jacobian gives exactly zero polar rotation.
        if np.max(abs((1+eta*z)**-2-1))>=1.:raise AssertionError('anti-map lost positive polar branch')
    elif method=='affine_rms':
        M=np.linalg.lstsq(xy(z),xy(h),rcond=None)[0]
        fit=xy(z)@M
        ratio=full_rms/np.sqrt(np.mean(np.sum(fit*fit,axis=1)))
        q[:,:2]+=fit*(L*ratio)
        q[:,2]=fold(p[:,2]+rotation(np.eye(2)+ratio*M))
    elif method!='identity':raise ValueError(method)
    rms=float(np.linalg.norm(q[:,:2]-p[:,:2])/math.sqrt(len(p)))
    if method!='identity' and abs(rms-L*full_rms)>1e-10:raise AssertionError((method,rms,L*full_rms))
    return q,rms

def recover(p,L):
    # Same released centers and angles, stopping rule, LP and uniform
    # safety correction for all relocation treatments.
    q,it,err=optimize(proj(p,L),L,275)
    candidates=[]
    for k in (q,p):
        w,f=dilation(k)
        if w is not None:candidates.append(w)
    w=tighten(q)
    if w is not None and sat(w)>5e-8:candidates.append(w)
    best=min(candidates,key=span)
    return best,it,err

def cold(out):
    records=[]
    for n,(L,L0) in COLD.items():
        for seed in SEEDS:
            try:
                p=poisson(n,L0,seed+17*n)
            except SeedExhausted as e:
                n0,wide,rngseed,placed=e.args
                records.append(dict(n=n0,seed=seed,strict_width=L,invalid_start=True,
                                    sampler_seed=rngseed,wide_box=wide,placed=placed,budget=12000))
                print('cold start excluded for every arm',n,seed,e.args,flush=True)
                continue
            start=cert(out/f'cold{n}_{seed}_start.csv',p)
            for k,eta in enumerate(ETAS):
                pack=[]
                for name in ARMS:
                    if name=='identity' and k>0:continue
                    q,rms=raw_map(p,eta,name)
                    best,it,err=recover(q,L)
                    usable=span(best)<L-1e-8
                    g=cert(out/f'c{n}_{seed}_{k}_{name}.csv',best,L if usable else None)
                    pack.append(dict(method=name,rms=rms,raw_side=span(q),raw_sat=sat(q),steps=it,
                                     residual=list(map(float,err)),cert=g,gate=bool(g['side']<L)))
                records.append(dict(n=n,strict_width=L,seed=seed,eta=[eta.real,eta.imag],input=start,arms=pack))
            print('cold',n,seed,[(m, sum(int(t['gate']) for r in records if r['n']==n and r['seed']==seed for t in r['arms'] if t['method']==m)) for m in ARMS],flush=True)
    return records

def audit_all(out):
    j=json.loads((out/'receipt.json').read_text())
    rr={}
    for r in j['positive']:
        for p in r['states']:
            for s in ('raw_gate','rigid_repair'):
                if s in p:q=p[s];rr[q['file']]=q
    for r in j['cold']:
        if r.get('invalid_start'):continue
        q=r['input'];rr[q['file']]=q
        for ai in r['arms']:q=ai['cert'];rr[q['file']]=q
    for name,q in rr.items():
        r=route_audit(out/name,q['wall_box'])
        assert r['sha256']==q['sha256'] and abs(r['side']-q['side'])<1e-14
    print('audited',len(rr),'witness CSVs through four parse routes',flush=True)

def summary(cold):
    out={}
    for n,(L,L0) in COLD.items():
        valid=[r for r in cold if r['n']==n and not r.get('invalid_start')]
        exc=[r for r in cold if r['n']==n and r.get('invalid_start')]
        arms={}
        for arm in ARMS:
            records=[(r['seed'],r['eta'],t) for r in valid for t in r['arms'] if t['method']==arm]
            seed,eta,best=min(records,key=lambda item:item[2]['cert']['side'])
            arms[arm]=dict(trials=len(records),passes=sum(r['gate'] for _,_,r in records),
                distinct_gate_seeds=sorted(set(seed for seed,eta,t in records if t['gate'])),best=best['cert']['side'],
                best_csv=best['cert']['file'],best_seed=seed,best_eta=eta)
        matched={}
        for name in ('frozen_bearings','affine_rms','antianalytic_rms'):
            hits=[];wins=[]
            for r in valid:
                d={t['method']:t for t in r['arms']}
                a,b=d['conformal'],d[name]
                hits.append(int(a['gate'])-int(b['gate']))
                wins.append(b['cert']['side']-a['cert']['side'])
            matched[name]=dict(conformal_gate_only=hits.count(1),control_gate_only=hits.count(-1),
                               both_same_gate=hits.count(0),median_side_advantage=float(np.median(wins)),
                               width_wins_gt_1e6=sum(w>1e-6 for w in wins),
                               width_losses_gt_1e6=sum(w< -1e-6 for w in wins))
        out[n]=dict(L=L,valid_starts=len({r['seed'] for r in valid}),excluded=exc,arms=arms,matched=matched)
    return out

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('out',type=Path);a.add_argument('--audit-only',action='store_true');args=a.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    assert hashlib.sha256(Path('autoresearch/common/official_v20.ipynb').read_bytes()).hexdigest()==V20_SHA
    if args.audit_only:
        audit_all(args.out)
        return
    rec=dict(v20_sha=V20_SHA,positive=positive(args.out),cold=cold(args.out))
    (args.out/'receipt.json').write_text(json.dumps(rec,indent=2)+'\n')
    (args.out/'summary.json').write_text(json.dumps(summary(rec['cold']),indent=2)+'\n')
    audit_all(args.out)
if __name__=='__main__':main()
