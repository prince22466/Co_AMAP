"""Enumerate isolated three-contact births against inherited (fixed) normals.

No S13 coordinates feed either search. The archived CSV is consulted only *after*
candidate generation, to compare scalar scores at matched counts.
"""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import numpy as np
from autoresearch.common.geometry import bounds,grid_side,groups,side
from ..ultra_exchange.multi_exchange import gate
from ..vacancy_relax import repair_fixed_axis

S = 1+1.8e-7                                    # same inflated side as front.cpp
F = np.pi/4
EPS = 3e-9
V20 = '62a7f4f2d525a07643bfbee5dea1413e5829172b624046086824140e4b398703'
S13 = 'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616'

def radius(a):
    return S*.5*(abs(np.cos(a))+abs(np.sin(a)))

def cc(A,B):
    return A[...,0]*B[...,1]-A[...,1]*B[...,0]

def four_gap(c,p):
    c=np.asarray(c); p=np.asarray(p)
    d=c[:,None,:2]-p[None,:,:2]
    a=c[:,None,2]; b=p[None,:,2]; x,y=d[...,0],d[...,1]
    ca,sa,cb,sb=np.cos(a),np.sin(a),np.cos(b),np.sin(b)
    return np.maximum.reduce((abs(ca*x+sa*y),abs(ca*y-sa*x),abs(cb*x+sb*y),abs(cb*y-sb*x)))-.5*S-radius(a-b)

def normals(p,L):
    q=p[:,2,None]+np.array([0,np.pi/2,np.pi,3*np.pi/2])[None,:]
    U=np.stack((np.cos(q),np.sin(q)),axis=-1)
    wall=np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])
    return np.r_[wall,U.reshape(-1,2)],np.r_[[0.,-L,0.,-L],(np.sum(U*p[:,None,:2],axis=2)+S*.5).ravel()]

def birth(p,L):
    p=np.asarray(p)
    N,K=normals(p,L)
    iu=np.array(list(itertools.combinations(range(len(N)),3)),int)
    ns=N[iu]; ks=K[iu]
    lam=np.stack((cc(ns[:,1],ns[:,2]),cc(ns[:,2],ns[:,0]),cc(ns[:,0],ns[:,1])),axis=1)
    m=np.max(abs(lam),axis=1)>1e-8
    # Owner circles: ends of an actual contact are at most sqrt(2)*S away.
    ids=iu//4-1
    d=np.linalg.norm(p[ids.clip(min=0),:2][:,:,None,:]-p[ids.clip(min=0),:2][:,None,:,:],axis=-1)
    owners=(ids>=0)[:,:,None] & (ids>=0)[:,None,:]
    m &= ~np.any(owners & (d>2*np.sqrt(2)*S+1e-8),axis=(1,2))
    ids,ns,ks,lam,iu=ids[m],ns[m],ks[m],lam[m],iu[m]
    ratio=np.argmax(abs(lam),axis=1)
    prod=np.sum(lam*ks,axis=1)
    phases=np.arctan2(N[:,1],N[:,0])
    cuts=np.r_[-F,F]
    for k in range(-4,5):
        e=phases+k*np.pi/2
        cuts=np.r_[cuts,e[(e>-F+1e-12)&(e<F-1e-12)]]
    cuts=np.unique(cuts.round(13)); cuts[0],cuts[-1]=-F,F
    found=[]
    isolating=0
    for lo,hi in zip(cuts[:-1],cuts[1:]):
        mid=(lo+hi)*.5
        C=np.sign(N[:,0]*math.cos(mid)+N[:,1]*math.sin(mid))
        D=np.sign(N[:,0]*math.sin(mid)-N[:,1]*math.cos(mid))
        A=(C*N[:,0]-D*N[:,1])*(S*.5)
        B=(C*N[:,1]+D*N[:,0])*(S*.5)
        a=np.sum(lam*A[iu],axis=1);b=np.sum(lam*B[iu],axis=1);qq=np.hypot(a,b)
        good=(qq>2e-10)&(abs(prod)<=qq+2e-10)
        jj0=np.flatnonzero(good)
        if not len(jj0):continue
        acos=np.arccos(np.clip(-prod[jj0]/qq[jj0],-1,1))
        phase=np.arctan2(b[jj0],a[jj0])
        for s in (-1,1):
            t=(phase+s*acos+np.pi)%(2*np.pi)-np.pi
            keep=(t>=lo-2e-10)&(t<=hi+2e-10)
            t=t[keep]; jj=jj0[keep]
            if not len(jj):continue
            u2=(ratio[jj]+1)%3; u3=(ratio[jj]+2)%3
            uv=ns[jj,u2]; uw=ns[jj,u3]; den=cc(uv,uw)
            r=np.stack((np.cos(t),np.sin(t)),axis=1)
            dx=np.sum(ns[jj]*r[:,None,:],axis=2);dy=cc(ns[jj],r[:,None,:])
            bb=ks[jj]+(abs(dx)+abs(dy))*S*.5
            v=bb[np.arange(len(jj)),u2];w=bb[np.arange(len(jj)),u3]
            xy=np.column_stack(((v*uw[:,1]-w*uv[:,1])/den,(w*uv[:,0]-v*uw[:,0])/den))
            tight=np.max(abs(np.einsum('nki,ni->nk',ns[jj],xy)-bb),axis=1)<4e-9
            h=radius(t)
            good=tight & np.all(xy>=h[:,None]-EPS,axis=1)&np.all(xy<=L-h[:,None]+EPS,axis=1)
            xy,t=xy[good],t[good]
            isolating+=len(t)
            if len(t):found.append(np.c_[xy,t])
    if not found:return np.zeros((0,3)),[len(iu),isolating]
    c=np.concatenate(found)
    idx=np.unique(np.rint(c*1e8).astype(int),axis=0,return_index=True)[1]
    c=c[idx]
    return c[np.min(four_gap(c,p),axis=1)>=-EPS],[len(iu),isolating]

def proof_controls(out):
    receipts=[]
    for a,b in [(0.371,0.),(-.517,0.213)]:
        h=radius(a); u=np.array([math.cos(b),math.sin(b)])
        c=np.array([h,h])
        p=np.array([np.r_[c+(S*.5+radius(a-b))*u,b]])
        L=max(p[0,:2]+radius(b))+.31
        hits,work=birth(p,L)
        nearest=int(np.argmin(np.max(abs(hits-np.r_[c,a]),axis=1)))
        err=float(np.max(abs(hits[nearest]-np.r_[c,a])))
        if err>2e-8:raise AssertionError((p,L,a,err))
        rec=certificate(np.r_[p,hits[nearest:nearest+1]],out/f'analytic_{len(receipts)}.csv')
        receipts.append(dict(angle=a,error=err,work=work,gate=rec))
    # A true count-changing control, in a designated interior vacancy.
    # Eight exact same-bearing neighbors tile the halo. A candidate centered
    # inside the void cannot reach past the enclosing ring, and any intrusion
    # into the halo overlaps. Thus the closed unit cavity requires the same
    # orientation (with guarded dimensions for the larger search squares).
    for a in (0.371, -.517):
        u=np.array([math.cos(a),math.sin(a)])
        v=np.array([-u[1],u[0]])
        L=3*(abs(u[0])+abs(u[1]))*S+.4
        c=np.array([L/2,L/2])
        p=np.array([np.r_[c+S*(i*u+j*v),a] for i,j in itertools.product(range(-1,2),repeat=2) if i or j])
        hits,work=birth(p,L)
        err=np.max(abs(hits-np.r_[c,a]),axis=1)
        if min(err)>2e-8:raise AssertionError((a,hits))
        q=hits[np.argmin(err)]
        base_angles=np.r_[0,np.pi/4,np.ravel(np.array([1,-1])[:,None]*np.array([np.pi/8,np.pi/12,np.pi/6]))]
        # At *any* translation inside this cavity, exceeding the cavity's
        # edge projection is fatal. This is stronger than checking at c only.
        least=float(np.min(2*radius(base_angles-a)-S))
        if least<.003:raise AssertionError((a,least))
        rec=certificate(np.r_[p,q[None,:]],out/f'cavity_{len(receipts)}.csv')
        receipts.append(dict(angle=a,error=float(min(err)),work=work,gate=rec,
            cavity_count_static=8,cavity_count_event=9,least_orientation_width_excess=least))
    return receipts

def certificate(p,path):
    g=gate(path,len(p),[tuple(repr(float(t)) for t in r) for r in p])
    vals=[g[t][2] for t in ('raw','python','pandas')]
    if not all(v is not None for v in vals):raise AssertionError((path,g))
    return dict(maxside=max(map(float,vals)),routes=g)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs',type=Path);parser.add_argument('out',type=Path);parser.add_argument('--baseline',type=Path,default=Path('submissions/submission_13.csv'));args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    for p,want in [(args.baseline,S13),(Path('autoresearch/common/official_v20.ipynb'),V20)]:
        if hashlib.sha256(p.read_bytes()).hexdigest()!=want:raise ValueError((p,'unexpected SHA'))
    base={n:side(bounds([tuple(map(float,p)) for p in rows])) for n,rows in groups(args.baseline)}
    records=[]
    controls=proof_controls(args.out)
    def val(p,stem):
        g=certificate(p,args.out/(stem+'.csv'));g['n']=len(p);g['base']=base.get(len(p),grid_side(len(p)))
        g['gain']=(g['base']-g['maxside'])/len(p)**.5
        if g['maxside']<g['base']-1e-7: print('OFFER',stem,g['gain'],flush=True)
        return g
    for path in sorted(args.inputs.glob('*.json')):
        f=json.loads(path.read_text())
        key=path.stem;n=f['n'];L=f['L']
        raw=np.array(f['layout']); g=val(raw,key+'_raw')
        polish=[]
        for P in [raw,*map(np.array,f['elite'][:11])]:
            q,z=repair_fixed_axis(P)
            if z is not None:polish.append(q)
        if polish:
            chosen=max(polish,key=lambda p:(len(p),-side(bounds(p))))
            g['lp']=val(chosen,key+'_lp')
            if n in (5,10) and (len(chosen)!=n or g['lp']['maxside']>int(n==10)+2+2**-.5+1e-6):
                raise AssertionError(('physical front control failed', key,g['lp']))
        rec=dict(name=key,gate=g,outcomes=f['outcomes'],generated=f['generated'])
        if n>10:
            states=[np.asarray(z) for z in f['elite'][:9]]
            proposals=0; isolated=0; triples=0
            for depth in (1,2):
                new=[]
                for p in states:
                    if len(p)>=n:continue
                    cand,work=birth(p,L);triples+=work[0];isolated+=work[1];proposals+=len(cand)
                    if len(cand):
                        # Prefer independent site choices, then smaller measured span.
                        ids=np.lexsort((abs(cand[:,2]),np.hypot(*(cand[:,:2]-L*.5).T)))
                        new.extend(np.r_[p,cand[i:i+1]] for i in ids[:7])
                if not new:break
                states=sorted(new,key=lambda p:(-len(p),side(bounds(p))))[:14]
            if proposals:
                g2=val(states[0],key+'_events');rec['events_gate']=g2
                top=states[0]
                q,z=repair_fixed_axis(top)
                if z is not None:rec['events_lp']=val(q,key+'_events_lp')
            rec.update(dict(triples=triples,isolated=isolated,proposals=proposals))
        print(key,rec['gate']['n'],rec['gate']['maxside'],rec.get('events_gate',{}).get('n'),rec.get('proposals'),flush=True)
        records.append(rec)
        (args.out/'receipt.json').write_text(json.dumps(dict(controls=controls,results=records),indent=2)+'\n')
if __name__=='__main__':main()
