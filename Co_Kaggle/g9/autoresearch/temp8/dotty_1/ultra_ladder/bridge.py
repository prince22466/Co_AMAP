"""Insert an independently tiled charge packet and reselect whole ladder residue levels."""
import argparse, itertools,json,math
from pathlib import Path
import numpy as np
from .commensurate import P,ladder,x_range,collisions,independent,h
from ..ultra_slip.islands import refill,safety,rot
S=Path(__file__).parent
POLICIES=[(0.,0.35,0.,.5,1),(.20,.70,.5,.5,-1),(.14,1.20,.12,.43,1),(.27,.80,0.,.5,-1),
          (-.13,1.36,.34,.11,1),(.04,1.65,.42,.13,-1),(.32,1.5,.5,0,1),(.11,1.9,0,.0,-1)]
def motif(n,a=0.):
    L=2+1/math.sqrt(2)+6e-7
    p=np.asarray([[.5,.5,0.],[.5,L-.5,0.],[L-.5,.5,0.],[L-.5,L-.5,0.],[L/2,L/2,np.pi/4]])
    if n==10:
        p=np.r_[p,np.array([[L+.5,y+.5,0.] for y in range(3)]+[[x+.5,L+.5,0.] for x in range(2)])]
        L+=1
    p[:,:2]=(p[:,:2]-L/2)@rot(a)
    p[:,2]+=a
    return p
def pack_levels(A,aa,la,ha,valid,d):
    p=[];tags=[]
    for i in np.flatnonzero(valid):
        for j in range(la[i],ha[i]+1):
            p.append([aa[i]+j*d,A[i,1],A[i,2]]);tags.append(i)
    return np.array(p).reshape(-1,3),np.array(tags,dtype=int)
def original(rec):
    L=rec['L'];d=rec['period'];a,b=rec['pair'];t=rec['vertical_policy']
    s,w,u,v,sig=POLICIES[t]
    y=s*L
    A=ladder(L,tuple(a),u,(-L/2,y+w));B=ladder(L,tuple(b),v,(y-w,L/2))
    eta=rec['x_phase'];delta=rec['relative_phase']
    xa=A[:,0]+eta;xb=B[:,0]+eta+delta
    la,ha,wa=x_range(L,float(A[0,2]),xa,d);lb,hb,wb=x_range(L,float(B[0,2]),xb,d)
    i,j,l,r=collisions(A,B)
    diff=xb[j]-xa[i]
    wrap=np.rint(diff/d).astype(int);dx=diff-wrap*d
    hit=(dx>l-1e-11)&(dx<r+1e-11)
    if rec['kind']=='in_window':
        hit &= ((lb[j]-ha[i])<=-wrap)&((-wrap)<=(hb[j]-la[i]))
    A0,j0=pack_levels(A,xa,la,ha,wa>0,d)
    B0,j1=pack_levels(B,xb,lb,hb,wb>0,d)
    base,_,_=independent(wa,wb,i[hit],j[hit],False)
    assert base==rec['crop_count'],(base,rec)
    return dict(A=A,B=B,d=d,L=L,xa=xa,xb=xb,la=la,ha=ha,lb=lb,hb=hb,wa=wa,wb=wb,T=np.r_[A0,B0],labels=np.r_[j0,j1+len(wa)],i=i[hit],j=j[hit],y=y,pre=base)
def forbidden(T,Q):
    # v itself is a displacement of the independently tiled bridge, not
    # a phase or continuous move of a previously selected ladder subset.
    if not len(T):return np.array([],int),np.empty(0),np.empty(0)
    angleA=T[:,2,None];angleB=Q[None,:,2];dy=Q[None,:,1]-T[:,None,1]
    eps=.5*(1+abs(np.sin(angleA-angleB))+abs(np.cos(angleA-angleB)))+P
    lo=np.full(dy.shape,-np.inf);hi=np.full(dy.shape,np.inf);ok=np.ones(dy.shape,bool)
    for t in (angleA,angleA+np.pi/2,angleB,angleB+np.pi/2):
        c,s=np.cos(t),np.sin(t);nz=abs(c)>2e-11
        cc=np.where(nz,c,1.)
        okay=nz|(abs(s*dy)<eps)
        ok&=okay
        a=(-eps-dy*s)/cc;b=(eps-dy*s)/cc
        lo=np.maximum(lo,np.where(nz,np.minimum(a,b),-np.inf))
        hi=np.minimum(hi,np.where(nz,np.maximum(a,b),np.inf))
    i,j=np.where(ok&(lo<hi))
    x=Q[j,0]-T[i,0]
    return i,lo[i,j]-x,hi[i,j]-x
def eventfit(base,n,y,a):
    L=base['L'];Q=motif(n,a);Q[:,1]+=y
    w=.5*(abs(np.cos(Q[:,2]))+abs(np.sin(Q[:,2])))+P
    if np.max(abs(Q[:,1])+w)>L/2:return None
    l=-L/2-min(Q[:,0]-w);r=L/2-max(Q[:,0]+w)
    if l>r:return None
    ix,A,B=forbidden(base['T'],Q);idx=base['labels'][ix]
    m=(A<r)&(B>l)
    idx,A,B=idx[m],A[m],B[m]
    E=np.sort(np.r_[l,r,np.clip(np.r_[A,B],l,r)])
    E=E[np.r_[True,np.diff(E)>2e-10]]
    pts=np.r_[E,(E[:-1]+E[1:])*.5]
    best=(-1,None)
    ws0=np.r_[base['wa'],base['wb']]
    s=len(base['wa'])
    i,j=base['i'],base['j']
    for x in pts:
        block=np.unique(idx[(A<x+2e-11)&(x-2e-11<B)])
        z=ws0.copy();z[block]=0
        count,_,_=independent(z[:s],z[s:],i,j)
        if count>best[0]:best=(count,(z.copy(),float(x)))
    count,(z,x)=best
    _,U,V=independent(z[:s],z[s:],i,j,True)
    P0,_=pack_levels(base['A'],base['xa'],base['la'],base['ha'],U,base['d'])
    P1,_=pack_levels(base['B'],base['xb'],base['lb'],base['hb'],V,base['d'])
    Q[:,0]+=x
    nd=len(P0)+len(P1)+len(Q)
    assert nd==count+n
    return dict(bridge_tiles=n,base=base['pre'],count=nd,relative_delta=nd-base['pre'],events=len(pts),bridge_y=y,bridge_angle=a,bridge_x=x,counts_by_grain=[len(P0),len(P1),len(Q)]),np.r_[P0,P1,Q]
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--out',required=True)
    arg=a.parse_args()
    o=Path(arg.out);o.mkdir(parents=True,exist_ok=True)
    b=json.loads((S/'probe/receipt.json').read_text())
    output=dict(controls=[],records=[],best={})
    for n in (5,10):
        p=motif(n)
        output['controls'].append(safety(p,o/f'charge{n}.csv',n//5+1+1/math.sqrt(2)+6e-7))
    for target,r in ((90,4),(384,3)):
        raw=[x for x in b['records'] if x['n']==target and x['kind']=='in_window']
        pre=[]
        for m,rec in enumerate(sorted(raw,key=lambda x:-x['crop_count'])[:r]):
            base=original(rec)
            for n,y,a0 in itertools.product((5,10),(-.49,.21), (0.,-.115)):
                z=eventfit(base,n,base['y']+y,a0)
                if z is None:continue
                meta,p=z
                meta.update(target=target,base_index=m,source=rec)
                pre.append((meta,p,rec['L']))
                output['records'].append(meta)
            print(target,'base',m,base['pre'],'max',max(z[0]['count'] for z in pre),flush=True)
            (o/'receipt.json').write_text(json.dumps(output,indent=2))
        if not pre:continue
        for meta,p,L in sorted(pre,key=lambda r:-r[0]['count'])[:8]:
            q=max((refill(p,L,c,ax) for c,ax in itertools.product((None,-1.,.34),(0,1))),key=len)
            r=np.r_[p,q]
            key=str(target)
            if key not in output['best'] or len(r)>output['best'][key]['verification']['count']:
                a1=safety(r,o/f'best_bridge{target}.csv',L)
                output['best'][key]=dict(verification=a1,recipe=meta)
                print(target,'with bridge and cap',len(r),a1['side'],flush=True)
        (o/'receipt.json').write_text(json.dumps(output,indent=2))
if __name__=='__main__':main()
