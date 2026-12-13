"""Upper bounds over both continuous longitudinal phases, at fixed vertical ladder levels."""
import argparse,json,math
from pathlib import Path
import numpy as np
from .commensurate import P,h,ladder,independent,collisions
from .bridge import POLICIES
S=Path(__file__).parent
def wall_max(A,L,d):
    hw=h(float(A[0,2]))-P
    t=np.sort(np.r_[0.,d,(-L/2+hw-A[:,0])%d,(L/2-hw-A[:,0])%d])
    t=t[np.r_[True,np.diff(t)>2e-10]]
    E=np.r_[t,(t[:-1]+t[1:])*.5]
    x=A[:,0,None]+E[None,:]
    lo=np.ceil((-L/2+hw-x)/d-2e-11).astype(int)
    hi=np.floor((L/2-hw-x)/d+2e-11).astype(int)
    return int(np.max(np.maximum(0,hi-lo+1).sum(axis=0)))
def cap(A,B,L,d,mode):
    am,bm=wall_max(A,L,d),wall_max(B,L,d)
    aw,bw=h(float(A[0,2])),h(float(B[0,2]))
    amin=max(0,math.floor((L-2*aw-2*P)/d))
    bmin=max(0,math.floor((L-2*bw-2*P)/d))
    if not amin or not bmin:return dict(upper=am+bm,each_max=[am,bm],guaranteed_min=[amin,bmin],cover_lower=0,event_count=0)
    i,j,l,r=collisions(A,B,-P)
    if mode=='in_window':
        X=L-aw-bw-d-2*P
        if X<0:return dict(upper=am+bm,each_max=[am,bm],guaranteed_min=[amin,bmin],cover_lower=0,event_count=0)
        l=np.maximum(l,-X);r=np.minimum(r,X)
        k=l<r;i,j,l,r=i[k],j[k],l[k],r[k]
    l=l+2e-10;r=r-2e-10
    keep=l<r;i,j,l,r=i[keep],j[keep],l[keep],r[keep]
    dx=B[j,0]-A[i,0]
    E=np.unique(np.r_[0.,d,(l-dx)%d,(r-dx)%d])
    ev=np.r_[E,(E[:-1]+E[1:])*.5]
    wa=np.full(len(A),amin);wb=np.full(len(B),bmin);tot=int(sum(wa)+sum(wb))
    lower=tot
    for z in ev:
        dd=(dx+z+d/2)%d-d/2
        hit=(dd>l)&(dd<r)
        value,_,_=independent(wa,wb,i[hit],j[hit])
        C=tot-value
        lower=min(C,lower)
        if lower==0:break
    return dict(upper=am+bm-lower,each_max=[am,bm],guaranteed_min=[amin,bmin],cover_lower=lower,event_count=len(ev))
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--out',required=True)
    a.add_argument('--ladder-receipt',type=Path,default=S/'probe'/'compact.json')
    arg=a.parse_args()
    o=Path(arg.out)
    q=json.loads(arg.ladder_receipt.read_text())
    out=[]
    for rec in q['records']:
        L=rec['L'];d=rec['period'];a,b=rec['pair'];t=rec['vertical_policy']
        s,w,u,v,sig=POLICIES[t]
        A=ladder(L,tuple(a),u,(-L/2,s*L+w))
        B=ladder(L,tuple(b),v,(s*L-w,L/2))
        D=cap(A,B,L,d,rec['kind'])
        assert D['upper']>=rec['crop_count'],(D,rec)
        rec2=dict(n=rec['n'],L=L,family=rec['pair'],mode=rec['kind'],vertical_policy=t,found=rec['crop_count'],**D)
        out.append(rec2)
        o.write_text(json.dumps(out,indent=2))
    print({n:[len([j for j in out if j['n']==n and j['upper']<n]),len([j for j in out if j['n']==n]),
                 max(j['upper'] for j in out if j['n']==n)] for n in (90,384)},flush=True)
if __name__=='__main__':main()
