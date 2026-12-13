"""Crossed elastic continuations of a full-count near miss; no patch ejection or frozen exterior."""
import argparse, json, math
from pathlib import Path
import numpy as np
from autoresearch.common.geometry import bounds,groups
from ..chain_certificate import chains,diagnostic
from ..contact_slope import normalize,solve
from ..vacancy_relax import check
from ..ultra_exchange.multi_exchange import gate
from .strand import optimize,proof
S=Path(__file__).parent
def home(input_path):
    r=dict(groups(input_path))[133]
    p=np.asarray(r,float)
    l,b,u,v=bounds(p);p[:,:2]-=[(l+u)/2,(b+v)/2]
    return p
def warp(p,L,amp,trial,arm):
    q=p.copy()
    # Transverse deflections alternately drive entire rows and columns away
    # from their near-axis predecessor; each reaches zero smoothly at walls.
    x,y=p[:,:2].T
    X=2*x/L;Y=2*y/L
    ampx=amp;ampy=amp
    if arm=='column':ampy=0
    if arm=='row':ampx=0
    phase1=((trial%4)*np.pi/2);phase2=((trial//4)%3)*np.pi*.67
    k=((trial%3)+2)*np.pi/L
    U=ampx*(1-X**4)*np.sin(k*y+phase1)
    V=ampy*(1-Y**4)*np.sin(k*x+phase2)
    if arm!='cross':
        # Equal median translation budget against the crossed arm, rather than
        # giving the latter an automatic energetic advantage.
        rms0=np.sqrt(np.mean(U*U+V*V))
        goal=np.sqrt(np.mean((amp*(1-X**4)*np.sin(k*y+phase1))**2+(amp*(1-Y**4)*np.sin(k*x+phase2))**2))
        s=goal/max(rms0,1e-8);U*=s;V*=s;ampx*=s;ampy*=s
    du=(ampx*(1-X**4))*k*np.cos(k*y+phase1)
    dv=(ampy*(1-Y**4))*k*np.cos(k*x+phase2)
    q[:,:2]+=np.c_[U,V]
    q[:,2]+=.5*(dv-du)
    return q
def measure(p,L):
    q=p.copy()
    b=bounds(q);q[:,:2]-=[b[0],b[1]]
    folded=abs(np.rad2deg((p[:,2]+np.pi/4)%(np.pi/2)-np.pi/4))
    axes=chains(q,12,12.)
    return dict(near_axis_rails=int(sum(folded[np.array(ix)].max()<.15 for ix,_ in axes)),tolerance_lower=diagnostic(q,12,12,.004,.004)[0],width=max(b[2]-b[0],b[3]-b[1]),mean_tilt=float(folded.mean()))
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--out',required=True);a.add_argument('--input',required=True,type=Path)
    arg=a.parse_args()
    o=Path(arg.out);o.mkdir(parents=True,exist_ok=True)
    p=home(arg.input);L=11.992;rec=dict(original=measure(p,L),records=[],best={})
    print('original',rec['original'],flush=True)
    base=p.copy()
    # Record how far the same contact branches can polish without a seam pulse.
    z,l0=normalize(base);z,l0,d=solve(z,l0,True,45)
    r,s=check(z)
    if r is not None:rec['unwarped_polish']=dict(side=s,route=gate(o/'polished.csv',133,r),measure=measure(z,L),stats=d)
    for t in range(12):
        amp=(.065,.13,.24)[t%3]
        for arm in ('cross','row' if t%2 else 'column'):
            v=warp(p,L,amp,t,arm);stats=[measure(v,L)]
            q=v.copy();idx=np.arange(len(v))
            for box,w,k in ((12.025,.016,380),(12.005,.004,520),(L,.001,640),(L,0.,1200),(L,0.,1300)):
                q,s=optimize(q,box,idx,v,w,k);stats.append(s)
            r,side=proof(q,L)
            R=dict(t=t,arm=arm,amp=amp,stats=stats,side=side)
            if r is not None:
                pp=np.array(r,float);R['final']=measure(pp,L)
                if arm not in rec['best'] or side<rec['best'][arm]['side']:
                    rec['best'][arm]=dict(side=side,route=gate(o/f'best133_{arm}.csv',133,r),trial=t)
                    print('best',arm,t,side,R['final'],flush=True)
            rec['records'].append(R)
            (o/'receipt.json').write_text(json.dumps(rec,indent=2))
if __name__=='__main__':main()
