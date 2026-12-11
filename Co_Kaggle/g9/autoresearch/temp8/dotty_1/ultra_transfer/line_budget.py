"""Necessary unit-line capacity condition. Does not read or download packing coordinates."""
import math,argparse,json
from pathlib import Path
import numpy as np
def fold(theta):
    return abs((theta+math.pi/4)%(math.pi/2)-math.pi/4)
def discount(theta):
    a=fold(theta);w=math.cos(a)+math.sin(a);return (w-1)/(w+1)
def threshold(n,L):
    k=math.floor(L);deficit=max(0.,n-k*L);d=deficit/n if n else 0
    dmax=(math.sqrt(2)-1)/(math.sqrt(2)+1)
    if d>dmax+1e-14: mean=None
    else: mean=max(0.,math.pi/4-math.acos(min(1,(1+d)/(1-d)/math.sqrt(2))))
    h=L/(k+1); dh=max(0.,dmax-2*(1-h)); ratio=dh/dmax
    u=d/ratio if ratio>0 else (0. if d==0 else math.inf)
    meanh=(max(0.,math.pi/4-math.acos(min(1,(1+u)/(1-u)/math.sqrt(2))))
           if u<=dmax+1e-14 else None)
    stronger=dict(spacing_limit=h,max_per_tile_discount=dh,min_nonaxis=(math.ceil(deficit/dh-1e-13) if dh>0 else (0 if deficit==0 else None)),unit_discount_required=(deficit/ratio if ratio>0 else (0. if deficit==0 else None)),mean_folded_deg=math.degrees(meanh) if meanh is not None else None)
    return dict(n=n,L=L,spacing_limit_screen=stronger,phase_open=(L-k,1.),capacity=k*L,required_discount=deficit,max_per_tile_discount=dmax,tilt_count_floor=math.ceil(deficit/dmax-1e-13),required_mean_abs_folded_rad=mean,required_mean_abs_folded_deg=math.degrees(mean) if mean is not None else None)
def vertices(t):
    c,s=math.cos(t),math.sin(t)
    return np.array([[c*x-s*y,s*x+c*y] for (x,y) in ((-.5,-.5),(.5,-.5),(.5,.5),(-.5,.5))])
def clip_length(t,x):
    # Independent polygon-edge intersection, not the trapezoid formula from the proof.
    v=vertices(t);lo=np.full_like(x,np.inf);hi=np.full_like(x,-np.inf)
    for (a,b) in zip(v,np.roll(v,-1,axis=0)):
        if abs(b[0]-a[0])<1e-15:continue
        hit=(x>=min(a[0],b[0]))&(x<=max(a[0],b[0]));q=a[1]+(x-a[0])/(b[0]-a[0])*(b[1]-a[1])
        np.minimum(lo,q,out=lo,where=hit);np.maximum(hi,q,out=hi,where=hit)
    return np.maximum(0.,hi-lo)
def check():
    # Generic phases avoid lines collinear with edges. Test offsets relative to arbitrary tile translation.
    phases=np.r_[(np.arange(1001)+.137)/1001,.5]
    theta=np.r_[np.linspace(.00001,math.pi/4,801),np.linspace(-2.31,1.81,122)]
    mn=1;mx=0
    for t in theta:
        observed=sum(clip_length(t,phases+j) for j in (-2,-1,0,1,2))
        d=float(np.min(observed))-(1-discount(t));mn=min(mn,d);mx=max(mx,abs(d))
    # Axis case: collinear with a square side is excluded in the capacity proof.
    phases0=phases[np.abs(phases-.5)>1e-12];axis=np.max(abs(sum(clip_length(0.,phases0+j) for j in (-2,-1,0,1,2))-1))
    assert mn>=-3e-10 and mx<3e-10 and axis<1e-14,(mn,mx,axis)
    # Spacing extension: it claims a lower bound (not always equality, especially at tiny angles).
    violation=0.; cases=0
    for h in [.925,.95,.975,.99,.995,1.0]:
        for t in np.linspace(.001,math.pi/4,137):
            c,s=math.cos(t),math.sin(t)
            observed=sum(clip_length(t,h*(phases+j)) for j in (-2,-1,0,1,2))
            bound=min(1/c,(c+s-h)/(s*c))
            violation=max(violation,bound-float(observed.min()));cases+=len(phases)
    assert violation<3e-10
    return dict(spacing_ext_samples=cases,spacing_ext_max_violation=violation,angles=len(theta),phases_per_angle=len(phases),polygon_slice_sums=len(theta)*len(phases),largest_abs_error_of_minimum=mx,lowest_observed_minus_theory=mn,axis_case_max_error=float(axis))
def main():
 p=argparse.ArgumentParser();p.add_argument('outfile',type=Path);a=p.parse_args()
 res={'scope':'necessary only; no competition offer or new side','polygon_clip_check':check(),'screens':[threshold(n,L) for n,L in [(5,2.7078),(10,3.7078),(17,4.7078),(58,7.98),(75,8.9573),(94,9.98),(138,11.99),(219,14.99),(318,17.9844)]]}
 a.outfile.write_text(json.dumps(res,indent=2));print(json.dumps(res['polygon_clip_check']));print(*[(z['n'],z['tilt_count_floor'],z['required_mean_abs_folded_deg']) for z in res['screens']],sep='\n')
if __name__=='__main__':main()
