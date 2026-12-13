"""Blind assignment from damaged centers alone, followed by matched coherent-versus-shuffled local repair."""
import sys,json,time,warnings,itertools
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.optimize import milp,Bounds,LinearConstraint
from refit import checks,refit
from pilot import center,half,margin
from relax import relax
warnings.filterwarnings('ignore',message='Unrecognized options detected:')
def infer(xy,L,sgn):
 # Only the supplied population summary, not the held-out true per-tile bearings.
 n=len(xy);ang=np.deg2rad([0.,36.42*sgn[0],31.57*sgn[1]]);cnt=[26,10,5]
 pairs=cKDTree(xy).query_pairs(1.56,output_type='ndarray');I=[];J=[];V=[];lb=[];ub=[]
 def row(j,v,l,h):
    I.extend([len(lb)]*len(j));J.extend(j);V.extend(v);lb.append(l);ub.append(h)
 var=3*n+9*len(pairs);c=np.zeros(var)
 for i in range(n):
    row([3*i,3*i+1,3*i+2],[1]*3,1,1)
    for k,a in enumerate(ang):
        w=np.maximum(0,half(a)-np.minimum(xy[i],L-xy[i]));c[3*i+k]=10*(w@w)
 for k,q in enumerate(cnt):row([3*i+k for i in range(n)],[1]*n,q,q)
 for j,(i,h) in enumerate(pairs):
    z0=3*n+9*j
    for t in range(3):row([z0+3*t+d for d in range(3)]+[i*3+t],[1,1,1,-1],0,0);row([z0+d*3+t for d in range(3)]+[h*3+t],[1,1,1,-1],0,0)
    d=xy[h]-xy[i]
    for k,a in enumerate(ang):
     for t,b in enumerate(ang):
        u=np.array([a,a+np.pi/2,b,b+np.pi/2]);ax=np.c_[np.cos(u),np.sin(u)]
        g=np.max(abs(ax@d)-half(a-u)-half(b-u));fit=2.2*min(0.,g)**2
        if k==t:
            # Axis-neighbor and diagonal-neighbor center vectors carry coarse bearing evidence.
            xi,eta=d@ax[0],d@ax[1];m,nn=np.rint(xi),np.rint(eta)
            if 1<=abs(m)+abs(nn)<=2:fit-=.025*np.exp(-((xi-m)**2+(eta-nn)**2)/(.105**2))/max(1.,abs(m)+abs(nn))
            fit-=.0015*np.exp(-((np.linalg.norm(d)-1)/.13)**2)
        c[z0+3*k+t]=fit
 A=sparse.coo_matrix((V,(I,J)),shape=(len(lb),var)).tocsc()
 r=milp(c,integrality=np.r_[np.ones(3*n),np.zeros(var-3*n)],bounds=Bounds(0,1),constraints=LinearConstraint(A,lb,ub),
       options={'threads':1,'time_limit':4,'random_seed':1})
 if r.x is None:return float('inf'),None,None
 labels=r.x[:3*n].reshape(-1,3).argmax(1);return float(r.fun),ang[labels],dict(signs=sgn,objective=float(r.fun),status=r.message)
def move(p,L,it=480,refside=None):
    if refside is None:refside=L+.3
    # Match the budgets including final exact checking; no original centers or angles are looked up.
    p=center(p,L);q,o,w=relax(p,L,it,.36,.15)
    z=refit(center(q,refside),refside,.26,clearance=3e-7)
    if z is None:return {'soft_residual':max(o,w),'legal':False},None
    ck=checks(z[1]);ok=all(r['side'] and r['reason']=='ok' for r in ck.values())
    return dict(soft_residual=max(o,w),legal=bool(ok),side=max(float(r['side']) for r in ck.values()) if ok else None,v20=ck),z[1] if ok else None
def control(key):
 xy=np.loadtxt(f'blind_{key}.csv',delimiter=',',skiprows=1)
 # Input translations are arbitrary: align observed extent midpoint to benchmark box midpoint before wall penalties.
 xy=xy+(6.9267-xy.max(0)-xy.min(0))/2
 al=[infer(xy,6.9267,s) for s in itertools.product([-1,1],repeat=2)]
 score,a,which=min(al,key=lambda t:t[0])
 if a is None:raise ValueError('no assignment returned')
 data=dict(key=key,assignment=which,alternatives=[m for v,a,m in al]);correct=np.c_[xy,a];np.savetxt(f'inferred_{key}.csv',correct,delimiter=',',fmt='%.12g')
 for nm,aa in [('coherent',a),('shuffled',np.random.default_rng(key+951).permutation(a))]:
    p=np.c_[xy,aa];d,w=move(p,6.965,500,7.15);data[nm]=d
    if w is not None:np.savetxt(f'{nm}_{key}.csv',w,delimiter=',',fmt='%.16g')
 data['threshold_met']=bool(data['coherent'].get('side') and data['coherent']['side']<6.98)
 Path(f'gate_{key}.json').write_text(json.dumps(data,indent=2)+'\n');print(key,[(k,data[k].get('side'),data[k].get('soft_residual')) for k in ['coherent','shuffled']],flush=True)
if __name__=='__main__':control(int(sys.argv[1]))
