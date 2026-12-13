"""Globally retile all nominal axis squares around two mobile reconstructed tilted patches."""
from gate import *
import math
PAD=1.5e-6
def axes(a,b):
 t=np.unique(np.round(np.mod([a,b,a+np.pi/2,b+np.pi/2],np.pi),12));u=np.c_[np.cos(t),np.sin(t)]
 return np.r_[u,-u],np.tile(half(a-t)+half(b-t)+PAD,2)
def run(key,shuf,secs,mirror=False):
 old=np.loadtxt(f'coherent_{key}.csv',delimiter=',');label=np.loadtxt(f'inferred_{key}.csv',delimiter=',')[:,2];a=old[:,2].copy()
 if mirror:
    # A true change of interface topology: reflect the five-tile patch in its own local vertical line,
    # including tile frames. Keep that starting geometry and the new histogram identical in the two arms.
    ix=np.isclose(abs(label),np.deg2rad(31.57));cx=old[ix,0].mean();old[ix,0]=2*cx-old[ix,0];a[ix]=-a[ix];label[ix]=-label[ix]
 if shuf:
    order=np.random.default_rng(key+951).permutation(len(a));label=label[order];a=a[order]
 keep=abs(label)>.1;z=label[keep];sel=old[keep,:2];wa=a[keep];uq,gr=np.unique(z,return_inverse=True)
 L=6.995;ks=np.arange(-3,4);dx,dy=np.meshgrid(ks,ks);X=np.c_[dx.ravel(),dy.ravel()]+L/2
 p=np.r_[sel,X];ang=np.r_[wa,np.zeros(len(X))];n=len(p);k=len(sel)
 # Move the two full tilted patches independently; all axis-center positions are generated anew.
 rad=np.r_[np.full(k,.65),np.full(n-k,.5-2e-6)]
 lo=np.maximum(p-rad[:,None],half(ang[:,None])+PAD);hi=np.minimum(p+rad[:,None],L-half(ang[:,None])-PAD)
 Z=2*n;D=Z+n;lb=lo.ravel().tolist()+[1.]*k+[0.]*(n-k)+[-.615]*4;ub=hi.ravel().tolist()+[1.]*n+[.615]*4;integ=[0]*(2*n)+[1]*n+[0]*4
 I=[];J=[];V=[];hh=[]
 def row(ids,v,b):
    I.extend([len(hh)]*len(v));J.extend(ids);V.extend(v);hh.append(b)
 for i in range(k):
    for d in range(2):
        j=2*gr[i]+d;row([2*i+d,D+j],[1,-1],p[i,d]+.035);row([2*i+d,D+j],[-1,1],-p[i,d]+.035)
 if np.any(lo>hi):return {'status':'mandatory patch outside center window'},None
 for i,j in itertools.combinations(range(n),2):
    u,h=axes(ang[i],ang[j]);low=lo[j]-hi[i];high=hi[j]-lo[i]
    if j<k and gr[i]==gr[j]:
        low=np.maximum(low,p[j]-p[i]-.07);high=np.minimum(high,p[j]-p[i]+.07)
    m=(low+high)/2;r=(high-low)/2;g=u@m-h;dr=abs(u)@r
    if np.max(g-dr)>1e-8:continue
    ix=np.flatnonzero(g+dr>=-1e-8)
    if not len(ix):row([Z+i,Z+j],[1,1],1);continue
    subset=[]
    for t in ix:
        d=u[ix]-u[t]
        if np.max(d@m-abs(d)@r-h[ix]+h[t])<1e-8:subset.append(t)
    fs=[]
    for t in subset:
        U=u[t];mm=max(0.,dr[t]-g[t])+1e-7;v=[2*i,2*i+1,2*j,2*j+1];c=[*U,*(-U)];b=-h[t]
        if len(subset)==1:
            if j>=k:v+=[Z+i,Z+j];c+=[mm,mm];b+=2*mm
        else:
            bi=len(lb);lb.append(0);ub.append(1);integ.append(1);fs.append(bi);v.append(bi);c.append(mm);b+=mm
        row(v,c,b)
    if fs:row([Z+i,Z+j,*fs],[1,1,*[-1]*len(fs)],1)
 A=sparse.coo_matrix((V,(I,J)),shape=(len(hh),len(lb))).tocsc();c=np.zeros(len(lb));c[Z:Z+n]=-1
 t=time.time();r=milp(c,integrality=integ,bounds=Bounds(lb,ub),constraints=LinearConstraint(A,-np.inf,hh),options={'threads':1,'time_limit':secs,'mip_feasibility_tolerance':1e-8,'mip_rel_gap':0,'random_seed':1})
 out=dict(arm='shuffled' if shuf else 'coherent',side=L,reflected_minority=mirror,required_moving_tiles=k,axis_slots=n-k,seconds=round(time.time()-t,3),status=r.message,incumbent=None if r.fun is None else int(round(-r.fun)),solver_upper=None if getattr(r,'mip_dual_bound',None) is None else -float(r.mip_dual_bound))
 if r.x is None:return out,None
 used=r.x[Z:Z+n]>.5;q=np.c_[r.x[:2*n].reshape(-1,2),ang][used];out['patch_shifts']=r.x[D:D+4].reshape(-1,2).tolist()
 ck=checks(q);out['v20']=ck;out['legal']=all(z['side'] and float(z['side'])<=L for z in ck.values())
 return out,q
if __name__=='__main__':
 key=int(sys.argv[1]);shuf=int(sys.argv[2]);sec=float(sys.argv[3]);mirror=bool(int(sys.argv[4])) if len(sys.argv)>4 else False;out,q=run(key,shuf,sec,mirror);nm='actual_'+out.get('arm',str(shuf))+('_mirror' if mirror else '');Path(nm+'.json').write_text(json.dumps(out,indent=2)+'\n');print(out,flush=True)
 if q is not None:np.savetxt(nm+'.csv',q,delimiter=',',fmt='%.16g')
