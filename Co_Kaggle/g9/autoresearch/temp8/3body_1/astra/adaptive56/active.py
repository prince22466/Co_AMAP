"""Recompute exact piecewise chord-event peaks; deliberately relocate their contributors, then continuous refit."""
import numpy as np,csv,sys,json
from pathlib import Path
from scipy.optimize import minimize
from refit import refit,checks
from pilot import center,half,margin
def orient(a):
 a=(a+np.pi/4)%(np.pi/2)-np.pi/4;return np.sin(abs(a)),np.cos(a)
def width(d,a):
 s,c=orient(a);d=abs(d);out=np.minimum(1/c,np.maximum(0,(.5*(s+c)-d)/np.maximum(s*c,1e-14)))
 return np.where(s<1e-12,(d<.5*c)/c,out)
def cdf(d,a):
 s,c=orient(a);D=abs(d);e=(c+s)/2;b=(c-s)/2;y=np.where(D<=b,.5+D/c,1-np.maximum(e-D,0)**2/(2*np.maximum(c*s,1e-14)))
 return np.where(d<0,1-y,y)
def avg(d,a,b=.08):return (cdf(d+b,a)-cdf(d-b,a))/(2*b)
def scan(p,d,top=3):
 x=p[:,d];a=p[:,2];s,c=orient(a);q=(s+c)/2;b=(c-s)/2
 # Probe exact breakpoints, centers and one-sided neighbors of discontinuities.
 pp=np.r_[x+q,x-q,x+b,x-b,x];v=np.unique(np.r_[pp,pp-2e-9,pp+2e-9]);W=width(v[:,None]-x,a);load=W.sum(1);out=[]
 for j in np.argsort(load)[::-1]:
  if all(abs(v[j]-k[0])>.48 for k in out):
   out.append((float(v[j]),float(load[j]),W[j]))
   if len(out)==top:break
 return out
def report(p):
 return [dict(axis=d,t=(v:=scan(p,d,1)[0])[0],load=v[1]) for d in (0,1)]
def pairparts(p,i,j):
 a=p[i,2];b=p[j,2];th=np.c_[a,a+np.pi/2,b,b+np.pi/2];U=np.stack([np.cos(th),np.sin(th)],2);D=p[j,:2]-p[i,:2];P=np.einsum('ijk,ik->ij',U,D);win=abs(P).argmax(1);k=np.arange(len(i));u=U[k,win]*np.sign(P[k,win])[:,None]
 return abs(P[k,win])-.5-half(a-b),u,win,D
def dh(a):
 a=(a+np.pi/4)%(np.pi/2)-np.pi/4;return np.where(abs(a)<1e-10,0.,.5*(-np.sin(a)+np.sign(a)*np.cos(a)))
def area_summary(p,d,L):
 # On each open interval between shoulder/end events, the total chord load is affine.
 # Sample at interior quartiles and extrapolate one-sided limits to handle axis-tile jumps.
 x=p[:,d];a=p[:,2];s,c=orient(a);o=(c+s)/2;b=(c-s)/2
 t=np.unique(np.r_[x+o,x-o,x+b,x-b]);l=t[:-1];dt=np.diff(t);v=dt>5e-14;l,dt=l[v],dt[v];w1=width((l+.25*dt)[:,None]-x,a).sum(1);w3=width((l+.75*dt)[:,None]-x,a).sum(1)
 left=1.5*w1-.5*w3;right=1.5*w3-.5*w1;lo=np.minimum(left,right);hi=np.maximum(left,right);peak=float(hi.max())
 def measure(k):
  return dt*np.where(lo>=k,1,np.clip((hi-k)/np.maximum(hi-lo,1e-13),0,1))
 area=float(np.sum(.5*measure(L)*(np.maximum(lo-L,0)+np.maximum(hi-L,0))))
 return dict(peak=peak,axis_measure_over_target=float(measure(L).sum()),integrated_excess=area,width_within_0_1_of_peak=float(measure(peak-.1).sum()))
def physical(p,L):
 i,j=np.triu_indices(len(p),1);v=np.maximum(0,-margin(p[i],p[j]));h=half(p[:,2,None]);return float(v@v+np.sum(np.maximum(0,h-p[:,:2])**2+np.maximum(0,p[:,:2]+h-L)**2))
def popmove(p,L,peaks,wt):
 # Evaluate same permitted moves and true losses in both arms. One large relocation can leave a flat chord plateau.
 # Each candidate re-evaluates whole-axis maxima, including newly introduced events, not just the old peak.
 best=(np.inf,None);out=[];cur=report(p);old=physical(p,L)
 for d in (0,1):
  t,v,W=peaks[d][0];ids=np.flatnonzero(W>0.15);ids=ids[np.argsort(-W[ids])[:11]]
  for g in ids:
   for delta in [-.94,-.55,-.29,.29,.55,.94]:
    test=p.copy();test[g,d]+=delta;ext=half(test[g,2])
    if test[g,d]<ext-.05 or test[g,d]>L-ext+.05:continue
    cost=physical(test,L);meas=scan(test,d,1)[0][1]
    score=cost+wt*(max(meas-L+.015,0)**2+max(cur[1-d]['load']-L+.015,0)**2)
    if score<best[0]:best=(score,(int(g),d,delta,cost,meas))
 threshold=old+wt*sum(max(t['load']-L+.015,0)**2 for t in cur)
 if best[1] and best[0]<threshold-.00001:
  g,d,de,ph,meas=best[1];p=p.copy();p[g,d]+=de
  return p,dict(tile=g,axis=d,delta=de,old_physical=old,new_physical=ph,old_axis_load=cur[d]['load'],new_axis_load=meas)
 return p,None
def soft(p,L,marks,weight,prior,bounds,steps):
 n=len(p);i,j=np.triu_indices(n,1);a0=p[:,2].copy();sel=np.linalg.norm(p[j,:2]-p[i,:2],axis=1)<3.15;i,j=i[sel],j[sel];n=len(p)
 def obj(flat):
  x=flat.reshape(n,3);a=x[:,2];gap,u,win,D=pairparts(x,i,j);bad=np.maximum(3e-7-gap,0);v=-2*bad;inc=v[:,None]*u
  pg=np.stack([np.bincount(j,inc[:,t],minlength=n)-np.bincount(i,inc[:,t],minlength=n) for t in (0,1)],1)
  ag=np.bincount(np.where(win<2,i,j),v*(-u[:,1]*D[:,0]+u[:,0]*D[:,1]),minlength=n)
  dv=v*dh(a[i]-a[j]);ag+=np.bincount(j,dv,minlength=n)-np.bincount(i,dv,minlength=n)
  h=half(a[:,None]);low=np.maximum(0,h-x[:,:2]+3e-7);high=np.maximum(0,x[:,:2]+h-L+3e-7)
  pg+=2*(high-low);ag+=2*(high+low).sum(1)*dh(a);val=bad@bad+np.sum(low**2+high**2)
  for d,t in marks:
   dd=t[:,None]-x[:,d];b=.08;theta=a[None,:];y=avg(dd,theta,b);ex=np.maximum(y.sum(1)-L+.012,0);val+=weight*(ex@ex);v=2*weight*ex
   pg[:,d]+=v@((width(dd-b,theta)-width(dd+b,theta))/(2*b))
   da=2e-6;ag+=v@((avg(dd,theta+da,b)-avg(dd,theta-da,b))/(2*da))
  val+=.000008*np.sum((x-p)**2);grad=np.c_[pg,ag]+.000016*(x-p)
  return val,grad.ravel()
 lo=p-np.array([.48,.48,.30]);hi=p+np.array([.48,.48,.30]);lo[:,2]=np.maximum(lo[:,2],prior-bounds);hi[:,2]=np.minimum(hi[:,2],prior+bounds)
 r=minimize(obj,p.ravel(),jac=True,method='L-BFGS-B',bounds=list(zip(lo.ravel(),hi.ravel())),options={'maxiter':steps,'gtol':4e-8,'ftol':1e-12,'maxls':16})
 return r.x.reshape(n,3),float(r.fun)
def pipeline(p,L,active,prior,bounds,stages=3):
 wt=1.0 if active else 0.;trace=[];prev=[[],[]]
 for st in range(stages):
  peaks=[scan(p,d) for d in (0,1)];p,m=popmove(p,L,peaks,wt)
  cur=[scan(p,d) for d in (0,1)];marks=[]
  for d in (0,1):
   new=[k[0] for k in cur[d] if k[1]>=L-.035]
   marks.append((d,np.array(list(dict.fromkeys(new+prev[d])))));prev[d]=new
  p,loss=soft(p,L,marks,.26*wt,prior,bounds,135)
  trace.append(dict(before=[[(t,l) for t,l,_ in z] for z in peaks],move=m,marks=[a.tolist() for _,a in marks],softloss=loss,after=report(p),section_areas=[area_summary(p,d,L) for d in (0,1)]))
 return p,trace
def hard(p,L):
 ans={}
 for cap in [L,8.-1e-8,8.85] if L>5 else [L,2.1]:
  z=refit(center(p,cap),cap,.6,clearance=1.0e-6);k=f'{cap:.8f}'
  if z is None:ans[k]=None;continue
  ck=checks(z[1]);ans[k]=dict(v20=ck,chords=report(z[1]),tilt_ge3=int(np.count_nonzero(abs((z[1][:,2]+np.pi/4)%(np.pi/2)-np.pi/4)>=np.deg2rad(3))))
  if not all(t['reason']=='ok' for t in ck.values()):raise ValueError(ck)
  if len(p)==56 and cap>8 and 'OUTPUT_PREFIX' in globals():np.savetxt(OUTPUT_PREFIX+'_legal.csv',z[1],delimiter=',',fmt='%.16g')
  if len(p)==56 and max(float(t['side']) for t in ck.values())<8:np.savetxt('candidate56.csv',z[1],delimiter=',',fmt='%.16g')
 return ans
def gate():
 # A colliding double-occupied bottom-left site creates three tiles in a 2.035-wide row; upstairs-left is vacant.
 p=np.array([[.51,.51,0.],[1.52,.51,0.],[.51,.535,0.],[1.52,1.52,0.]]);L=2.035;out={}
 for active in (False,True):
  q,tr=pipeline(p,L,active,p[:,2],np.zeros(4),2);z=hard(q,L);out[str(active)]={'trace':tr,'refits':z}
  if active and (not z['2.03500000'] or not any(t['move'] for t in tr)):raise ValueError(out)
 counter=np.array([[.76,.76,0.],[.97,.97,0.]])
 if max(m['load'] for m in report(counter))>=3 or all(v['reason']=='ok' for v in checks(counter).values()):raise ValueError('bad negative')
 out['insufficient']={'box':3,'diagnostic':report(counter),'v20':checks(counter)};Path('gate.json').write_text(json.dumps(out,indent=2));print('gate',list(out))
def start():
 with open('../../s13.csv') as fl:
  rows=[]
  for r in csv.DictReader(fl):
   nn=int(r['n'])
   if nn>55:break
   if nn==55:rows.append([float(r[k]) for k in ('x','y','angle')])
 p=center(np.array(rows),7.98);p[:,2]=(p[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
 # Select physical voids from all three representative newcomer bearings; no protected subset or donor wall.
 cand=[]
 for a in [0.,np.deg2rad(-22.3),np.pi/4]:
  h=half(a)*1.00001
  for x in np.linspace(h,7.98-h,53):
   y=np.linspace(h,7.98-h,53);v=np.c_[np.full(len(y),x),y,np.full(len(y),a)];m=margin(np.repeat(v,len(p),axis=0),np.tile(p,(len(v),1))).reshape(len(v),-1)
   harms=np.maximum(0,-m);cand.extend([(score,float(x),float(yy),float(a)) for score,yy in zip(np.sum(harms**2,1),y)])
 chosen=[]
 for rec in sorted(cand):
  if all(np.hypot(rec[1]-r[1],rec[2]-r[2])>.94 for r in chosen):chosen.append(rec)
  if len(chosen)==2:break
 for i,r in enumerate(chosen):np.savetxt(f'start{i}.csv',np.r_[p,[r[1:]]],delimiter=',',fmt='%.16g')
 Path('seeds.json').write_text(json.dumps(chosen,indent=2));print(chosen)
def real(key,active):
 global OUTPUT_PREFIX
 OUTPUT_PREFIX=f'real{key}{active}'
 p=np.loadtxt(f'start{key}.csv',delimiter=',');prior=p[:,2].copy();bounds=np.where(abs(prior)>np.deg2rad(10),np.deg2rad(5),np.deg2rad(19));q,tr=pipeline(p,7.98,active,prior,bounds,4)
 np.savetxt(OUTPUT_PREFIX+'_soft.csv',q,delimiter=',',fmt='%.16g');z=hard(q,7.98);out=dict(seed=key,active=active,initial=report(p),trace=tr,refits=z);Path(f'real{key}{active}.json').write_text(json.dumps(out,indent=2));print(key,active,[(k,float(v['v20']['decimal']['side']) if v else None) for k,v in z.items()],flush=True)
if __name__=='__main__':
 if sys.argv[1]=='gate':gate()
 elif sys.argv[1]=='seed':start()
 else:real(int(sys.argv[1]),bool(int(sys.argv[2])))
