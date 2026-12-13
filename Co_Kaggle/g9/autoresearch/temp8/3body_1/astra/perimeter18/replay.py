import math,sys,numpy as np,pandas as pd,csv,hashlib,json
from decimal import Decimal as DD
from fractions import Fraction as F
from pathlib import Path
from autoresearch.common.metric_v20 import evaluate_single_puzzle as metric

def need(ok,msg):
 if not ok:raise ValueError(msg)
L=F('4.82')
def cs(u):return (1-u*u)/(1+u*u),2*u/(1+u*u)
def pitch(u,v):
 a,b=cs(u);c,d=cs(v);dh=(abs(c)+abs(d)-abs(a)-abs(b))/2;H=(1+abs(a*c+b*d)+abs(a*d-b*c))/2;direc=[(a,b),(-b,a),(c,d),(-d,c)];return min((H-(y if x>0 else -y)*dh)/abs(x) for x,y in direc if x)
def ring(angles):
 out=[];directions=[(1,0),(0,1),(-1,0),(0,-1)];origin=[(0,0),(L,0),(L,L),(0,L)];g=[]
 for wall in range(4):
  us=[angles[(3*wall+i)%12] for i in range(4)];hs=[sum(map(abs,cs(u)))/2 for u in us];ds=[pitch(u,v) for u,v in zip(us,us[1:])];slack=L-hs[0]-hs[-1]-sum(ds);need(slack>0,'negative corner budget');g.append(str(slack));parts=[F(1,5),F(1,2),F(3,10)];parts=parts[::-1] if wall%2 else parts;x=hs[0];tx,ty=directions[wall];ox,oy=origin[wall];
  for i in range(3):
   out.append((ox+tx*x-ty*hs[i],oy+ty*x+tx*hs[i],us[i]));x+=ds[i]+parts[i]*slack
  need(x==L-hs[-1],'end socket mismatch')
 return out,g

def chords(theta,y):
 c,s=math.cos(theta),math.sin(theta);w=c+s
 if s<1e-14:return 1. if 0<y<1 else 0.
 return max(0.,min(1/c,y/(c*s),(w-y)/(c*s)))
def check(path):
 need(hashlib.sha256(path.read_bytes()).hexdigest()=='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616','incorrect baseline');old={};group={n:[] for n in [5,13,17,18]};
 for r in csv.DictReader(path.open()):
  n=int(r['n']);
  if n in group:group[n].append(r)
  if n>18:break
 for n,rs in group.items():
  if rs:_,_,ss,why=metric(n,rs);need(why=='ok','baseline');old[n]=ss
  else:old[n]=str(math.ceil(math.sqrt(n)))
 core=np.array([[float(r[k]) for k in ('x','y','angle')] for r in group[5]]);core[:,:2]*=1+3e-8;ht=((np.abs(np.cos(core[:,2]))+np.abs(np.sin(core[:,2])))/2)[:,None];core[:,:2]+=(float(L)-(core[:,:2]+ht).max(0)-(core[:,:2]-ht).min(0))/2; allcorn=[F(1,70)]*12;turn=[F(1,60),F(-1,100),F(1,75),F(-1,65),F(1,110),F(-1,95),F(1,80),F(-1,60),F(1,100),F(-1,90),F(1,70),F(-1,80)];out=[]
 for tag,U in [('same',allcorn),('turn',turn)]:
  p,sl=ring(U);w=np.r_[core,np.array([[float(x),float(y),2*math.atan(float(t))] for x,y,t in p])];f=Path(tag+'.csv');np.savetxt(f,w,fmt='%.17g',header='x,y,angle',delimiter=',',comments='');rs=[dict(square_id=str(i),**r)for i,r in enumerate(csv.DictReader(f.open()))];_,_,ss,why=metric(len(rs),rs);need(why=='ok','strict');ps={}
  for k,prec in [('default',None),('round_trip','round_trip')]:
   df=pd.read_csv(f,float_precision=prec).astype(str);df.insert(0,'square_id',list(map(str,range(len(w)))));_,_,s,why=metric(len(w),df.to_dict('records'));need(why=='ok','parser');ps[k]=s
  # Generic shift is unnecessary: verify all 12 perimeter pins hit the distinct ring squares strictly.
  t=math.sqrt(2)-.5;X=np.linspace(t,float(L)-t,4);pins=np.array([(x,y) for i,x in enumerate(X) for j,y in enumerate(X) if i in (0,3) or j in (0,3)]);d=pins[:,None]-w[None,5:,:2];dirs=np.c_[np.cos(w[5:,2]),np.sin(w[5:,2])];margin=.5-np.maximum(abs((d*dirs).sum(2)),abs((d*np.c_[-dirs[:,1],dirs[:,0]]).sum(2)));need((margin.max(0)>1e-9).all() and (margin.max(1)>1e-9).all(),'distinct credit');out.append(dict(f=f.name,n=len(w),exact=ss,routes=ps,margin_to_pins=margin.max(0).min(),corner_surpluses=sl,own_gain=str(DD(old[17])-DD(ss))))
 # Independent polygon cross section, compare formula at extremes and internal sample endpoints.
 worst=1.;err=0
 for angle in np.linspace(0,np.pi/4,193):
  c,s=np.cos(angle),np.sin(angle);poly=np.array([[x*c-y*s,(s+c)/2+x*s+y*c] for x,y in [(-.5,-.5),(.5,-.5),(.5,.5),(-.5,.5)]]);
  for y in np.linspace(.5,np.sqrt(2)-.5,35):
   xx=[x[0]+(y-x[1])*(z[0]-x[0])/(z[1]-x[1]) for x,z in zip(poly,np.roll(poly,-1,axis=0)) if min(x[1],z[1])<=y<=max(x[1],z[1]) and x[1]!=z[1]];diam=max(xx)-min(xx);worst=min(worst,diam);err=max(err,abs(chords(angle,y)-diam))
 need(worst>1-1e-12 and err<1e-12,'cross section check');t=math.sqrt(2)-.5;Lp=3+2*t+1e-5;gx=np.linspace(t,Lp-t,4);pp=np.array([(x,y) for i,x in enumerate(gx) for j,y in enumerate(gx) if i in(0,3) or j in(0,3)]);xm=(gx[1]+gx[2])/2;dm=np.min(abs(pp[:,0]-xm)+abs(pp[:,1]-np.sqrt(.5))-np.sqrt(.5));need(dm>1e-6,'near-threshold calibration');return dict(s13=old,fixtures=out,minimum_chord=worst,max_formula_error=err,threshold_one_tile={'side':Lp,'bearing':'45 degrees','diamond_center':[xm,np.sqrt(.5)],'min_L1_clearance_to_pins':dm,'scope':'shows the given needle array ceases to stab all possible outer tiles, not a 13-tile layer'},classification='analytic continuum cap on twelve near-wall tiles; both witnesses fit twelve')
if __name__=='__main__':print(json.dumps(check(Path(sys.argv[1])),indent=2))
