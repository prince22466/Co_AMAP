"""Adjoint-based full 72-hour joint trajectory optimization on fitted
nonnegative thermal impulse system. Source trajectory is re-anchored to actual
measurements, so its physical path is reproduced exactly in the surrogate.
Legal common AHU run schedule held fixed; continuous SAT/pressure/dampers
optimized simultaneously, using actual reward normalizers. Independent full
simulator replay required. Offline same-case research, not a live controller."""
import argparse,json,sys,time,math
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
p=argparse.ArgumentParser();p.add_argument('--settings',required=True);p.add_argument('--out',required=True);p.add_argument('--deadline',type=float,required=True);a=p.parse_args()
r=Path(__file__).parent.resolve();root=r.parent
m=json.load(open(root/'delayed/meta.json'));rec=json.load(open(root/'occupancy_return/episodes/singapore7/receipt.json'))
R=30;N=864;names=sorted('room_'+str(i+1)for i in range(R));ai=np.array([m['zone_action_indices'][n.upper().replace('ROOM','VAV')]['supply_air_damper_percentage_command']for n in names])
groups=[np.array([names.index(n)for n in v])for v in m['ahu_zone_assignments'].values()];ahi=np.zeros(R,int)
for j,ix in enumerate(groups):ahi[ix]=j
order=np.array([rec['room_names'].index(n)for n in names]);xa=np.load(root/'occupancy_return/episodes/singapore7/public_X.npy',mmap_mode='r')
area=xa[0,order,rec['room_features'].index('area_cells')].astype(float);area=np.where(np.isfinite(area)&(area>0),area,1.)
aw=np.zeros((3,R))
for j,ix in enumerate(groups):aw[j,ix]=area[ix]/area[ix].sum()
air=rec['thermal_constants']['AIR'];rho=rec['thermal_constants']['AIR_RHO_CP'];fanconst=200./(1000*.9*rho)
Z=np.load(r/'impulse_fit.npz');G=Z['G'];HH=Z['H'];taus=Z['taus'];L=len(taus);I=np.eye(R);decay=1-1/taus[:,None]
B=[json.loads(l)for l in open(root/'delayed/results/baseline.jsonl')][:N+3]
obs=np.array([b['public_obs']for b in B],float)
weather=obs[:N,[184,199,214]];weather=np.where(weather>200,weather,295+10*weather)
CO=np.array([b['room_occ']for b in B[:N]],float)
from datetime import datetime,timedelta
scored=[datetime.fromisoformat(x['timestamp']) for x in B[:N]]
hh=np.array([v.hour for v in scored]);dd=np.array([v.weekday()for v in scored])
pr=np.where((dd>=5)|(hh<6)|(hh>=19),.16,np.where(hh<12,.18,.20))
ci=np.array([88.19666493,87.79190866,87.87607686,87.83054163,88.00279618,88.19648183,89.70663283,93.97947901,98.85868291,100.7853521,101.3866866,101.7795612,102.5919168,103.4403736,104.1380294,104.7359292,102.0714466,97.04226176,93.57895651,92.46355045,91.72914657,90.69209747,89.76552213,88.99950995])[hh]/1000.
w=.2*pr/(20.*pr+51.25*7.19/293.07107)+.2*ci/(20.*ci+51.25*53.12/293.07107)
qfit=np.load(r/'score_inferred_weights.npz')
def sumgrp(v):return np.array([v[ix].sum()for ix in groups])
def hinge(x,eps=.005):
 # Smooth linear positive part near zero, exact elsewhere.
 # Output derivative, neither underflow nor exponential overflow.
 return np.where(x<=0,0,np.where(x<eps,x*x/(2*eps),x-eps/2)),np.where(x<=0,0,np.where(x<eps,x/eps,1.))
settings=json.load(open(a.settings));pars=[];receipts=[]
for z in settings:
 if time.time()>a.deadline-150:break
 source=(r/z['source']).resolve();assert source.is_relative_to(r)
 source_r=[json.loads(l)for l in open(source/'trace.jsonl')];assert len(source_r)==N
 T0=np.array([x['room_temp']for x in source_r]);C0=np.array([x['action']['continuous_action']for x in source_r]);D0=np.array([x['action']['discrete_action']for x in source_r]);P0=np.vstack([295+5*obs[1,m['zone_temp_indices']],T0[:-1]])
 rc=np.clip((1+C0[:,[2,5,8]])/2,0,.7);pk0=np.sqrt(np.maximum(1,5*(1+C0[:,[1,4,7]])));sat0=295+10*C0[:,[0,3,6]];dam0=np.maximum(.1,(C0[:,ai]+1)/2)
 run=D0[:,:3].astype(float);dam0=np.where(run[:,ahi]>0,dam0,0.)
 mixed=rc*(P0@aw.T)+(1-rc)*weather;sup0=np.minimum(sat0,mixed)
 af0=air*pk0[:,ahi]*dam0*run[:,ahi];Q0=af0*(sup0[:,ahi]-T0)
 source_run=run.copy()
 if z['mode']=='oracle':
  weight=np.divide(CO,CO.sum(1,keepdims=True),out=np.zeros_like(CO),where=CO.sum(1,keepdims=True)>0)
  occupy=CO>0
 else:
  active=np.array([v.weekday()<5 and 6<=v.hour<19 for v in scored])[:,None]
  certified=(qfit['upper_fraction']*np.maximum(1,qfit['headcount'][:,None])<.1)&qfit['supported']
  weight=qfit['weight_fit'].copy();weight=np.where(active,weight,0.)
  occupy=(weight*np.maximum(1,qfit['headcount'][:,None])>z.get('fraction_threshold',.03))&active
  weight=np.where(occupy,weight,0.)
  weight=np.divide(weight,weight.sum(1,keepdims=True),out=np.zeros_like(weight),where=weight.sum(1,keepdims=True)>0)
 # Deliberately test alternative coherent AHU duty schedules on the
 # source-anchored model, then optimize ALL remaining continuous actions
 # jointly. Only turns off selected legal complete AHU run commands.
 if z.get('duty_period',0)>0:
  period=int(z['duty_period']);changed=0
  for j,ix in enumerate(groups):
   for t in range(1,N-1):
    if not (source_run[t,j] and source_run[t-1,j] and source_run[t+1,j]):continue
    if not(z.get('duty_start',7)<=hh[t]<z.get('duty_end',19)):continue
    if hh[t]<7 or dd[t]>=5:continue
    if (t+j)%period!=0 or run[t-1,j]==0:continue
    if np.max(dam0[t,ix])>z.get('max_damper',.5):continue
    if np.mean(dam0[t,ix]<.125)<z.get('min_fraction',.4):continue
    if np.sum(occupy[t,ix])>z.get('max_active',6):continue
    run[t,j]=0.;changed+=1
  D0[:,:3]=run.astype(int)
  print('DUTY switched off',changed,z['id'],flush=True)
 # Flatten only variables where planned operation is ON. Legal shared
 # pressure floor and min room damper are preserved.
 maskd=run[:,ahi]>0;maskp=run>0;nd=int(maskd.sum());npk=int(maskp.sum())
 # x consists of scaled damper, pressure peak, SAT. Use physical trust region
 # to compensate for imperfect learned long-horizon thermal dynamics.
 X0=np.r_[dam0[maskd],(pk0[maskp]-1)/(np.sqrt(10.)-1),(sat0[maskp]-285)/20]
 dr=z.get('damper_trust',.15);ptr=z.get('peak_trust',.4)/(np.sqrt(10.)-1);sr=z.get('sat_trust',3.)/20
 trust=np.r_[np.full(nd,dr),np.full(npk,ptr),np.full(npk,sr)]
 lo=np.maximum(np.r_[np.full(nd,.1),np.zeros(2*npk)],X0-trust);hi=np.minimum(1.,X0+trust)
 # Use margin only on near-occupied predicted temps; preserve lower bound.
 margin=z.get('margin',.045);soft_weight=np.where(occupy,np.maximum(weight,1./R*.1),0.)
 target=np.where(occupy,297.-margin,303.)
 last=[0];started=time.monotonic();lastval=[None];best=[None,np.inf]
 def unpack(x):
  ds=dam0.copy();pk=pk0.copy();sa=sat0.copy()
  ds[maskd]=x[:nd];pk[maskp]=1+(np.sqrt(10.)-1)*x[nd:nd+npk];sa[maskp]=285+20*x[nd+npk:]
  return ds,pk,sa
 def forward(x,gradient=True):
  ds,pk,sa=unpack(x);af=air*ds*pk[:,ahi]*run[:,ahi]
  Ts=np.zeros((N,R));mix=np.zeros((N,3));sp=np.zeros((N,3));E=np.zeros((L,R));eh=np.zeros((N,L,R));qs=np.zeros((N,R))
  objective=0.;meter=0.;comfort=0.
  for t in range(N):
   previous=P0[0] if t==0 else Ts[t-1]
   mix[t]=rc[t]*(aw@previous)+(1-rc[t])*weather[t];sp[t]=np.minimum(sa[t],mix[t])
   eh[t]=E
   F=T0[t]+np.einsum('rks,ks->r',HH,E)-G@Q0[t]
   temp=np.linalg.solve(I+G*af[t][None,:],F+G@(af[t]*sp[t,ahi]));Ts[t]=temp
   q=af[t]*(sp[t,ahi]-temp);qs[t]=q;E=decay*E+(q-Q0[t])/taus[:,None]
   energy=w[t]/12*np.dot(af[t],(np.maximum(0,mix[t,ahi]-sp[t,ahi])/3.5)+fanconst*pk[t,ahi]**2*(2-rc[t,ahi]))
   hot,hg=hinge(temp-297);cold,cg=hinge(294-temp)
   dev=hot+cold;dis=np.sum(weight[t]*np.where(dev<=5,dev/5.,1+(dev-5.)**2/25))*.6
   h0,_=hinge(temp-target[t]);robust=np.sum(soft_weight[t]*h0)*.12*z.get('hedge',.4)
   safety=np.sum(hinge(temp-305)[0]+hinge(289-temp)[0])*.01
   meter+=energy;comfort+=dis;objective+=energy+dis+robust+safety
  # Constrain terminal thermal state; do not exploit truncation.
  terminal=z.get('terminal',.002)*np.sum(hinge(Ts[-1]-np.maximum(297.,T0[-1]+.01))[0])
  objective+=terminal
  if not gradient:return objective,Ts,meter,comfort,ds,pk,sa
  dE=np.zeros((L,R));dprev=z.get('terminal',.002)*hinge(Ts[-1]-np.maximum(297.,T0[-1]+.01))[1]
  da=np.zeros((N,R));dp=np.zeros((N,3));dsat=np.zeros((N,3))
  for t in range(N-1,-1,-1):
   temp=Ts[t];A0=af[t];sup=sp[t,ahi];mx=mix[t,ahi];P=pk[t,ahi];rr=rc[t,ahi]
   lq=(dE/taus[:,None]).sum(0);lE=decay*dE
   hot,hg=hinge(temp-297);cold,cg=hinge(294-temp);dev=hot+cold
   lT=dprev+.6*weight[t]*np.where(dev<=5,.2,2*(dev-5)/25)*(hg-cg)
   lT+=.12*soft_weight[t]*z.get('hedge',.4)*hinge(temp-target[t])[1]
   lT+=.01*(hinge(temp-305)[1]-hinge(289-temp)[1])
   # Direct power state and cost partials.
   la=lq*(sup-temp)+w[t]/12.*(np.maximum(0,mx-sup)/3.5+fanconst*P**2*(2-rr))
   lS=lq*A0-w[t]/12.*A0*(mx>sup)/3.5
   lM=sumgrp(w[t]/12.*A0*(mx>sup)/3.5)
   lT-=lq*A0
   v=np.linalg.solve((I+G*A0[None,:]).T,lT)
   qadj=G.T@v
   la+=qadj*(sup-temp);lS+=qadj*A0
   lE+=np.einsum('r,rks->ks',v,HH);dE=lE
   ls=sumgrp(lS)
   cold_air=sa[t]<mix[t]
   dsat[t]=np.where(cold_air,ls,0.)
   lM+=np.where(cold_air,0.,ls)
   dprev=aw.T@(lM*rc[t])
   da[t]=la*air*P*run[t,ahi]
   dp[t]=sumgrp(la*air*ds[t]*run[t,ahi]+w[t]/12.*A0*2*fanconst*P*(2-rr))
  grad=np.r_[da[maskd],dp[maskp]*(np.sqrt(10.)-1),dsat[maskp]*20.]
  return objective,grad
 def fg(x):
  if time.time()>a.deadline-120:raise TimeoutError()
  f,g=forward(x);last[0]+=1
  if f<best[1]:best[:]=[x.copy(),f]
  return f,g
 f0,t0,e0,c0,*_=forward(X0,False)
 print('START',z['id'],'source',source.name,'proxy',f0/N,'source predicted max err',float(np.max(abs(t0-T0))),flush=True)
 # Verify a handful of analytic gradient components against finite differences.
 if z.get('check_grad',False):
  val,g=forward(X0);rnd=np.random.default_rng(42)
  for k in rnd.choice(len(X0),5,replace=False):
   step=1e-5;xx=X0.copy();xx[k]+=step;v2,*_=forward(xx,False)
   print('gradient',int(k),float(g[k]),(v2-val)/step,flush=True)
 try:
  result=minimize(fg,X0,jac=True,bounds=list(zip(lo,hi)),method='L-BFGS-B',options={'maxiter':z.get('iterations',80),'ftol':1e-9,'gtol':1e-6,'maxls':20,'maxcor':8})
  choose=result.x if result.fun<=best[1] else best[0]
 except TimeoutError:
  choose=best[0] if best[0] is not None else X0
 if choose is None:continue
 val,ts,energy,comfort,ds,pk,sa=forward(choose,False)
 # Build exact legal actuator sequence (all binary commands from source).
 cmd=C0.copy();cmd[:,ai]=np.where(maskd,2*ds-1,C0[:,ai]);cmd[:,[0,3,6]]=(sa-295)/10;cmd[:,[1,4,7]]=np.where(maskp,pk**2/5.-1,C0[:,[1,4,7]])
 for j,ix in enumerate(groups):
  off=run[:,j]==0
  cmd[np.ix_(off,np.r_[np.arange(3*j,3*j+3),ai[ix],ai[ix]+1])]=np.tile(np.r_[1.,-1.,1.,np.full(2*len(ix),-1.)],(int(off.sum()),1))
 cmd=np.clip(cmd,-1,1).astype(np.float32)
 para=dict(id=z['id'],mode='raw_plan',plan_mode=z['mode'],raw_c=cmd.tolist(),raw_d=D0.astype(int).tolist(),settings=z,target=np.round(ts,5).tolist())
 pars.append(para)
 if z.get('feedback',True):
  para=dict(id=z['id']+'_feedback',mode='trajectory',plan_mode=z['mode'],target=np.round(ts,5).tolist(),use_fit=True,impulse=False,shared_plan=np.concatenate([cmd[:,:9].reshape(N,3,3),D0[:,:3,None]],axis=2).tolist(),settings=z)
  pars.append(para)
 receipt=dict(id=z['id'],source=z['source'],proxy_initial=f0/N,proxy_final=val/N,proxy_energy=energy/N,proxy_discomfort=comfort/N,source_anchor_max_error_K=float(np.max(abs(t0-T0))),evaluations=last[0],seconds=time.monotonic()-started,settings=z)
 print(json.dumps(receipt),flush=True);receipts.append(receipt);Path(a.out).write_text(json.dumps(pars));Path(a.out+'.receipt.json').write_text(json.dumps(receipts,indent=2))
