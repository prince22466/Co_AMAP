"""Joint full-trajectory SAT/pressure/recirculation/damper/run optimizer.
Physical reduced model from public simulator equations; reanchor to an actual
measured source. Explicit offline oracle or aggregate-score history regime.
Relaxed on/off is ONLY a proposal; round and reoptimize continuous commands,
then replay whole legal trajectory on untouched simulator.
"""
import argparse,json,sys,time,math
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import minimize
p=argparse.ArgumentParser();p.add_argument('--settings',required=True);p.add_argument('--out',required=True);p.add_argument('--deadline',type=float,required=True);a=p.parse_args()
r=Path(__file__).parent.resolve();root=r.parent
m=json.load(open(root/'delayed/meta.json'));rec=json.load(open(root/'occupancy_return/episodes/singapore7/receipt.json'));R=30;N=864;names=sorted('room_'+str(i+1)for i in range(R));ai=np.array([m['zone_action_indices'][n.upper().replace('ROOM','VAV')]['supply_air_damper_percentage_command']for n in names]);groups=[np.array([names.index(n)for n in v])for v in m['ahu_zone_assignments'].values()];ahi=np.zeros(R,int)
for j,ix in enumerate(groups):ahi[ix]=j
order=np.array([rec['room_names'].index(n)for n in names]);xa=np.load(root/'occupancy_return/episodes/singapore7/public_X.npy',mmap_mode='r');area=xa[0,order,rec['room_features'].index('area_cells')].astype(float);area=np.where(np.isfinite(area)&(area>0),area,1.);aw=np.zeros((3,R))
for j,ix in enumerate(groups):aw[j,ix]=area[ix]/area[ix].sum()
air=rec['thermal_constants']['AIR'];rho=rec['thermal_constants']['AIR_RHO_CP'];fanconst=200./(1000*.9*rho)
Z=np.load(r/'round2_phys_rom.npz');assert list(Z['names'])==[n.upper().replace('ROOM','VAV')for n in names];decay=Z['decay'];BM=Z['B'];CM=Z['C'];G=Z['G'];I=np.eye(R);nm=len(decay)
B=[json.loads(l)for l in open(root/'delayed/results/baseline.jsonl')][:N+3];obs=np.array([b['public_obs']for b in B],float);init=295+5*obs[1,m['zone_temp_indices']];CO=np.array([b['room_occ']for b in B[:N]],float)
times=pd.to_datetime([q['timestamp']for q in B[:N]],utc=True);wdata=pd.read_csv(root/'repo/Co_Kaggle/g8/competition_material/Data/smart_buildings/weather/csv/singapore.csv');tw=pd.to_datetime(wdata.Time,utc=True).astype('int64').to_numpy();temp=wdata.TempF.to_numpy();postwx=273.15+(np.interp(times.astype('int64'),tw,temp)-32)*5/9;prewx=273.15+(np.interp((times-pd.Timedelta(minutes=5)).astype('int64'),tw,temp)-32)*5/9
hh=np.array(times.hour);dd=np.array(times.dayofweek);pr=np.where((dd>=5)|(hh<6)|(hh>=19),.16,np.where(hh<12,.18,.20));ci=np.array([88.19666493,87.79190866,87.87607686,87.83054163,88.00279618,88.19648183,89.70663283,93.97947901,98.85868291,100.7853521,101.3866866,101.7795612,102.5919168,103.4403736,104.1380294,104.7359292,102.0714466,97.04226176,93.57895651,92.46355045,91.72914657,90.69209747,89.76552213,88.99950995])[hh]/1000.
w=.2*pr/(20.*pr+51.25*7.19/293.07107)+.2*ci/(20.*ci+51.25*53.12/293.07107)
qfit=np.load(r/'score_inferred_weights.npz');active=((dd<5)&(hh>=6)&(hh<19))[:,None];upper=np.where(active,297.,298.);lower=np.where(active,294.,289.)
# Matrix for aggregating room vector by AHU (no use of occupancy labels).
J=np.zeros((3,R));J[ahi,np.arange(R)]=1

def hinge(x,eps=.003):return np.where(x<=0,0,np.where(x<eps,x*x/(2*eps),x-eps/2)),np.where(x<=0,0,np.where(x<eps,x/eps,1.))
def unpack_source(source):
 sr=[json.loads(l)for l in open(r/source/'trace.jsonl')];assert len(sr)==N
 T=np.array([x['room_temp']for x in sr]);C=np.array([x['action']['continuous_action']for x in sr]);D=np.array([x['action']['discrete_action']for x in sr]);return T,C,D

def optimize(z,T0,C0,D0,init_cmd=None,fix_run=None,suffix=''):
 st=time.monotonic();P0=np.vstack([init,T0[:-1]]);rc0=np.clip((1+C0[:,[2,5,8]])/2,0,.7);pk0=np.sqrt(np.maximum(1,5*(1+C0[:,[1,4,7]])));sat0=295+10*C0[:,[0,3,6]];dam0=np.maximum(.1,(C0[:,ai]+1)/2)
 run0=D0[:,:3].astype(float);mix0=rc0*(P0@aw.T)+(1-rc0)*prewx[:,None];sup0=np.minimum(sat0,mix0);af0=air*pk0[:,ahi]*dam0*run0[:,ahi];Q0=af0*(sup0[:,ahi]-T0)
 if z['mode']=='oracle':
  weight=np.divide(CO,CO.sum(1,keepdims=True),out=np.zeros_like(CO),where=CO.sum(1,keepdims=True)>0);occupy=CO>0
 else:
  weight=qfit['weight_fit'].copy();weight=np.where(active,weight,0.);occupy=(weight*np.maximum(1,qfit['headcount'][:,None])>z.get('fraction_threshold',.02))&active
  weight=np.where(occupy,weight,0.);weight=np.divide(weight,weight.sum(1,keepdims=True),out=np.zeros_like(weight),where=weight.sum(1,keepdims=True)>0)
 soft=np.where(occupy,np.maximum(weight,1./R*.1),0.);margin=z.get('margin',.03);target=upper-margin
 relaxed=bool(z.get('relax_run',False) and fix_run is None)
 if fix_run is not None:elig=fix_run.astype(bool)
 elif relaxed:
  elig=run0.astype(bool);pad=int(z.get('run_pad',6))
  for k in range(1,pad+1):elig[k:]|=run0[:-k]>0;elig[:-k]|=run0[k:]>0
 else:elig=run0.astype(bool)
 maskd=elig[:,ahi];maskp=elig;nd=int(maskd.sum());npk=int(maskp.sum());pkmax=np.sqrt(10.)-1
 Cinit,Dinit=(C0,D0) if init_cmd is None else init_cmd
 di=np.maximum(.1,(Cinit[:,ai]+1)/2); pi=np.sqrt(np.maximum(1,5*(1+Cinit[:,[1,4,7]]))); si=295+10*Cinit[:,[0,3,6]];ri=np.clip((1+Cinit[:,[2,5,8]])/2,0,.7);ui=Dinit[:,:3].astype(float)
 # Newly eligible (previously off) is initialized with low pressure, cold SAT
 # and ventilation damper floor. Fixed-round candidates use relaxed solution.
 added=elig & (ui<=0)
 si=np.where(added,285.,si);ri=np.where(added,.7,ri);di=np.where(added[:,ahi],.1,di)
 X0=np.r_[di[maskd],(pi[maskp]-1)/pkmax,(si[maskp]-285)/20,ri[maskp]/.7]
 if relaxed:X0=np.r_[X0,ui[maskp]]
 dr=z.get('damper_trust',.25);ptr=z.get('peak_trust',.65)/pkmax;sr=z.get('sat_trust',4.)/20;rr=z.get('rc_trust',.7)/.7
 trust=np.r_[np.full(nd,dr),np.full(npk,ptr),np.full(npk,sr),np.full(npk,rr)]
 if relaxed:trust=np.r_[trust,np.ones(npk)]
 lo=np.maximum(np.r_[np.full(nd,.1),np.zeros(len(X0)-nd)],X0-trust);hi=np.minimum(1.,X0+trust)
 # Matched ablations: freeze actuator families and explicitly test replacing
 # shared AHU changes by target room damper changes, not merely score weights.
 if z.get('freeze_damper'):lo[:nd]=hi[:nd]=X0[:nd]
 for fld,sl in [('freeze_pressure',slice(nd,nd+npk)),('freeze_sat',slice(nd+npk,nd+2*npk)),('freeze_recirc',slice(nd+2*npk,nd+3*npk))]:
  if z.get(fld):lo[sl]=hi[sl]=X0[sl]
 if z.get('minimum_pressure'):lo[nd:nd+npk]=hi[nd:nd+npk]=0.;X0[nd:nd+npk]=0.
 # In sparsely occupied AHU groups force supply warmer/cooler than the source,
 # leaving individual damper commands free to match comfort. This probes
 # nonlinear service-equivalent geometry beyond local gradient neighborhoods.
 if 'sat_shift' in z:
  low_pop=(occupy.astype(int)@J.T<=z.get('max_occupied_rooms',10))&elig
  sh=float(z['sat_shift'])/20.;sv=X0[nd+npk:nd+2*npk].copy();sm=low_pop[maskp]
  if sh>0:lo[nd+npk:nd+2*npk]=np.where(sm,np.minimum(1.,sv+sh),lo[nd+npk:nd+2*npk])
  elif sh<0:hi[nd+npk:nd+2*npk]=np.where(sm,np.maximum(0.,sv+sh),hi[nd+npk:nd+2*npk])
  sl=slice(nd+npk,nd+2*npk);lo[sl]=np.minimum(lo[sl],hi[sl]);X0[sl]=np.clip(X0[sl],lo[sl],hi[sl])

 # Source schedule fixed unless explicitly relaxed/rounded. Full legal minima.
 def unpack(x):
  ds=di.copy();pk=pi.copy();sa=si.copy();rc=ri.copy();u=elig.astype(float)
  ds[maskd]=x[:nd];pk[maskp]=1+pkmax*x[nd:nd+npk];sa[maskp]=285+20*x[nd+npk:nd+2*npk];rc[maskp]=.7*x[nd+2*npk:nd+3*npk]
  if relaxed:u[maskp]=x[nd+3*npk:]
  return ds,pk,sa,rc,u
 term=z.get('terminal',.002);pen=z.get('binary_penalty',0.) if relaxed else 0.;horizon=int(z.get('term_horizon',12));decay_h=decay**horizon;term_limit=z.get('term_limit',.02);rob=z.get('hedge',.1)
 def forward(x,gradient=True):
  ds,pk,sa,rc,u=unpack(x);af=air*ds*pk[:,ahi]*u[:,ahi]
  Ts=np.zeros((N,R));mix=np.zeros((N,3));mix_meter=np.zeros((N,3));sp=np.zeros((N,3));latent=np.zeros(nm);objective=0.;meter=0.;comfort=0.
  for t in range(N):
   previous=P0[0] if t==0 else Ts[t-1];mix[t]=rc[t]*(aw@previous)+(1-rc[t])*prewx[t];sp[t]=np.minimum(sa[t],mix[t]);latent=decay*latent
   F=T0[t]+CM@latent-G@Q0[t];temp=np.linalg.solve(I+G*af[t][None,:],F+G@(af[t]*sp[t,ahi]));Ts[t]=temp
   q=af[t]*(sp[t,ahi]-temp);latent+=BM@(q-Q0[t]);mix_meter[t]=rc[t]*(aw@temp)+(1-rc[t])*postwx[t]
   energy=w[t]/12*np.dot(af[t],np.maximum(0,mix_meter[t,ahi]-sa[t,ahi])/3.5+fanconst*pk[t,ahi]**2*(2-rc[t,ahi]));hot,hg=hinge(temp-upper[t]);cold,cg=hinge(lower[t]-temp);dev=hot+cold;dis=np.sum(weight[t]*np.where(dev<=5,dev/5.,1+(dev-5.)**2/25))*.6
   robust=np.sum(soft[t]*hinge(temp-target[t])[0])*.12*rob;safety=np.sum(hinge(temp-305)[0]+hinge(289-temp)[0])*.01
   meter+=energy;comfort+=dis;objective+=energy+dis+robust+safety+pen*np.sum(u[t]*(1-u[t]))
  # Penalize retained warm thermal energy, not just last room reading.
  term_v=CM@(decay_h*latent);objective+=term*np.sum(hinge(term_v-term_limit)[0]);
  if not gradient:return objective,Ts,meter,comfort,ds,pk,sa,rc,u,term_v
  dstate=term*decay_h*(CM.T@hinge(term_v-term_limit)[1]);dprev=np.zeros(R);da=np.zeros((N,R));dp=np.zeros((N,3));dsat=np.zeros((N,3));drc=np.zeros((N,3));du=np.zeros((N,3))
  for t in range(N-1,-1,-1):
   temp=Ts[t];A0=af[t];sup=sp[t,ahi];mx=mix_meter[t,ahi];P=pk[t,ahi];rr=rc[t,ahi];sa0=sa[t,ahi];positive=mx>sa0
   lq=BM.T@dstate;lstate=decay*dstate
   hot,hg=hinge(temp-upper[t]);cold,cg=hinge(lower[t]-temp);dev=hot+cold
   lT=dprev+.6*weight[t]*np.where(dev<=5,.2,2*(dev-5)/25)*(hg-cg);lT+=.12*soft[t]*rob*hinge(temp-target[t])[1];lT+=.01*(hinge(temp-305)[1]-hinge(289-temp)[1]);
   dm=J@(w[t]/12.*A0*positive/3.5);lT+=aw.T@(dm*rc[t]);lT-=lq*A0
   la=lq*(sup-temp)+w[t]/12.*(np.maximum(0,mx-sa0)/3.5+fanconst*P**2*(2-rr));lS=lq*A0
   v=np.linalg.solve((I+G*A0[None,:]).T,lT);qadj=G.T@v;la+=qadj*(sup-temp);lS+=qadj*A0;lstate+=decay*(CM.T@v);dstate=lstate
   ls=J@lS;cold_air=sa[t]<mix[t];dsat[t]=np.where(cold_air,ls,0.)-dm;lp=np.where(cold_air,0.,ls);previous=P0[0] if t==0 else Ts[t-1];drc[t]=lp*(aw@previous-prewx[t])+dm*(aw@temp-postwx[t])-J@(w[t]/12.*A0*fanconst*P**2)
   dprev=aw.T@(lp*rc[t]);da[t]=la*air*P*u[t,ahi];dp[t]=J@(la*air*ds[t]*u[t,ahi]+w[t]/12.*A0*2*fanconst*P*(2-rr));du[t]=J@(la*air*ds[t]*P)+pen*(1-2*u[t])
  grad=np.r_[da[maskd],dp[maskp]*pkmax,dsat[maskp]*20.,drc[maskp]*.7]
  if relaxed:grad=np.r_[grad,du[maskp]]
  return objective,grad
 last=[0];best=[X0.copy(),np.inf]
 def fg(x):
  if time.time()>a.deadline-120:raise TimeoutError()
  f,g=forward(x);last[0]+=1
  if f<best[1]:best[:]=[x.copy(),f]
  return f,g
 f0,t0,e0,c0,*_=forward(X0,False);print('START',z['id']+suffix,'mode',z['mode'],'relaxed',relaxed,'source objective',f0/N,'source meter',e0/N,'anchor error',float(np.max(abs(t0-T0))),flush=True)
 if z.get('check_grad',False) and not suffix:
  v,g=forward(X0);rnd=np.random.default_rng(42)
  for k in rnd.choice(len(X0),8,replace=False):
   xx=X0.copy();xx[k]+=1e-6;vv,*_=forward(xx,False);print('gradient check',int(k),float(g[k]),float((vv-v)/1e-6),flush=True)
 try:
  result=minimize(fg,X0,jac=True,bounds=list(zip(lo,hi)),method='L-BFGS-B',options={'maxiter':z.get('iterations',150)if not suffix else z.get('refine_iterations',100),'ftol':1e-10,'gtol':1e-7,'maxls':20,'maxcor':10})
  choose=result.x if result.fun<=best[1] else best[0]
 except TimeoutError:choose=best[0]
 val,ts,energy,comfort,ds,pk,sa,rc,u,term_v=forward(choose,False)
 cmd=C0.copy();cmd[:,ai]=np.where(maskd,2*ds-1,C0[:,ai]);cmd[:,[0,3,6]]=(sa-295)/10;cmd[:,[1,4,7]]=np.where(maskp,pk**2/5.-1,C0[:,[1,4,7]]);cmd[:,[2,5,8]]=2*rc-1;cmd=np.clip(cmd,-1,1).astype(np.float32)
 d0=D0.copy();d0[:,:3]=np.rint(u).astype(int);rec0=dict(id=z['id']+suffix,source=z['source'],objective_initial=f0/N,objective_final=val/N,proxy_energy=energy/N,proxy_discomfort=comfort/N,source_anchor_max_error_K=float(np.max(abs(t0-T0))),terminal_mean_delta_K=float(np.mean(term_v)),max_terminal_delta_K=float(np.max(term_v)),evaluations=last[0],seconds=time.monotonic()-st,relaxed=relaxed,mean_on_probability=float(u.sum()/max(1,elig.sum())),fractional_count=int(np.sum((u>.001)&(u<.999))),settings=z);print(json.dumps(rec0),flush=True)
 return cmd,d0,u,ts,rec0
settings=json.load(open(a.settings));pars=[];receipts=[]
for z in settings:
 if time.time()>a.deadline-200:break
 T0,C0,D0=unpack_source(z['source']);fixed=np.array(z['run_schedule'],int) if 'run_schedule' in z else None;cmd,d0,u,ts,rec0=optimize(z,T0,C0,D0,fix_run=fixed);receipts.append(rec0)
 def append(id,cmd,d0,ts):
  pars.append(dict(id=id,mode='raw_plan',plan_mode=z['mode'],raw_c=cmd.tolist(),raw_d=d0.tolist(),settings=z,target=np.round(ts,5).tolist()));Path(a.out).write_text(json.dumps(pars));Path(a.out+'.receipt.json').write_text(json.dumps(receipts,indent=2))
 if not z.get('relax_run',False):append(z['id'],cmd,d0,ts)
 else:
  # Round continuous duty using a few physically distinct schedules. Error
  # diffusion preserves cumulative on time independently per air handler.
  for how in z.get('rounds',['th0.5','diffusion']):
   if how.startswith('th'):run=(u>=float(how[2:])).astype(int)
   else:
    run=np.zeros_like(u,int)
    for g in range(3):
     acc=0.
     for t in range(N):
      acc+=u[t,g];run[t,g]=int(acc>=.5);acc-=run[t,g]
   di=D0.copy();di[:,:3]=run;new=cmd.copy()
   # Replay rounded trajectory even before refinements; rounding cannot be
   # considered a valid score until simulator replay. Refine fixed schedule.
   cmd2,d2,uu,ts2,re=optimize(z,T0,C0,D0,init_cmd=(new,di),fix_run=run,suffix='_'+how);receipts.append(re);append(z['id']+'_'+how,cmd2,d2,ts2)
