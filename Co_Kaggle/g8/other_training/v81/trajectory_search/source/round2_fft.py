"""Direct heat-service coordinate optimization using physical thermal transfer.
Exact reduced linear thermal convolution and its adjoint in Fourier space.
Optimize each room's sensible q together with shared SAT/pressure/recirc;
constrain q to physical airflow bounds, and comfortable occupied temperatures.
All proposed commands are decoded into legal normalized vectors and replayed.
"""
import argparse,json,time,sys
from pathlib import Path
import numpy as np,pandas as pd
from scipy.fft import rfft,irfft,next_fast_len
from scipy.optimize import minimize
p=argparse.ArgumentParser();p.add_argument('--settings',required=True);p.add_argument('--out',required=True);p.add_argument('--deadline',type=float,required=True);p.add_argument('--steps',type=int,default=864);a=p.parse_args();r=Path(__file__).parent.resolve();root=r.parent
m=json.load(open(root/'delayed/meta.json'));rec=json.load(open(root/'occupancy_return/episodes/singapore7/receipt.json'));R=30;N=a.steps;names=sorted('room_'+str(i+1)for i in range(R));ai=np.array([m['zone_action_indices'][n.upper().replace('ROOM','VAV')]['supply_air_damper_percentage_command']for n in names]);groups=[np.array([names.index(n)for n in v])for v in m['ahu_zone_assignments'].values()];ahi=np.zeros(R,int)
for j,ix in enumerate(groups):ahi[ix]=j
order=np.array([rec['room_names'].index(n)for n in names]);xa=np.load(root/'occupancy_return/episodes/singapore7/public_X.npy',mmap_mode='r');area=xa[0,order,rec['room_features'].index('area_cells')].astype(float);area=np.where(np.isfinite(area)&(area>0),area,1.);aw=np.zeros((3,R));J=np.zeros((3,R));J[ahi,np.arange(R)]=1
for j,ix in enumerate(groups):aw[j,ix]=area[ix]/area[ix].sum()
air=rec['thermal_constants']['AIR'];rho=rec['thermal_constants']['AIR_RHO_CP'];fanconst=200./(1000*.9*rho)
Z=np.load(r/'round2_phys_rom.npz');A=Z['decay'];BM=Z['B'];CM=Z['C'];Horizon=36;L=N+Horizon;F=next_fast_len(N+L);H=np.empty((L,R,R));B0=BM.copy()
for t in range(L):H[t]=CM@B0;B0=A[:,None]*B0
Hf=rfft(H,n=F,axis=0);HfT=np.ascontiguousarray(np.swapaxes(Hf.conj(),1,2));del H
# Exact causal convolution and transpose. End state tail available by padding.
def conv(q):return irfft(np.einsum('fij,fj->fi',Hf,rfft(q,n=F,axis=0)),n=F,axis=0)[:L]
def adj(t):return irfft(np.einsum('fij,fj->fi',HfT,rfft(t,n=F,axis=0)),n=F,axis=0)[:N]
x0=np.random.default_rng(42).standard_normal((N,R));y0=np.random.default_rng(43).standard_normal((L,R));assert abs(np.vdot(conv(x0),y0)-np.vdot(x0,adj(y0)))<1e-8
B=[json.loads(l)for l in open(root/'delayed/results/baseline.jsonl')][:N+3];obs=np.array([b['public_obs']for b in B],float);init=295+5*obs[1,m['zone_temp_indices']];CO=np.array([b['room_occ']for b in B[:N]],float)
times=pd.to_datetime([q['timestamp']for q in B[:N]],utc=True);wdata=pd.read_csv(root/'repo/Co_Kaggle/g8/competition_material/Data/smart_buildings/weather/csv/singapore.csv');tw=pd.to_datetime(wdata.Time,utc=True).astype('int64').to_numpy();temp=wdata.TempF.to_numpy();postwx=273.15+(np.interp(times.astype('int64'),tw,temp)-32)*5/9;prewx=273.15+(np.interp((times-pd.Timedelta(minutes=5)).astype('int64'),tw,temp)-32)*5/9
hh=np.array(times.hour);dd=np.array(times.dayofweek);pr=np.where((dd>=5)|(hh<6)|(hh>=19),.16,np.where(hh<12,.18,.20));ci=np.array([88.19666493,87.79190866,87.87607686,87.83054163,88.00279618,88.19648183,89.70663283,93.97947901,98.85868291,100.7853521,101.3866866,101.7795612,102.5919168,103.4403736,104.1380294,104.7359292,102.0714466,97.04226176,93.57895651,92.46355045,91.72914657,90.69209747,89.76552213,88.99950995])[hh]/1000.;w=.2*pr/(20.*pr+51.25*7.19/293.07107)+.2*ci/(20.*ci+51.25*53.12/293.07107)
qfit=np.load(r/'score_inferred_weights.npz');active=((dd<5)&(hh>=6)&(hh<19))[:,None];upper=np.where(active,297.,298.);lower=np.where(active,294.,289.)

def hinge(x,eps=.003):return np.where(x<=0,0,np.where(x<eps,x*x/(2*eps),x-eps/2)),np.where(x<=0,0,np.where(x<eps,x/eps,1.))
def unpack_source(source):
 sr=[json.loads(l)for l in open(r/source/'trace.jsonl')];assert len(sr)==N;T=np.array([x['room_temp']for x in sr]);C=np.array([x['action']['continuous_action']for x in sr]);D=np.array([x['action']['discrete_action']for x in sr]);return T,C,D
settings=json.load(open(a.settings));pars=[];receipts=[]
for z in settings:
 if time.time()>a.deadline-180:break
 wfull=w.copy(); cost_weight=np.ones(N);cost_weight[864:]=z.get('tail_weight',1.);w=wfull*cost_weight
 start=time.monotonic();T0,C0,D0=unpack_source(z['source']);P0=np.vstack([init,T0[:-1]]);rc0=np.clip((1+C0[:,[2,5,8]])/2,0,.7);pk0=np.sqrt(np.maximum(1,5*(1+C0[:,[1,4,7]])));sat0=295+10*C0[:,[0,3,6]];dam0=np.maximum(.1,(C0[:,ai]+1)/2)
 run0=D0[:,:3].astype(float);mix0=rc0*(P0@aw.T)+(1-rc0)*prewx[:,None];sup0=np.minimum(sat0,mix0);af0=air*pk0[:,ahi]*dam0*run0[:,ahi];Q0=af0*(sup0[:,ahi]-T0)
 if z['mode']=='oracle':
  weight=np.divide(CO,CO.sum(1,keepdims=True),out=np.zeros_like(CO),where=CO.sum(1,keepdims=True)>0);occupy=CO>0
 else:
  weight=qfit['weight_fit'].copy();weight=np.where(active,weight,0.);occupy=(weight*np.maximum(1,qfit['headcount'][:,None])>z.get('fraction_threshold',.02))&active;weight=np.where(occupy,weight,0.);weight=np.divide(weight,weight.sum(1,keepdims=True),out=np.zeros_like(weight),where=weight.sum(1,keepdims=True)>0)
 margin=z.get('margin',.01);relaxed=z.get('relax_run',False);run=run0.copy()if 'run_schedule' not in z else np.array(z['run_schedule'],float)
 elig=run.astype(bool)
 if relaxed:
  for k in range(1,z.get('run_pad',5)+1):elig[k:]|=run0[:-k]>0;elig[:-k]|=run0[k:]>0
 maskd=elig[:,ahi];maskp=elig;nd=int(maskd.sum());npk=int(maskp.sum());pkmax=np.sqrt(10.)-1;scale=z.get('q_scale',5.);d0=Q0.copy();q_init=np.where(maskd,Q0,0.);pi=pk0.copy();si=np.where(elig&~(run0>0),285.,sat0);ri=np.where(elig&~(run0>0),.7,rc0)
 u_init=run.copy()
 if z.get('init_relaxed'):
  zz=np.load(r/z['init_relaxed']);assert zz['u'].shape==(N,3);q_init=np.where(maskd,zz['q'],0.);pi=zz['pk'].copy();si=zz['sa'].copy();ri=zz['rc'].copy();u_init=np.clip(zz['u'],0.,1.);u_init=np.where(elig,u_init,0.)
 if z.get('restart') is not None:
  rng=np.random.default_rng(int(z['restart']));amp=z.get('restart_sat_amp',3.);period=int(z.get('restart_period',12));knots=rng.uniform(-amp,amp,size=(int(np.ceil(N/period))+1,3));pert=np.column_stack([np.interp(np.arange(N),np.arange(len(knots))*period,knots[:,g])for g in range(3)]);si=np.clip(si+pert,285,305);pi=np.clip(pi+rng.uniform(-.3,.3,(1,3)),1,np.sqrt(10));ri=np.clip(ri+rng.uniform(-.1,.1,(1,3)),0,.7)
 if 'init_sat' in z:si=np.where(elig,float(z['init_sat']),si)
 if 'init_pressure' in z:pi=np.where(elig,np.sqrt(float(z['init_pressure'])/200.),pi)
 if 'init_rc' in z:ri=np.where(elig,float(z['init_rc']),ri)
 if z.get('initial_q_perturb',0)>0:
  rng=np.random.default_rng(int(z.get('restart',0))+914);q_init+=np.where(maskd,rng.normal(0,z['initial_q_perturb'],q_init.shape),0.)

 X0=np.r_[q_init[maskd]/scale,(pi[maskp]-1)/pkmax,(si[maskp]-285)/20,ri[maskp]/.7]
 if relaxed:X0=np.r_[X0,u_init[maskp]]
 # Wide trust permits fundamentally different flow and temperature combinations.
 trust=np.r_[np.full(nd,z.get('q_trust',12.)/scale),np.full(npk,z.get('p_trust',2.2)/pkmax),np.full(npk,z.get('sat_trust',15.)/20),np.full(npk,z.get('rc_trust',.7)/.7)]
 if relaxed:trust=np.r_[trust,np.ones(npk)]
 lo=np.maximum(np.r_[np.full(nd,-40./scale),np.zeros(len(X0)-nd)],X0-trust);hi=np.minimum(np.r_[np.full(nd,20./scale),np.ones(len(X0)-nd)],X0+trust)
 for fld,sl in [('freeze_pressure',slice(nd,nd+npk)),('freeze_sat',slice(nd+npk,nd+2*npk)),('freeze_recirc',slice(nd+2*npk,nd+3*npk))]:
  if z.get(fld):lo[sl]=hi[sl]=X0[sl]
 if relaxed and z.get('fixed_run_values'):
  fix=np.load(r/z['fixed_run_values']);fix=fix['fix'] if isinstance(fix,np.lib.npyio.NpzFile)else fix;assert fix.shape==(N,3)
  sl=slice(nd+3*npk,None);fv=fix[maskp];pos=fv>=0;lv=lo[sl];hv=hi[sl];xv=X0[sl];lv[pos]=fv[pos];hv[pos]=fv[pos];xv[pos]=fv[pos];lo[sl]=lv;hi[sl]=hv;X0[sl]=xv
  off=(fix[:,ahi]==0)&maskd;ix0=off[maskd];lo[:nd][ix0]=0.;hi[:nd][ix0]=0.;X0[:nd][ix0]=0.
 if z.get('freeze_prefix',0)>0:
  k=int(z['freeze_prefix']);assert not relaxed and not z.get('eliminate_pressure');fd=np.broadcast_to(np.arange(N)[:,None]<k,(N,R))[maskd];fp=np.broadcast_to(np.arange(N)[:,None]<k,(N,3))[maskp];sel=np.r_[fd,fp,fp,fp];lo[sel]=hi[sel]=X0[sel]
 if z.get('minimum_pressure') or z.get('eliminate_pressure'):lo[nd:nd+npk]=hi[nd:nd+npk]=0.;X0[nd:nd+npk]=0.
 if 'sat_shift' in z:
  low_pop=(occupy.astype(int)@J.T<=z.get('max_occupied_rooms',10))&elig;sh=float(z['sat_shift'])/20.;sl=slice(nd+npk,nd+2*npk);sv=X0[sl].copy();sm=low_pop[maskp]
  if sh>0:lo[sl]=np.where(sm,np.minimum(1.,sv+sh),lo[sl])
  elif sh<0:hi[sl]=np.where(sm,np.maximum(0.,sv+sh),hi[sl])
  lo[sl]=np.minimum(lo[sl],hi[sl]);X0[sl]=np.clip(X0[sl],lo[sl],hi[sl])

 def unpack(x):
  q=np.zeros_like(Q0);pk=pi.copy();sa=si.copy();rc=ri.copy();u=elig.astype(float);q[maskd]=scale*x[:nd];pk[maskp]=1+pkmax*x[nd:nd+npk];sa[maskp]=285+20*x[nd+npk:nd+2*npk];rc[maskp]=.7*x[nd+2*npk:nd+3*npk]
  if relaxed:u[maskp]=x[nd+3*npk:]
  return q,pk,sa,rc,u
 # AL in thermal power and comfort units. Start with physically feasible source
 # when possible, retain the least-loss nearly feasible solution over rounds.
 mindamp=z.get('diagnostic_min_damper',.1); assert mindamp==.1 or z.get('diagnostic_only',False); ncons=4;lam=np.zeros((ncons,N,R));pen=np.array([.008,.008,.02,.02])[:,None,None];eps=z.get('energy_eps',.015);term=z.get('terminal',.004);term_h=min(Horizon,z.get('term_horizon',12));binpen=z.get('binary_penalty',0.) if relaxed else 0.;safety=z.get('safety',.01)
 def forward(x,gradient=True,penalize=True):
  q,pk,sa,rc,u=unpack(x);dT=conv(q-Q0);T=T0+dT[:N];P=np.vstack([init,T[:-1]]);pre_mix=rc*(P@aw.T)+(1-rc)*prewx[:,None];sup=np.minimum(sa,pre_mix);post_mix=rc*(T@aw.T)+(1-rc)*postwx[:,None];den=sup[:,ahi]-T
  # Room-first pressure elimination: for a requested airflow vector, smallest
  # pressure capable of supplying its largest room flow minimizes fan energy.
  # This is not a heuristic pressure value; it follows from A=air*pk*damper.
  elim=z.get('eliminate_pressure',False);denom=den*den+eps*eps;baseamin=air*mindamp*u[:,ahi]
  if elim:
   raw0=(q*den+eps*eps*baseamin)/denom;raw0=np.where(maskd,raw0,0.);pk_unc=np.stack([np.max(raw0[:,ix],axis=1)/air for ix in groups],axis=1);pk=np.clip(pk_unc,1.,np.sqrt(10.))
  amin=air*mindamp*pk[:,ahi]*u[:,ahi];amax=air*pk[:,ahi]*u[:,ahi]

  # Smooth division toward minimum feasible ventilation at near-zero delta T.
  denom=den*den+eps*eps;flow=raw0 if elim else (q*den+eps*eps*amin)/denom;rawflow=np.where(maskd,flow,0.);flow=np.clip(rawflow,amin,amax);interior=(rawflow>=amin)&(rawflow<=amax)&maskd;mixdiff=post_mix-sa;ch=np.maximum(0,mixdiff);mult=w[:,None]/12*(ch[:,ahi]/3.5+fanconst*pk[:,ahi]**2*(2-rc[:,ahi]));e=np.sum(flow*mult)
  pos=den>=0;clo=np.where(pos,amin,amax);chi=np.where(pos,amax,amin);qlo=clo*den;qhi=chi*den;g=np.stack([np.where(maskd,qlo-q,0.),np.where(maskd,q-qhi,0.),np.where(occupy,T-upper+margin,0.),np.where(occupy,lower+margin-T,0.)]);valid=np.stack([maskd,maskd,occupy,occupy]);g=np.where(valid,g,0.)
  al=np.maximum(0,lam+pen*g)*valid;alobj=np.sum((al**2-lam**2)/(2*pen)*valid)if penalize else 0.
  hot,hg=hinge(T-upper);cold,cg=hinge(lower-T);dev=hot+cold;dis=np.sum(weight*np.where(dev<=5,dev/5.,1+(dev-5.)**2/25))*.6
  term_v=dT[N-1+term_h];tr=term*np.sum(hinge(term_v-z.get('term_limit',.02))[0]);saf=safety*np.sum(hinge(T-305)[0]+hinge(289-T)[0]);objective=e+z.get('discomfort_mult',1.)*dis+tr+saf+alobj+binpen*np.sum(u*(1-u))
  if not gradient:return dict(objective=float(objective),energy=float(e),comfort=float(dis),terminal=float(tr),q=q,pk=pk,sa=sa,rc=rc,u=u,T=T,flow=flow,den=den,g=g,valid=valid,term=term_v)
  # Local derivative plus exact transpose convolution. Chain gradients for
  # all room coupling, thermal retention, return temperature, and tariff.
  lraw=mult*interior
  lq=lraw*den/denom;ld=lraw*(q*(eps*eps-den*den)-2*den*eps*eps*(baseamin if elim else amin))/(denom**2);lamin=mult*((0 if elim else eps*eps/denom*interior)+(rawflow<amin));lamax=mult*(rawflow>amax)
  if penalize:
   lq+=al[1]-al[0];ld+=al[0]*clo-al[1]*chi;lamin+=np.where(pos,al[0]*den,-al[1]*den);lamax+=np.where(pos,-al[1]*den,al[0]*den)
  lq=np.where(maskd,lq,0.);ld=np.where(maskd,ld,0.);lamin=np.where(maskd,lamin,0.);lamax=np.where(maskd,lamax,0.)
  dpost=(flow*(w[:,None]/12)/3.5*(mixdiff[:,ahi]>0))@J.T
  drc=dpost*(T@aw.T-postwx[:,None])-(flow*(w[:,None]/12)*fanconst*pk[:,ahi]**2)@J.T
  dsat=-dpost;dpk=((lamin*mindamp+lamax)*air*u[:,ahi]+flow*w[:,None]/12*2*fanconst*pk[:,ahi]*(2-rc[:,ahi]))@J.T
  du=((lamin*mindamp+lamax)*air*pk[:,ahi])@J.T+binpen*(1-2*u)
  if elim:
   lmax=np.zeros_like(rawflow)
   for gg,ix in enumerate(groups):
    win=ix[np.argmax(raw0[:,ix],axis=1)];use=(pk_unc[:,gg]>1.)&(pk_unc[:,gg]<np.sqrt(10.));lmax[np.arange(N),win]+=dpk[:,gg]*use/air
   lq+=lmax*den/denom;ld+=lmax*(q*(eps*eps-den*den)-2*den*eps*eps*baseamin)/(denom**2);dpk[:]=0.

  dtemp=-ld+(dpost*rc)@aw+.6*z.get('discomfort_mult',1.)*weight*np.where(dev<=5,.2,2*(dev-5)/25)*(hg-cg)+safety*(hinge(T-305)[1]-hinge(289-T)[1]);
  if penalize:dtemp+=al[2]-al[3]
  ds=(ld@J.T);coldsa=sa<pre_mix;dsat+=ds*coldsa;dpre=ds*(~coldsa);drc+=dpre*(P@aw.T-prewx[:,None]);dtemp[:-1]+=(dpre[1:]*rc[1:])@aw
  deltas=np.zeros((L,R));deltas[:N]=dtemp;deltas[N-1+term_h]+=term*hinge(term_v-z.get('term_limit',.02))[1];lq+=adj(deltas)
  grad=np.r_[lq[maskd]*scale,dpk[maskp]*pkmax,dsat[maskp]*20,drc[maskp]*.7]
  if relaxed:grad=np.r_[grad,du[maskp]]
  return float(objective),grad
 # Initial source is exact (same physical operations) unless a new run mask.
 initres=forward(X0,False);print('START',z['id'],'energy',initres['energy']/N,'gmax',float(initres['g'].max()),'max temp anchor err',float(np.max(abs(initres['T']-T0))),flush=True)
 if z.get('check_grad',False):
  val,gg=forward(X0);rnd=np.random.default_rng(7)
  for k in rnd.choice(len(X0),10,replace=False):
   x=X0.copy();x[k]+=1e-6;v=forward(x,False)['objective'];print('gradient',int(k),float(gg[k]),float((v-val)/1e-6),flush=True)
 x=X0.copy();best=(np.inf,x.copy());rounds=[];call=[0]
 for outer in range(z.get('outer',6)):
  if time.time()>a.deadline-150:break
  def fg(xx):
   if time.time()>a.deadline-120:raise TimeoutError()
   call[0]+=1;return forward(xx)
  try:sol=minimize(fg,x,jac=True,bounds=list(zip(lo,hi)),method='L-BFGS-B',options={'maxiter':z.get('iterations',100),'ftol':1e-10,'gtol':1e-7,'maxls':20,'maxcor':12});x=sol.x
  except TimeoutError:break
  v=forward(x,False);g=v['g'];viol=np.maximum(0,g);flowviol=float(viol[:2].max());comfortviol=float(viol[2:].max());loss=(v['energy']+v['comfort'])/N
  # Select near-feasible low-energy proposals, not a cheap infeasible solution.
  quality=loss+float(np.mean(viol[:2]))*.10+float(np.mean(viol[2:]))*.30+max(0,flowviol-.001)*.001+max(0,comfortviol-.005)*.002
  if quality<best[0]:best=(quality,x.copy())
  re=dict(outer=outer,energy=v['energy']/N,comfort=v['comfort']/N,thermal_flow_violation_max=flowviol,comfort_violation_max=comfortviol,mean_flow_violation=float(viol[:2].mean()),quality=quality,iterations=int(sol.nit),calls=call[0],elapsed=time.monotonic()-start);rounds.append(re);print(z['id'],json.dumps(re),flush=True)
  lam=np.maximum(0,lam+pen*g)*v['valid'];pen=np.minimum(pen*1.8,1.5)
 # Actual final legal clipping, all comfort and energy verified in simulator.
 v=forward(best[1],False);q,pk,sa,rc,u,T,flow=(v[k]for k in ('q','pk','sa','rc','u','T','flow'));cmd=C0.copy();d=D0.copy();u_round=(u>=.5).astype(int);d[:,:3]=u_round
 # In fixed runs exact q/d, except near zero supply-room difference; clip to
 # legal pressure and damper floors. Unused actuators remain source commands.
 trueflow=np.divide(q,v['den'],out=np.maximum(.1*air*pk[:,ahi],0).copy(),where=np.abs(v['den'])>1e-8);ds=np.clip(trueflow/(air*np.maximum(1.,pk[:,ahi])),.1,1.);cmd[:,ai]=np.where(u_round[:,ahi]>0,2*ds-1,C0[:,ai]);cmd[:,[0,3,6]]=(sa-295)/10;cmd[:,[1,4,7]]=pk**2/5.-1;cmd[:,[2,5,8]]=2*rc-1;cmd=np.clip(cmd,-1,1).astype(np.float32)
 if z.get('freeze_prefix',0)>0:
  k=int(z['freeze_prefix']);cmd[:k]=C0[:k].astype(np.float32);d[:k]=D0[:k]
 rec0=dict(id=z['id'],source=z['source'],proxy_energy=v['energy']/N,proxy_discomfort=v['comfort']/N,flow_violation=float(np.maximum(0,v['g'][:2]).max()),comfort_violation=float(np.maximum(0,v['g'][2:]).max()),rounds=rounds,seconds=time.monotonic()-start,settings=z);receipts.append(rec0);print('FINAL',json.dumps({k:v for k,v in rec0.items()if k not in ('settings','rounds')}),flush=True)
 if N>864: rec0['first_864_energy_weight']=1.;rec0['tail_weight']=z.get('tail_weight',1.)
 if z.get('diagnostic_only',False):
  w=wfull; Path(a.out+'.receipt.json').write_text(json.dumps(receipts,indent=2));continue
 if relaxed:
  np.savez_compressed(r/(z['id']+'_relaxed_solution.npz'),u=u,q=q,pk=pk,sa=sa,rc=rc,T=T,cmd=cmd,d=d)
 pars.append(dict(id=z['id'],mode='raw_plan',plan_mode=z['mode'],raw_c=cmd.tolist(),raw_d=d.tolist(),settings=z,target=np.round(T,5).tolist()));Path(a.out).write_text(json.dumps(pars));Path(a.out+'.receipt.json').write_text(json.dumps(receipts,indent=2))
 w=wfull
