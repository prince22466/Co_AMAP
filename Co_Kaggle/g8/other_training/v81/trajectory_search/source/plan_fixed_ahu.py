"""Optimize the entire three-day *room temperature/flow* trajectory with
shared AHU run/pressure/SAT/recirculation schedule fixed to a real candidate.
For fixed supply temperature, q = airflow * (T-SAT), so min/max flow constraints
are affine in sensible cooling and temperature. Use learned public-temperature
dynamics, actual time-varying cost estimates, and exact legal airflow floors.
Oracle occupancy is diagnostic only; score-derived mask is separately supported."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix
p=argparse.ArgumentParser();p.add_argument('--settings',required=True);p.add_argument('--out',required=True);p.add_argument('--deadline',type=float,required=True);a=p.parse_args()
r=Path(__file__).parent.resolve();root=r.parent
m=json.load(open(root/'delayed/meta.json'));f=json.load(open(r/'thermal_fit.json'));rec=json.load(open(root/'occupancy_return/episodes/singapore7/receipt.json'))
R=30;N=864;names=sorted('room_'+str(i+1)for i in range(R));ai=np.array([m['zone_action_indices'][n.upper().replace('ROOM','VAV')]['supply_air_damper_percentage_command']for n in names])
groups=[np.array([names.index(n)for n in v])for v in m['ahu_zone_assignments'].values()];ahi=np.zeros(R,int)
for j,ix in enumerate(groups):ahi[ix]=j
order=np.array([rec['room_names'].index(n)for n in names]);xa=np.load(root/'occupancy_return/episodes/singapore7/public_X.npy',mmap_mode='r')
area=xa[0,order,rec['room_features'].index('area_cells')].astype(float);area=np.where(np.isfinite(area)&(area>0),area,1.)
B=[json.loads(l)for l in open(root/'delayed/results/baseline.jsonl')][:N+3]
obs=np.array([b['public_obs']for b in B],float);tr=295+5*obs[:,m['zone_temp_indices']]
T=tr[2:N+2];Pre=tr[1:N+1];weather=obs[:N,[184,199,214]];weather=np.where(weather>200,weather,295+10*weather)
C=np.array([b['action']['continuous_action'] for b in B[:N]],float);D=np.array([b['action']['discrete_action']for b in B[:N]])
A=rec['thermal_constants']['AIR'];rho=rec['thermal_constants']['AIR_RHO_CP']
def shared(c,d,pre):
 peak=np.sqrt(np.maximum(1,5*(1+c[:,[1,4,7]])));f=A*peak[:,ahi]*np.maximum(.1,(1+c[:,ai])/2)*d[:,:3][:,ahi]
 S=np.zeros((N,3));mix=np.zeros((N,3))
 for j,ix in enumerate(groups):
  rc=np.clip((1+c[:,2+3*j])/2,0,.7);ret=(pre[:,ix]*area[ix]).sum(1)/area[ix].sum()
  mix[:,j]=rc*ret+(1-rc)*weather[:,j];S[:,j]=np.minimum(295+10*c[:,3*j],mix[:,j])
 return peak,f,S,mix
_,flow,S,mix=shared(C,D,Pre);Q0=flow*(S[:,ahi]-T)
CO=np.array([b['room_occ']for b in B[:N]],float)
from datetime import datetime,timedelta
clock=[datetime.fromisoformat(b['timestamp'])-timedelta(minutes=5)for b in B[:N]]
slot=np.array([t.hour*12+t.minute//5 for t in clock]);day=np.array([t.weekday()for t in clock]);hour=slot//12
price=np.where((day>=5)|(hour<6)|(hour>=19),16.,np.where(hour<12,18.,20.))
carbon=np.array([88.1,88.0,87.9,87.8,88.0,88.2,89.7,94.,98.86,100.79,101.39,101.78,102.59,103.44,104.14,104.74,102.07,97.04,93.58,92.46,91.73,90.69,89.77,89.0])[hour]
fan=np.array([b['fan_kWh']for b in B[:N]]);chill=np.array([b['chiller_kWh']for b in B[:N]]);active=fan+chill>.005
ec=np.array([b['energy']for b in B[:N]]);ca=np.array([b['carbon']for b in B[:N]])
ue=np.median(ec[active]/(fan+chill)[active]/price[active]);uc=np.median(ca[active]/(fan+chill)[active]/carbon[active]);w=ue*price+uc*carbon
coef=np.array(f['coef']);taus=np.array(f['taus']);L=len(taus);dim=(L+3)*N
settings=json.load(open(a.settings));all_params=[];receipts=[]
for z in settings:
 if time.time()>a.deadline-120:break
 start=time.monotonic();source=(r/z['source']).resolve();assert source.is_relative_to(r)
 rows=[json.loads(l)for l in open(source/'trace.jsonl')];assert len(rows)==N
 c=np.array([x['action']['continuous_action']for x in rows]);d=np.array([x['action']['discrete_action']for x in rows])
 orig=np.array([x['room_temp']for x in rows]);pred=orig.copy();obj=0.;stat=[];optu=np.zeros((N,R))
 # Fixed shared axes and run status. S actual depends weakly on room return.
 if z['mode']=='oracle':occupied=CO>0;weights=np.divide(CO,CO.sum(1,keepdims=True),out=np.zeros_like(CO),where=CO.sum(1,keepdims=True)>0)
 elif z['mode']=='score_inferred':
  q=np.load(r/'score_inferred_weights.npz');upper=q['upper_fraction']*np.maximum(1,q['headcount'][:,None]);support=q['supported']
  occupied=((day<5)&(slot>=72)&(slot<228))[:,None]&~((upper<z.get('threshold',.1))&support)
  weights=np.where(occupied,np.maximum(q['weight_fit'],1./R),0.)
 else:occupied=np.broadcast_to(((day<5)&(slot>=72)&(slot<228))[:,None],(N,R)).copy();weights=occupied/R
 # Enforce readiness on active slots, preserve physical temperature band in
 # all occupied rooms. A soft hot slack avoids LP infeasibility from errors.
 upper=np.where(occupied,297.-z.get('margin',.06),z.get('vac_max',303.))
 if z.get('terminal',False):upper[-1]=np.minimum(upper[-1],np.maximum(297.,T[-1]+.02))
 lower=np.where(occupied,294.15,np.minimum(z.get('vac_min',294.),T))
 for iteration in range(z.get('iterations',2)):
  obj=0;slack=0;result=np.zeros((N,R))
  prev=np.vstack([Pre[0],pred[:-1]]);peak,_,sat,mix=shared(c,d,prev)
  aa=c[:,[2,5,8]];rc=np.clip((aa+1)/2,0,.7)
  dev=pred-T
  ahuavg=np.array([np.average(dev[:,ix],axis=1,weights=area[ix])for ix in groups]).T
  avg=np.average(dev,axis=1,weights=area)
  for j in range(R):
   if time.time()>a.deadline-90:break
   c0=coef[j];g=c0[-1];j0=ahi[j]
   mat=lil_matrix(((L+1)*N,dim),dtype=float);rhs=np.zeros((L+1)*N)
   cost=np.zeros(dim)
   # slack at [(L+2)*N,...] permits a controlled temperature violation
   # (strong penalty). q constraints keep actual per-room legal geometry.
   cmin=A*.1*peak[:,j0]*d[:,j0];cmax=A*peak[:,j0]*d[:,j0]
   ab=lil_matrix((3*N,dim),dtype=float);bb=np.zeros(3*N)
   for t in range(N):
    mat[t,t]=1.;mat[t,N+t]=g
    if t:
     mat[t,t-1]=-c0[0]
     for k in range(L):mat[t,(2+k)*N+t]=-c0[1+k]
     rhs[t]=c0[-3]*ahuavg[t-1,j0]+c0[-2]*avg[t-1]
    rhs[t]+=-g*Q0[t,j]
    for k,tau in enumerate(taus):
     row=(1+k)*N+t;mat[row,(2+k)*N+t]=1.
     if t:
      mat[row,(2+k)*N+t-1]=-(1-1/tau);mat[row,t-1]=-1/tau
    # q <= flow_max*(T-S), q >= flow_min*(T-S).
    ab[t,N+t]=1.;ab[t,t]=-cmax[t];bb[t]=cmax[t]*(T[t,j]-sat[t,j0])
    ab[N+t,N+t]=-1.;ab[N+t,t]=cmin[t];bb[N+t]=-cmin[t]*(T[t,j]-sat[t,j0])
    ab[2*N+t,t]=1.;ab[2*N+t,(L+2)*N+t]=-1.;bb[2*N+t]=upper[t,j]-T[t,j]
   # q in kW -> electricity and fan in kW; price coefficient per kWh.
   cost[N:2*N]=w*((np.maximum(0.,mix[:,j0]-sat[:,j0])/3.5)+200./(1000*.9*rho)*(2-rc[:,j0])*peak[:,j0]**2)/np.maximum(1.,pred[:,j]-sat[:,j0])/12.
   cost[(L+2)*N:]=np.where(occupied[:,j],np.maximum(.003,.12*weights[:,j])*z.get('slack_mult',3.),.002)
   bounds=[(float(lower[t,j]-T[t,j]),max(0.,306.-T[t,j]))for t in range(N)]
   bounds += [(0.,32.)]*N+[(-20.,20.)]*(L*N)+[(0.,10.)]*N
   ans=linprog(cost,A_eq=mat.tocsr(),b_eq=rhs,A_ub=ab.tocsr(),b_ub=bb,bounds=bounds,method='highs-ipm',options={'time_limit':min(30.,max(1.,a.deadline-time.time()-90)),'presolve':True,'primal_feasibility_tolerance':1e-6,'dual_feasibility_tolerance':1e-6,'ipm_optimality_tolerance':1e-7})
   stat.append(ans.message)
   if not ans.success:
    print('FAIL',z['id'],iteration,names[j],ans.message,flush=True);break
   result[:,j]=T[:,j]+ans.x[:N];optu[:,j]=ans.x[N:2*N];obj+=ans.fun;slack+=ans.x[(L+2)*N:].sum()
  if len(stat)!=(iteration+1)*R or not all('Optimal' in s for s in stat):break
  pred=result
  print('ITER',z['id'],iteration,round(obj,6),'slack',round(slack,4),'seconds',round(time.monotonic()-start,1),flush=True)
 if len(stat)!=z.get('iterations',2)*R or not all('Optimal' in s for s in stat):
  receipts.append({'id':z['id'],'status':'failed','rooms':len(stat),'msg':stat});continue
 # Preserve source AHU settings in the first physical test, alternate
 # compiler optionally reoptimizes shared equipment against same targets.
 shared_plan=np.concatenate([c[:,:9].reshape(N,3,3),d[:,:3,None]],axis=2).tolist()
 para=dict(id=z['id'],mode='trajectory',target=np.round(pred,5).tolist(),use_fit=True,margin=z.get('margin',.06),plan_mode=z['mode'],shared_plan=shared_plan,settings=z)
 all_params.append(para)
 if z.get('test_flexible',True):
  para=para.copy();para['id']=z['id']+'_flex';para.pop('shared_plan');all_params.append(para)
 receipt=dict(id=z['id'],status='optimal_proxy',approx_sum_loss=obj,slack_K_ticks=float(slack),cool_kWh=float(optu.sum()/12),seconds=time.monotonic()-start,settings=z)
 print(json.dumps(receipt),flush=True);receipts.append(receipt);Path(a.out).write_text(json.dumps(all_params));Path(a.out+'.receipt.json').write_text(json.dumps(receipts,indent=2))
