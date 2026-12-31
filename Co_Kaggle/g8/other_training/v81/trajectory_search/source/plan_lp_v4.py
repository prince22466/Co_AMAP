"""Retrospective linear-program cooling target schedules over a 72h horizon.
Use fitted public-action counterfactual thermal model, simplified local coupling,
price/carbon proxy and physical capacity bounds. Occupancy-oracle options are
offline upper-bound diagnostics, never causal submission policies.
Actual normalized commands are compiled by search_v3 and validated in simulator."""
import argparse,json,sys,time,math,collections
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix,coo_matrix
p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--deadline',type=float,required=True);p.add_argument('--settings',required=True);a=p.parse_args()
r=Path(__file__).parent.resolve();root=r.parent
m=json.load(open(root/'delayed/meta.json'));f=json.load(open(r/'thermal_fit.json'))
rec=json.load(open(root/'occupancy_return/episodes/singapore7/receipt.json'))
R=30;N=864;names=sorted('room_'+str(i+1)for i in range(R));ai=np.array([m['zone_action_indices'][n.upper().replace('ROOM','VAV')]['supply_air_damper_percentage_command']for n in names])
groups=[np.array([names.index(n)for n in v])for v in m['ahu_zone_assignments'].values()];ahi=np.zeros(R,int)
for j,ix in enumerate(groups):ahi[ix]=j
order=np.array([rec['room_names'].index(n)for n in names])
xa=np.load(root/'occupancy_return/episodes/singapore7/public_X.npy',mmap_mode='r')
area=xa[0,order,rec['room_features'].index('area_cells')].astype(float);area=np.where(np.isfinite(area)&(area>0),area,1.)
B=[json.loads(l)for l in open(root/'delayed/results/baseline.jsonl')][:N+3]
obs=np.array([b['public_obs']for b in B],float);tr=295+5*obs[:,m['zone_temp_indices']]
T=tr[2:N+2];Pre=tr[1:N+1];weather=obs[:N,[184,199,214]];weather=np.where(weather>200,weather,295+10*weather)
C=np.array([b['action']['continuous_action'] for b in B[:N]],float);D=np.array([b['action']['discrete_action']for b in B[:N]])
A=rec['thermal_constants']['AIR'];rho=rec['thermal_constants']['AIR_RHO_CP']
peak=np.sqrt(np.maximum(1,5*(1+C[:,[1,4,7]])));flow=A*peak[:,ahi]*np.maximum(.1,(1+C[:,ai])/2)*D[:,:3][:,ahi]
S=np.zeros((N,3));mix=np.zeros((N,3))
for j,ix in enumerate(groups):
 rc=np.clip((1+C[:,2+3*j])/2,0,.7);ret=(Pre[:,ix]*area[ix]).sum(1)/area[ix].sum()
 S[:,j]=np.minimum(295+10*C[:,3*j],rc*ret+(1-rc)*weather[:,j]);mix[:,j]=.7*ret+.3*weather[:,j]
Q0=flow*(S[:,ahi]-T)
CO=np.array([b['room_occ']for b in B[:N]])>0
from datetime import datetime,timedelta
clock=[datetime.fromisoformat(b['timestamp'])-timedelta(minutes=5)for b in B[:N]]
slot=np.array([t.hour*12+t.minute//5 for t in clock]);day=np.array([t.weekday()for t in clock]);hour=slot//12
price=np.where((day>=5)|(hour<6)|(hour>=19),16.,np.where(hour<12,18.,20.))
carbon=np.array([88.1,88.0,87.9,87.8,88.0,88.2,89.7,94.,98.86,100.79,101.39,101.78,102.59,103.44,104.14,104.74,102.07,97.04,93.58,92.46,91.73,90.69,89.77,89.0])[hour]
fan=np.array([b['fan_kWh']for b in B[:N]]);chill=np.array([b['chiller_kWh']for b in B[:N]]);active=fan+chill>.005
ec=np.array([b['energy']for b in B[:N]]);ca=np.array([b['carbon']for b in B[:N]])
ue=np.median(ec[active]/(fan+chill)[active]/price[active]);uc=np.median(ca[active]/(fan+chill)[active]/carbon[active])
w=ue*price+uc*carbon
coef=np.array(f['coef']);taus=np.array(f['taus']);L=len(taus);dim=(L+2)*N
# V72 public proxy (if selected). No true occupancies for public arm.
pred=np.load(root/'occupancy_return/episodes/singapore7/public_predictions.npy',mmap_mode='r')[:N][:,order]
v=pred[:,:,rec['prediction_features'].index('p_vacant_action')];v=np.where(np.isfinite(v),v,0)
schedule=obs[:N,280]>.5
settings=json.load(open(a.settings));all_params=[];receipts=[]
for z in settings:
 if time.time()>a.deadline-120:break
 start=time.monotonic();tar=np.zeros((N,R));optu=np.zeros((N,R));obj=0.;stat=[];mode=z['mode']
 if mode=='oracle':occupied=CO.copy()
 elif mode=='public':occupied=(v<z.get('threshold',.95))&schedule[:,None]
 else:occupied=np.broadcast_to(schedule[:,None],(N,R)).copy()
 lead=int(z.get('lead',0));hold=occupied.copy()
 for k in range(1,lead+1):hold[:-k]|=occupied[k:]
 # Guarantee every room ends in its recorded next-opening thermal range.
 # This avoids exploiting truncated 3-day horizon.
 upper=np.where(hold,297.-z.get('margin',.06),z.get('vac_max',303.))
 if z.get('terminal',True):upper[-1]=np.minimum(upper[-1],np.maximum(297.,T[-1]+.02))
 lower=np.where(hold,294.15,np.minimum(z.get('vac_min',294.),T))
 # Invariant native pressure, physical max airflow (allow high pressure only
 # as an engineering relaxation). Objective accounts approximate energy.
 for j in range(R):
  if time.time()>a.deadline-75:break
  c=coef[j];g=c[-1]
  mat=lil_matrix(((L+1)*N,dim),dtype=float);rhs=np.zeros((L+1)*N)
  # dT index [0,N), sensible cooling [N,2N), ema [2N,...]
  cost=np.zeros(dim)
  lag=c[0]+c[-3]+c[-2] # same-room approximation for weak spatial coupling
  for t in range(N):
   mat[t,t]=1.;mat[t,N+t]=g
   if t:
    mat[t,t-1]=-lag
    for k in range(L):mat[t,(2+k)*N+t]=-c[1+k]
   rhs[t]=-g*Q0[t,j]
   for k,tau in enumerate(taus):
    row=(1+k)*N+t;mat[row,(2+k)*N+t]=1.
    if t:
     mat[row,(2+k)*N+t-1]=-(1-1/tau)
     mat[row,t-1]=-1/tau
  sat=z.get('sat',285.)
  # Sensible cooling -> electricity using fixed dry SAT and actual tariff,
  # plus fan energy at min pressure. Avoid zero denominator when room is cold.
  cost[N:2*N]=w*((np.maximum(0.,mix[:,ahi[j]]-sat)/3.5)+200./(1000*.9*rho)*(2-.7))/np.maximum(1.,T[:,j]-sat)/12.
  # Optional higher objective for cooling before scheduled occupancy (thermal
  # model error and delayed low-temperature risk). Vary across experiments.
  cost[N:2*N]*=np.where(schedule,1.,z.get('night_cost',1.))
  cost[N:2*N]*=np.where(schedule,1.,np.maximum(1.,(T[:,j]-sat)/max(1.,z.get('vac_min',294.)-sat)))
  bounds=[(float(lower[t,j]-T[t,j]),float(upper[t,j]-T[t,j]))for t in range(N)]
  if any(lo>hi for lo,hi in bounds):raise ValueError('bad bounds')
  maxcool=np.minimum(z.get('max_kw',23.),A*z.get('peak_cap',1.0)*np.maximum(1.,T[:,j]-sat))
  mincool=z.get('min_kw',0.)
  bounds += [(mincool if D[t,ahi[j]] else 0.,float(maxcool[t]))for t in range(N)]
  bounds += [(-20.,20.)]*(L*N)
  ans=linprog(cost,A_eq=mat.tocsr(),b_eq=rhs,bounds=bounds,method='highs-ipm',options={'time_limit':min(30.,max(1.,a.deadline-time.time()-75)),'presolve':True,'primal_feasibility_tolerance':1e-6,'dual_feasibility_tolerance':1e-6,'ipm_optimality_tolerance':1e-7})
  stat.append(ans.message)
  if not ans.success:
   # Retry with simplex and no presolve. Broader physical temperature bounds
   # for vacant rooms remain within the HVAC diagnostic range.
   ans=linprog(cost,A_eq=mat.tocsr(),b_eq=rhs,bounds=bounds,method='highs-ds',options={'time_limit':min(20.,max(1.,a.deadline-time.time()-75)),'presolve':False,'primal_feasibility_tolerance':1e-6,'dual_feasibility_tolerance':1e-6})
   stat[-1]=ans.message
  if not ans.success:
   print('FAIL',z['id'],names[j],ans.message,flush=True);break
  tar[:,j]=T[:,j]+ans.x[:N];optu[:,j]=ans.x[N:2*N];obj+=ans.fun
  if j%5==4:print('PROGRESS',z['id'],j+1,round(time.monotonic()-start,1),flush=True)
 if len(stat)!=R or not all('Optimal' in s for s in stat):
  receipts.append({'id':z['id'],'status':'failed','rooms':len(stat),'messages':stat});continue
 # Allow physical compiler to coast when reference LP already has no demand.
 tar=np.round(tar,5)
 # Target profile is an offline plan. No hidden data passed to Policy except
 # its precomputed schedule, which is explicitly classified by provenance.
 para={'id':z['id'],'mode':'trajectory','target':tar.tolist(),'use_fit':True,'margin':z.get('margin',.06),'bias_rate':z.get('bias_rate',.2),'plan_mode':mode,'plan settings':z}
 if z.get('fixed_sat') is not None:para['fixed_sat']=z['fixed_sat']
 all_params.append(para)
 receipt={'id':z['id'],'status':'optimal_proxy','approx_sum_energy_carbon':obj,'seconds':time.monotonic()-start,'cool_kWh':float(optu.sum()/12),'target_min':float(tar.min()),'target_max':float(tar.max()),'target_mean':float(tar.mean()),'settings':z}
 print(json.dumps(receipt),flush=True);receipts.append(receipt)
 Path(a.out).write_text(json.dumps(all_params))
 Path(a.out+'.receipt.json').write_text(json.dumps(receipts,indent=2))
