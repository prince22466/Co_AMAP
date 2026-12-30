"""Receding-horizon mixed-integer AHU schedule optimizer (retrospective).
Exact linear min/max airflow constraints for each discrete SAT/pressure mode.
Learned linear thermal difference model, known historical weather and future
occupancy schedule from oracle or prior score inference. Actual replay required.
"""
import argparse,json,sys,time,math
from pathlib import Path
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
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
peak=np.sqrt(np.maximum(1,5*(1+C[:,[1,4,7]])));flow=A*peak[:,ahi]*np.maximum(.1,(1+C[:,ai])/2)*D[:,:3][:,ahi]
S=np.zeros((N,3));mix=np.zeros((N,3))
for j,ix in enumerate(groups):
 rc=np.clip((1+C[:,2+3*j])/2,0,.7);ret=(Pre[:,ix]*area[ix]).sum(1)/area[ix].sum()
 mix[:,j]=rc*ret+(1-rc)*weather[:,j];S[:,j]=np.minimum(295+10*C[:,3*j],mix[:,j])
Q0=flow*(S[:,ahi]-T)
CO=np.array([b['room_occ']for b in B[:N]],float)
from datetime import datetime,timedelta
clock=[datetime.fromisoformat(b['timestamp'])-timedelta(minutes=5)for b in B[:N]]
slot=np.array([t.hour*12+t.minute//5 for t in clock]);day=np.array([t.weekday()for t in clock])
scored=[datetime.fromisoformat(x['timestamp']) for x in B[:N]]
hh=np.array([v.hour for v in scored]);dd=np.array([v.weekday()for v in scored])
pr=np.where((dd>=5)|(hh<6)|(hh>=19),.16,np.where(hh<12,.18,.20))
ci=np.array([88.19666493,87.79190866,87.87607686,87.83054163,88.00279618,88.19648183,89.70663283,93.97947901,98.85868291,100.7853521,101.3866866,101.7795612,102.5919168,103.4403736,104.1380294,104.7359292,102.0714466,97.04226176,93.57895651,92.46355045,91.72914657,90.69209747,89.76552213,88.99950995])[hh]/1000.
w=.2*pr/(20.*pr+51.25*7.19/293.07107)+.2*ci/(20.*ci+51.25*53.12/293.07107)
coef=np.array(f['coef']);taus=np.array(f['taus']);L=len(taus)
source=[json.loads(l)for l in open(r/'phase2/oracle_fit_l1_m0.08_v2/trace.jsonl')]
sourceT=np.array([x['room_temp']for x in source]);sourceC=np.array([x['action']['continuous_action']for x in source]);sourceD=np.array([x['action']['discrete_action']for x in source])

def solve_group(z,j,occupied,weights,refT):
 ix=groups[j];n=len(ix);Aweight=area[ix]/area[ix].sum();grpweight=area[ix].sum()/area.sum();co=coef[ix,:-1];g=coef[ix,-1]
 predT=np.zeros((N,n));sh=np.zeros((N,4));predT[:]=refT[:,ix]
 rel=refT-T;other=(rel*area).sum(1)/area.sum()-(rel[:,ix]*area[ix]).sum(1)/area.sum()
 ret=(np.vstack([Pre[0,ix],refT[:-1,ix]])*Aweight).sum(1)
 rc=np.where(weather[:,j]<ret,0.,.7);mx=rc*ret+(1-rc)*weather[:,j]
 # modes are [sat, pressure peak]; all running modes are legal.
 modes=np.array(z.get('modes',[[285.,1.],[289.,1.],[293.,1.],[285.,1.4]]),float);ms=len(modes)
 sat=np.minimum(mx[:,None],modes[None,:,0]);pks=modes[:,1]
 fmax=A*pks;fmin=.1*fmax
 upper=np.where(occupied[:,ix],297-z.get('margin',.07),z.get('vac_max',303.))
 if z.get('terminal',True):upper[-1]=np.minimum(upper[-1],np.maximum(297.,T[-1,ix]+.02))
 lower=np.where(occupied[:,ix],294.1,np.minimum(294.,T[:,ix]))
 dprev=np.zeros(n);em=np.zeros((L,n));stats={'solve_optimal':0,'solve_limit':0,'fallback':0,'off_skip':0};proxy=0.
 def advance(t,cmd,d0,em0):
  avg=np.dot(d0,Aweight);glob=other[max(t-1,0)]+grpweight*avg
  free=T[t,ix]+d0*co[:,0]+(em0*co[:,1:1+L].T).sum(0)+co[:,-2]*avg+co[:,-1]*glob-g*Q0[t,ix]
  sat_cmd,pressure_cmd,rc_cmd,run=cmd
  if run<=0:flow=np.zeros(n);S0=305.
  else:
   pk=math.sqrt(max(1,5*(1+pressure_cmd)));r0=np.clip((rc_cmd+1)/2,0,.7);rtemp=np.dot(Pre[t,ix]+d0,Aweight)
   S0=min(295+10*sat_cmd,r0*rtemp+(1-r0)*weather[t,j])
   # Use original source room flow for fallback and clamp to legal shared peak.
   flow=A*pk*np.maximum(.1,(sourceC[t,ai[ix]]+1)/2)
  x=(free+g*flow*S0)/(1+g*flow);d=x-T[t,ix];em1=em0+(d-em0)/taus[:,None]
  return x,d,em1
 H0=z.get('horizon',24);commit=z.get('commit',12)
 st=0
 while st<N:
  if time.time()>a.deadline-120:raise TimeoutError()
  H=min(H0,N-st);K=min(commit,H)
  if not occupied[st:st+H,ix].any() and not np.any(sourceD[st:st+K,j]) and not (z.get('terminal',True) and st+H==N):
   for t in range(st,st+K):
    cmd=np.array([1.,-1.,1.,0.]);x,dprev,em=advance(t,cmd,dprev,em);predT[t]=x;sh[t]=cmd
   stats['off_skip']+=K;st+=K;continue
  # Decision variables per block: dT[H,n], EMA[H,L,n], q[H,ms,n],
  # run[H,ms], hotSlack[H,n]. OFF = all run modes 0.
  idxD=np.arange(H*n).reshape(H,n)
  idxE=np.arange(H*L*n).reshape(H,L,n)+H*n
  idxQ=np.arange(H*ms*n).reshape(H,ms,n)+H*n*(L+1)
  idxY=np.arange(H*ms).reshape(H,ms)+H*n*(L+1+ms)
  idxZ=np.arange(H*n).reshape(H,n)+H*n*(L+1+ms)+H*ms
  dim=int(idxZ.max()+1)
  lb=np.full(dim,-np.inf);ub=np.full(dim,np.inf);integ=np.zeros(dim,np.int32);cost=np.zeros(dim)
  lb[idxD]=lower[st:st+H]-T[st:st+H,ix];ub[idxD]=306.-T[st:st+H,ix]
  lb[idxE]=-20.;ub[idxE]=20.
  lb[idxQ]=0.;ub[idxQ]=35.
  lb[idxY]=0.;ub[idxY]=1.;integ[idxY]=1
  lb[idxZ]=0.;ub[idxZ]=10.
  cost[idxZ]=np.where(occupied[st:st+H,ix],np.maximum(.003,weights[st:st+H,ix]*.12)*z.get('safety_mult',2.),.002)
  nrows=H*n*(1+L+3*ms+1)+H
  mat=lil_matrix((nrows,dim),dtype=float);lo=np.full(nrows,-np.inf);hi=np.full(nrows,np.inf);row=0
  for k in range(H):
   t=st+k
   # temperature difference dynamic and thermal states; full same-AHU coupling
   # from current decision variables, other AHUs fixed from prior trajectory.
   for r0 in range(n):
    mat[row,idxD[k,r0]]=1.;mat[row,idxQ[k,:,r0]]=g[r0]
    rhs=-g[r0]*Q0[t,ix[r0]]
    if k==0:
     rhs+=dprev[r0]*co[r0,0]+(em[:,r0]*co[r0,1:1+L]).sum()+co[r0,-2]*np.dot(dprev,Aweight)+co[r0,-1]*(other[max(t-1,0)]+grpweight*np.dot(dprev,Aweight))
    else:
     mat[row,idxD[k-1,:]]=-(co[r0,-2]+co[r0,-1]*grpweight)*Aweight
     mat[row,idxD[k-1,r0]]-=co[r0,0]
     mat[row,idxE[k-1,:,r0]]=-co[r0,1:1+L]
     rhs+=co[r0,-1]*other[t-1]
    lo[row]=hi[row]=rhs;row+=1
    for l,tau in enumerate(taus):
     mat[row,idxE[k,l,r0]]=1.;mat[row,idxD[k,r0]]=-1/tau
     if k:mat[row,idxE[k-1,l,r0]]=-(1-1/tau);rhs=0.
     else:rhs=(1-1/tau)*em[l,r0]
     lo[row]=hi[row]=rhs;row+=1
    mat[row,idxD[k,r0]]=1.;mat[row,idxZ[k,r0]]=-1.;hi[row]=upper[t,r0]-T[t,ix[r0]];row+=1
    for s in range(ms):
     # Mode gating and exact physical min/max flow constraints in q,T.
     q=idxQ[k,s,r0];y=idxY[k,s];dvar=idxD[k,r0];base=T[t,ix[r0]]-sat[t,s]
     mat[row,q]=1;mat[row,y]=-35.;hi[row]=0.;row+=1
     mat[row,q]=1.;mat[row,dvar]=-fmax[s];mat[row,y]=35.;hi[row]=35.+fmax[s]*base;row+=1
     mat[row,q]=-1.;mat[row,dvar]=fmin[s];mat[row,y]=35.;hi[row]=35.-fmin[s]*base;row+=1
     cost[q]=w[t]*(np.maximum(0,mx[t]-sat[t,s])/3.5+200./(1000*.9*rho)*(2-rc[t])*pks[s]**2)/max(1.,refT[t,ix[r0]]-sat[t,s])/12.
   mat[row,idxY[k,:]]=1.;hi[row]=1.;row+=1
  assert row==nrows
  # Terminal thermal value within the short planning horizon; avoid excessive
  # cold credit after rooms close. Costs are calibrated to actual tariff.
  end=st+H-1
  soon=np.any(occupied[end:min(N,end+24),ix],axis=0)
  cost[idxD[-1,:]]+=np.where(soon,w[end]/(12*3.5*g)*z.get('terminal_value',.6),0.)
  result=milp(cost,integrality=integ,bounds=Bounds(lb,ub),constraints=LinearConstraint(mat.tocsr(),lo,hi),options={'time_limit':z.get('solve_seconds',.6),'mip_rel_gap':z.get('mip_gap',.015),'presolve':True})
  if result.x is not None and np.isfinite(result.x).all() and np.max(np.minimum(np.abs(result.x[idxY]),np.abs(result.x[idxY]-1)))<1e-4:
   stats['solve_optimal' if result.status==0 else 'solve_limit']+=1
   tv=T[st:st+H,ix]+result.x[idxD];planmode=result.x[idxY]
   for k in range(K):
    t=st+k;ys=planmode[k]
    if ys.max()<.5:cmd=np.array([1.,-1.,1.,0.])
    else:
     s=int(np.argmax(ys));cmd=np.array([(modes[s,0]-295.)/10.,modes[s,1]**2/5.-1.,2*rc[t]-1.,1.])
    predT[t]=tv[k];sh[t]=cmd
   dprev=result.x[idxD[K-1]].copy();em=result.x[idxE[K-1]].copy()
   proxy+=float(np.sum(result.x[idxQ[:K]]*cost[idxQ[:K]])+np.sum(result.x[idxZ[:K]]*cost[idxZ[:K]]))
  else:
   stats['fallback']+=1
   for k in range(K):
    t=st+k;cmd=np.r_[sourceC[t,3*j:3*j+3],sourceD[t,j]]
    x,dprev,em=advance(t,cmd,dprev,em);predT[t]=x;sh[t]=cmd
  st+=K
 return predT,sh,stats,proxy

settings=json.load(open(a.settings));pars=[];receipts=[]
for z in settings:
 if time.time()>a.deadline-180:break
 start=time.monotonic();mode=z['mode']
 if mode=='oracle':
  occupied=CO>0;weights=np.divide(CO,CO.sum(1,keepdims=True),out=np.zeros_like(CO),where=CO.sum(1,keepdims=True)>0)
 else:
  q=np.load(r/'score_inferred_weights.npz');upper=q['upper_fraction']*np.maximum(1,q['headcount'][:,None]);support=q['supported']
  occupied=((day<5)&(slot>=72)&(slot<228))[:,None]&~((upper<z.get('threshold',.1))&support)
  weights=np.where(occupied,np.maximum(q['weight_fit'],1./R),0.);weights=np.divide(weights,weights.sum(1,keepdims=True),out=np.zeros_like(weights),where=weights.sum(1,keepdims=True)>0)
 ref=sourceT.copy();tar=ref.copy();sh=np.zeros((N,3,4));sts=[];prx=0.
 try:
  for j,ix in enumerate(groups):
   tt,cmd,stats,v=solve_group(z,j,occupied,weights,ref);tar[:,ix]=tt;sh[:,j]=cmd;ref[:,ix]=tt;sts.append(stats);prx+=v
   print('GROUP',z['id'],j,stats,'seconds',round(time.monotonic()-start,1),flush=True)
 except TimeoutError:break
 para=dict(id=z['id'],mode='trajectory',target=np.round(tar,5).tolist(),use_fit=True,margin=z.get('margin',.07),plan_mode=mode,shared_plan=sh.tolist(),settings=z)
 pars.append(para)
 receipt=dict(id=z['id'],status='complete_proxy',proxy_cost_excluding_fallback=prx/N,groups=sts,seconds=time.monotonic()-start,settings=z)
 print(json.dumps(receipt),flush=True);receipts.append(receipt);Path(a.out).write_text(json.dumps(pars));Path(a.out+'.receipt.json').write_text(json.dumps(receipts,indent=2))
