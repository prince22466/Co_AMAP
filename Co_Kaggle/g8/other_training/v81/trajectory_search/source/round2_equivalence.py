"""Physics-based equivalence menu: exact room thermal service, joint SAT/pressure/recirc.
Offline uses measured source end room temperatures (not a live policy). Actual independent replay required.
"""
import argparse,json,math,sys,time
from pathlib import Path
import numpy as np,pandas as pd
p=argparse.ArgumentParser();p.add_argument('--settings',required=True);p.add_argument('--out',required=True);a=p.parse_args();r=Path(__file__).parent;root=r.parent
m=json.load(open(root/'delayed/meta.json'));rec=json.load(open(root/'occupancy_return/episodes/singapore7/receipt.json'));names=sorted('room_'+str(i+1)for i in range(30));ai=np.array([m['zone_action_indices'][n.upper().replace('ROOM','VAV')]['supply_air_damper_percentage_command']for n in names]);groups=[np.array([names.index(n)for n in v])for v in m['ahu_zone_assignments'].values()];order=np.array([rec['room_names'].index(n)for n in names]);xa=np.load(root/'occupancy_return/episodes/singapore7/public_X.npy',mmap_mode='r');area=xa[0,order,rec['room_features'].index('area_cells')].astype(float);area=np.where(np.isfinite(area)&(area>0),area,1.)
N=864;air=rec['thermal_constants']['AIR'];rho=rec['thermal_constants']['AIR_RHO_CP'];fanconst=200/(1000*.9*rho)
B=[json.loads(l)for l in open(root/'delayed/results/baseline.jsonl')][:N+3];times=pd.to_datetime([q['timestamp']for q in B[:N]],utc=True);wpath=root/'repo/Co_Kaggle/g8/competition_material/Data/smart_buildings/weather/csv/singapore.csv';w=pd.read_csv(wpath);tw=pd.to_datetime(w.Time,utc=True).astype('int64').to_numpy();temp=w.TempF.to_numpy();postwx=np.interp(times.astype('int64'),tw,temp);prewx=np.interp((times-pd.Timedelta(minutes=5)).astype('int64'),tw,temp);postwx=273.15+(postwx-32)*5/9;prewx=273.15+(prewx-32)*5/9
O=np.array([q['public_obs']for q in B]);qf=np.load(r/'score_inferred_weights.npz');occ=qf['weight_fit']*qf['headcount'][:,None];vac=(qf['upper_fraction']*qf['headcount'][:,None]<.1)&qf['supported'];trueocc=np.array([q['room_occ']for q in B[:N]])
S=json.load(open(a.settings));out=[];receipts=[]
for z in S:
 rows=[json.loads(l)for l in (r/z['source']/'trace.jsonl').open()];T=np.array([q['room_temp']for q in rows]);P=np.vstack([295+5*O[1,m['zone_temp_indices']],T[:-1]]);C=np.array([q['action']['continuous_action']for q in rows],np.float64);D=np.array([q['action']['discrete_action']for q in rows],np.int32);U=C.copy();V=D.copy();total0=total1=0.;nchange=0;maxq=0.;rr=z.get('rc_grid',.035);st=z.get('sat_grid',.05);tr=z.get('vac_relax',0.);near=z.get('q_relax',0.);sweep=np.arange(285,305.0001,st);rcgrid=np.unique(np.r_[np.arange(0,.70001,rr),.7]);
 for t in range(N):
  for g,ii in enumerate(groups):
   if not D[t,g]:continue
   prev=np.average(P[t,ii],weights=area[ii]);ret=np.average(T[t,ii],weights=area[ii]);rt=T[t,ii];rc0=np.clip((1+C[t,3*g+2])/2,0,.7);pk0=np.sqrt(max(1,5*(1+C[t,3*g+1])));sat0=295+10*C[t,3*g];flow0=air*pk0*np.maximum(.1,(C[t,ai[ii]]+1)/2);sp0=min(sat0,rc0*prev+(1-rc0)*prewx[t]);q0=flow0*(sp0-rt);mix0=rc0*ret+(1-rc0)*postwx[t];cost0=flow0.sum()*(max(0,mix0-sat0)/3.5+fanconst*pk0**2*(2-rc0));total0+=cost0
   # Candidate SAT/recirc combinations plus source exactly. Candidate arrays, vectorized.
   sat=np.r_[sweep,sat0];rc=np.r_[rcgrid,rc0];sat,rc=np.meshgrid(sat,rc,indexing='ij');sat=sat.ravel();rc=rc.ravel();sp=np.minimum(sat,rc*prev+(1-rc)*prewx[t]);dt=sp[:,None]-rt
   # Exact same heat into each room if feasible. Where allowed, choose lower flow for vacant rooms.
   flow=np.divide(q0,dt,out=np.full_like(dt,np.nan),where=np.abs(dt)>1e-7)
   relax=np.zeros(len(ii),bool)
   if tr>0:relax=(trueocc[t,ii]==0)if z.get('mode')=='oracle'else vac[t,ii]
   if near>0:relax=relax|((occ[t,ii]<near)&(occ[t,ii]>0))
   if relax.any():flow[:,relax]=np.where(dt[:,relax]<0,np.maximum(0,(1-tr)*flow[:,relax]),flow[:,relax])
   # Physical room capacity and damper floor. Pressure must cover largest requested flow yet permit smallest.
   pk=np.maximum(1,np.nanmax(np.where(relax[None,:],0.,flow),axis=1)/air)
   pk=np.maximum(pk,np.nanmax(np.where(relax[None,:],np.maximum(0,flow),0.),axis=1)/air)
   floor=air*.1*pk[:,None];f=np.where(relax[None,:],np.maximum(floor,flow),flow)
   valid=np.all(np.isfinite(f)&(f>=floor-1e-9)&(f<=air*pk[:,None]+1e-8),axis=1)&(pk<=np.sqrt(10)+1e-8)&(np.sum(f,axis=1)/rho<=20+1e-8)
   meter=rc*ret+(1-rc)*postwx[t];cost=np.sum(f,axis=1)*(np.maximum(0,meter-sat)/3.5+fanconst*pk**2*(2-rc));cost=np.where(valid,cost,np.inf);k=int(np.argmin(cost));
   if cost[k]<cost0-1e-9:
    U[t,3*g]=(sat[k]-295)/10;U[t,3*g+1]=pk[k]**2/5-1;U[t,3*g+2]=2*rc[k]-1;U[t,ai[ii]]=2*f[k]/(air*pk[k])-1;total1+=cost[k];nchange+=1;maxq=max(maxq,float(np.max(abs(f[k]*dt[k]-q0))))
   else:total1+=cost0
 out.append(dict(id=z['id'],mode='raw_plan',plan_mode=z.get('mode','score_inferred'),raw_c=np.clip(U,-1,1).astype(np.float32).tolist(),raw_d=V.tolist(),settings=z));re=dict(id=z['id'],pred_meter_KWh_before=total0/12,pred_meter_KWh_after=total1/12,AHU_changes=nchange,max_room_service_diff_kW=maxq,settings=z);receipts.append(re);print(json.dumps(re),flush=True)
 Path(a.out).write_text(json.dumps(out));Path(a.out+'.receipt.json').write_text(json.dumps(receipts,indent=2))
