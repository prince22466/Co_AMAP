"""Fast physical ROM replay of legal full command trajectories.
Measured anchor and exact public scenario heat transfer, tariff and equipment.
Proxy is retrospective; only untouched simulator replay certifies a score.
"""
import argparse,json,sys,time
from pathlib import Path
import numpy as np,pandas as pd
from numba import njit
r=Path(__file__).parent.resolve();root=r.parent
m=json.load(open(root/'delayed/meta.json'));rec=json.load(open(root/'occupancy_return/episodes/singapore7/receipt.json'));R=30;N=864;names=sorted('room_'+str(i+1)for i in range(R));ai=np.array([m['zone_action_indices'][n.upper().replace('ROOM','VAV')]['supply_air_damper_percentage_command']for n in names],np.int64);groups=np.array([np.array([names.index(n)for n in v])for v in m['ahu_zone_assignments'].values()],np.int64);ahi=np.zeros(R,np.int64)
for j,ix in enumerate(groups):ahi[ix]=j
order=np.array([rec['room_names'].index(n)for n in names]);xa=np.load(root/'occupancy_return/episodes/singapore7/public_X.npy',mmap_mode='r');area=xa[0,order,rec['room_features'].index('area_cells')].astype(float);area=np.where(np.isfinite(area)&(area>0),area,1.);aw=np.zeros((3,R));J=np.zeros((3,R));J[ahi,np.arange(R)]=1
for j,ix in enumerate(groups):aw[j,ix]=area[ix]/area[ix].sum()
air=rec['thermal_constants']['AIR'];rho=rec['thermal_constants']['AIR_RHO_CP'];fanconst=200./(1000*.9*rho)
Z=np.load(r/'round2_phys_rom.npz');decay=np.ascontiguousarray(Z['decay']);BM=np.ascontiguousarray(Z['B']);CM=np.ascontiguousarray(Z['C']);G=np.ascontiguousarray(Z['G']);I=np.eye(R);nm=len(decay)
B=[json.loads(l)for l in open(root/'delayed/results/baseline.jsonl')][:N+3];obs=np.array([b['public_obs']for b in B],float);init=295+5*obs[1,m['zone_temp_indices']];CO=np.array([b['room_occ']for b in B[:N]],float)
times=pd.to_datetime([q['timestamp']for q in B[:N]],utc=True);wdata=pd.read_csv(root/'repo/Co_Kaggle/g8/competition_material/Data/smart_buildings/weather/csv/singapore.csv');tw=pd.to_datetime(wdata.Time,utc=True).astype('int64').to_numpy();temp=wdata.TempF.to_numpy();postwx=273.15+(np.interp(times.astype('int64'),tw,temp)-32)*5/9;prewx=273.15+(np.interp((times-pd.Timedelta(minutes=5)).astype('int64'),tw,temp)-32)*5/9
hh=np.array(times.hour);dd=np.array(times.dayofweek);pr=np.where((dd>=5)|(hh<6)|(hh>=19),.16,np.where(hh<12,.18,.20));ci=np.array([88.19666493,87.79190866,87.87607686,87.83054163,88.00279618,88.19648183,89.70663283,93.97947901,98.85868291,100.7853521,101.3866866,101.7795612,102.5919168,103.4403736,104.1380294,104.7359292,102.0714466,97.04226176,93.57895651,92.46355045,91.72914657,90.69209747,89.76552213,88.99950995])[hh]/1000.
we=.2*pr/(20.*pr+51.25*7.19/293.07107);wc=.2*ci/(20.*ci+51.25*53.12/293.07107);w=we+wc
qfit=np.load(r/'score_inferred_weights.npz');active=((dd<5)&(hh>=6)&(hh<19))[:,None];upper=np.where(active,297.,298.)[:,0];lower=np.where(active,294.,289.)[:,0];weights=np.divide(CO,CO.sum(1,keepdims=True),out=np.zeros_like(CO),where=CO.sum(1,keepdims=True)>0);scoreocc=(qfit['weight_fit']*qfit['headcount'][:,None]>.02)&active;scorew=np.where(scoreocc,qfit['weight_fit'],0.);scorew=np.divide(scorew,scorew.sum(1,keepdims=True),out=np.zeros_like(scorew),where=scorew.sum(1,keepdims=True)>0)
def source_rows(src):return B[:N] if src=='V81'else [json.loads(l)for l in (r/src/'trace.jsonl').open()]
def unpack(rows):
 T=np.array([x['room_temp']for x in rows]);C=np.array([x['action']['continuous_action']for x in rows],np.float64);D=np.array([x['action']['discrete_action']for x in rows],np.int32);return T,C,D

def physical_q(T,C,D):
 P=np.vstack([init,T[:-1]]);rc=np.clip((1+C[:,[2,5,8]])/2,0,.7);pk=np.sqrt(np.maximum(1,5*(1+C[:,[1,4,7]])));sat=295+10*C[:,[0,3,6]];dam=np.maximum(.1,(C[:,ai]+1)/2);run=D[:,:3].astype(float);mix=rc*(P@aw.T)+(1-rc)*prewx[:,None];sup=np.minimum(sat,mix);af=air*pk[:,ahi]*dam*run[:,ahi]
 for j,ix in enumerate(groups):af[:,ix]*=np.minimum(1.,20*rho/np.maximum(1e-12,af[:,ix].sum(1)))[:,None]
 postmix=rc*(T@aw.T)+(1-rc)*postwx[:,None];fan=np.sum(af*fanconst*pk[:,ahi]**2*(2-rc[:,ahi]),axis=1)/12;ch=np.sum(af*np.maximum(0,postmix[:,ahi]-sat[:,ahi])/3.5,axis=1)/12;return af*(sup[:,ahi]-T),fan,ch

def get_anchor(src):
 rows=source_rows(src);T,C,D=unpack(rows);Q,fan,ch=physical_q(T,C,D);actual=np.array([[x[k]for k in ('energy','carbon')]for x in rows]);gasE=actual[:,0]-we*(fan+ch);gasC=actual[:,1]-wc*(fan+ch);return T,C,D,Q,gasE,gasC

@njit(cache=True)
def replay(C,D,T0,Q0,weight,gasE,gasC):
 Ts=np.zeros((N,R));loss=np.zeros((N,7));state=np.zeros(nm);prev=init.copy()
 for t in range(N):
  rc=np.zeros(3);pk=np.zeros(3);sa=np.zeros(3);sup=np.zeros(3);af=np.zeros(R)
  for g in range(3):
   rc[g]=min(.7,max(0.,(1+C[t,3*g+2])/2));pk[g]=np.sqrt(max(1.,5*(1+C[t,3*g+1])));sa[g]=295+10*C[t,3*g];mix=rc[g]*(aw[g]@prev)+(1-rc[g])*prewx[t];sup[g]=min(sa[g],mix);total=0.
   for k in range(10):
    i=groups[g,k];af[i]=air*pk[g]*max(.1,(C[t,ai[i]]+1)/2)*D[t,g];total+=af[i]
   if total>20*rho:
    for k in range(10):af[groups[g,k]]*=20*rho/total
  state=decay*state;free=T0[t]+CM@state-G@Q0[t];temp=np.linalg.solve(I+G*af.reshape(1,R),free+G@(af*sup[ahi]));q=af*(sup[ahi]-temp);state+=BM@(q-Q0[t]);Ts[t]=temp;prev=temp
  fan=0.;ch=0.;dis=0.;peak=0.
  for g in range(3):
   postmix=rc[g]*(aw[g]@temp)+(1-rc[g])*postwx[t]
   for k in range(10):
    i=groups[g,k];fan+=af[i]*fanconst*pk[g]**2*(2-rc[g])/12.;ch+=af[i]*max(0.,postmix-sa[g])/3.5/12.
    dev=max(0.,temp[i]-upper[t],lower[t]-temp[i]);dis+=.6*weight[t,i]*(dev/5. if dev<=5. else 1.+((dev-5.)/5.)**2)
    if weight[t,i]>0:peak=max(peak,dev)
  en=(fan+ch)*we[t]+gasE[t];car=(fan+ch)*wc[t]+gasC[t];loss[t,0]=en+car+dis;loss[t,1]=en;loss[t,2]=car;loss[t,3]=dis;loss[t,4]=fan;loss[t,5]=ch;loss[t,6]=peak
 return loss,Ts,state

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--anchor',default='V81');p.add_argument('--validate',action='store_true');p.add_argument('--plans',nargs='*');p.add_argument('--out',required=True);a=p.parse_args();T0,C0,D0,Q0,gasE,gasC=get_anchor(a.anchor);out=[]
 if a.validate:
  import csv
  rows=list(csv.DictReader(open(r/'all_trajectories.csv')));paths=[q['path']for q in rows[::max(1,len(rows)//25)]]+['round2_fft_corrected_0_trials/round2_fft_corrected_score_inferred']
  for name in paths:
   rr=source_rows(name);T,C,D=unpack(rr);meas=np.array([x['total']for x in rr]);s=time.monotonic();loss,pred,st=replay(C,D,T0,Q0,weights,gasE,gasC);x=dict(arm=name,predicted=float(loss[:,0].mean()),actual=float(meas.mean()),mean_abs_error=float(np.mean(abs(loss[:,0]-meas))),mean_temp_abs_error=float(np.mean(abs(pred-T))),seconds=time.monotonic()-s);out.append(x);print(json.dumps(x),flush=True)
 if a.plans:
  for f in a.plans:
   for z in json.load(open(f)):
    C=np.asarray(z['raw_c'],np.float64);D=np.asarray(z['raw_d'],np.int32);loss,T,st=replay(C,D,T0,Q0,weights,gasE,gasC);q=dict(id=z['id'],plan=str(f),proxy_loss=float(loss[:,0].mean()),energy=float(loss[:,1].mean()),carbon=float(loss[:,2].mean()),comfort=float(loss[:,3].mean()),peak=float(loss[:,6].max()),fan=float(loss[:,4].sum()),chiller=float(loss[:,5].sum()));out.append(q);print(json.dumps(q),flush=True)
 Path(a.out).write_text(json.dumps(out,indent=2))
