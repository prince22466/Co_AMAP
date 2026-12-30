import json,csv
from pathlib import Path
import numpy as np,pandas as pd
r=Path(__file__).parent;root=r.parent;m=json.load(open(root/'delayed/meta.json'));rec=json.load(open(root/'occupancy_return/episodes/singapore7/receipt.json'));names=sorted('room_'+str(i+1)for i in range(30));ai=np.array([m['zone_action_indices'][n.upper().replace('ROOM','VAV')]['supply_air_damper_percentage_command']for n in names]);groups=[np.array([names.index(n)for n in v])for v in m['ahu_zone_assignments'].values()];ahi=np.zeros(30,int)
for i,j in enumerate(groups):ahi[j]=i
order=np.array([rec['room_names'].index(n)for n in names]);xa=np.load(root/'occupancy_return/episodes/singapore7/public_X.npy',mmap_mode='r');area=xa[0,order,rec['room_features'].index('area_cells')].astype(float);area=np.where(np.isfinite(area)&(area>0),area,1.);aw=np.zeros((3,30))
for j,ii in enumerate(groups):aw[j,ii]=area[ii]/area[ii].sum()
N=864;air=rec['thermal_constants']['AIR'];B=[json.loads(l)for l in open(root/'delayed/results/baseline.jsonl')][:N+3];times=pd.to_datetime([q['timestamp']for q in B[:N]],utc=True);w=pd.read_csv(root/'repo/Co_Kaggle/g8/competition_material/Data/smart_buildings/weather/csv/singapore.csv');tw=pd.to_datetime(w.Time,utc=True).astype('int64').to_numpy();temp=w.TempF.to_numpy();prewx=273.15+(np.interp((times-pd.Timedelta(minutes=5)).astype('int64'),tw,temp)-32)*5/9
O=np.array([q['public_obs']for q in B]);init=295+5*O[1,m['zone_temp_indices']];
def qget(rows):
 T=np.array([q['room_temp']for q in rows]);P=np.vstack([init,T[:-1]]);C=np.array([q['action']['continuous_action']for q in rows],np.float64);D=np.array([q['action']['discrete_action']for q in rows],np.int32);rc=np.clip((1+C[:,[2,5,8]])/2,0,.7);pk=np.sqrt(np.maximum(1,5*(1+C[:,[1,4,7]])));sat=np.minimum(295+10*C[:,[0,3,6]],rc*(P@aw.T)+(1-rc)*prewx[:,None]);A=air*pk[:,ahi]*np.maximum(.1,(C[:,ai]+1)/2)*D[:,:3][:,ahi];return T,A*(sat[:,ahi]-T)
P=np.load(r/'round2_phys_rom.npz');a=P['decay'];b=P['B'];c=P['C'];Y=np.load(r/'impulse_fit.npz');G=Y['G'];HH=Y['H'];taus=Y['taus'];decay=1-1/taus[:,None]
rows=list(csv.DictReader(open(r/'all_trajectories.csv')));top=[q['path'] for q in rows[::max(1,len(rows)//25)]]+['gradient_final_trials/gradient_final_score_m0.025','gradient_last_trials/gradient_last_score','gradient_trials/gradient_oracle_m0.02_tr0.18']
out=[]
for ref,refpath in [('V81',None),('best','gradient_final_trials/gradient_final_score_m0.025')]:
 R,Q=qget(B[:N] if refpath is None else [json.loads(l)for l in (r/refpath/'trace.jsonl').open()]);
 for name in top:
  if name==refpath:continue
  T,U=qget([json.loads(l)for l in (r/name/'trace.jsonl').open()]);d=U-Q;pred=[];old=[];state=np.zeros(len(a));e=np.zeros((len(taus),30))
  for k in range(N):
   state=a*state+b@d[k];pred.append(c@state);old.append(G@d[k]+np.einsum('rks,ks->r',HH,e));e=decay*e+d[k]/taus[:,None]
  err=np.abs(T-R-np.array(pred));err_old=np.abs(T-R-np.array(old));out.append(dict(ref=ref,arm=name,physical_mae=float(err.mean()),learned_mae=float(err_old.mean()),physical_p95=float(np.quantile(err,.95)),learned_p95=float(np.quantile(err_old,.95))))
 print(ref,'median physical',np.median([q['physical_mae']for q in out if q['ref']==ref]),'learned',np.median([q['learned_mae']for q in out if q['ref']==ref]),flush=True)
(r/'round2_rom_validation.json').write_text(json.dumps(out,indent=2))
