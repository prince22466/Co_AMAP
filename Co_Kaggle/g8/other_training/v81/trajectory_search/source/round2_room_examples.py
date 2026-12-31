"""Illustrative same-state room-vs-AHU action menu using exact G0 response.
No claim that a single-step saving survives later intervals. Actual full
trajectory ablations separately supplied."""
import json,numpy as np
import round2_proxy as p
r=p.r;T,C,D,Q,gasE,gasC=p.get_anchor('V81');P=np.vstack([p.init,T[:-1]]);rows=[]
# pick exact reference states with sparse group occupancy and actual cooling.
for t in range(p.N):
 for g,ix in enumerate(p.groups):
  oc=p.CO[t,ix]>0;count=int(oc.sum())
  if D[t,g]!=1 or not 1<=count<=4 or np.any(T[t,ix][oc]>p.upper[t]+.01)or np.any(T[t,ix][oc]<p.lower[t]-.01):continue
  q=Q[t,ix];flow=p.air*np.sqrt(max(1,5*(1+C[t,3*g+1])))*np.maximum(.1,(C[t,p.ai[ix]]+1)/2)
  sa=295+10*C[t,3*g];rc=np.clip((1+C[t,3*g+2])/2,0,.7);pk=np.sqrt(max(1,5*(1+C[t,3*g+1])));ret=np.dot(p.aw[g],T[t]);meter=flow.sum()*(max(0,rc*ret+(1-rc)*p.postwx[t]-sa)/3.5+p.fanconst*pk*pk*(2-rc))/12
  rows.append((t,g,count,meter))
rows=sorted(rows,key=lambda x:-x[3])[:18];allout=[]
for t,g,count,reference in rows:
 ix=p.groups[g];oc=p.CO[t,ix]>0;GG=p.G[np.ix_(ix,ix)];F=T[t,ix]-GG@Q[t,ix];prev=np.dot(p.aw[g],P[t]);sa0=295+10*C[t,3*g];rc0=np.clip((1+C[t,3*g+2])/2,0,.7);pk0=np.sqrt(max(1,5*(1+C[t,3*g+1])));opts=[]
 for sa,pk,rc in [(sa0,pk0,rc0)]+[(s,np.sqrt(pr/200.),rc0)for s in np.arange(285,300.001,.25)for pr in (200,250,350,500,700,1000,1500,2000)]:
  S=min(sa,rc*prev+(1-rc)*p.prewx[t]);fmin=.1*p.air*pk;fmax=p.air*pk;tar=np.where(oc,p.upper[t]-.005,305.);status=np.zeros(10,int)
  for _ in range(8):
   M=np.empty((10,10));b=np.empty(10)
   for i in range(10):
    if status[i]==1:M[i]=GG[i];b[i]=tar[i]-F[i]
    else:
     flow=fmax if status[i]==2 else fmin;M[i]=np.eye(10)[i]+flow*GG[i];b[i]=flow*(S-F[i])
   q=np.linalg.solve(M,b);ti=F+GG@q;old=status.copy()
   for i in range(10):
    if status[i]==1:
     f=q[i]/(S-ti[i])if abs(S-ti[i])>1e-8 else fmax
     if f<fmin:status[i]=0
     elif f>fmax:status[i]=2
    elif status[i]==0 and ti[i]>tar[i]+1e-6 and S<tar[i]:status[i]=1
    elif status[i]==2 and ti[i]<tar[i]-1e-6:status[i]=1
   if np.array_equal(old,status):break
  flow=np.where(status==0,fmin,np.where(status==2,fmax,np.clip(np.divide(q,S-ti,out=np.full(10,fmin),where=np.abs(S-ti)>1e-8),fmin,fmax)));temp=np.linalg.solve(np.eye(10)+GG*flow[None,:],F+GG@(flow*S));
  if np.any(temp[oc]>p.upper[t]+1e-5)or np.any(temp[oc]<p.lower[t]-1e-5):continue
  mix=rc*(np.dot(p.aw[g,ix],temp))+(1-rc)*p.postwx[t];cost=flow.sum()*(max(0,mix-sa)/3.5+p.fanconst*pk**2*(2-rc))/12
  opts.append(dict(SAT_K=float(sa),pressure_Pa=float(pk**2*200),recirc=float(rc),kWh=float(cost),room_dampers_pct=(100*flow/(p.air*pk)).tolist(),room_temperature_K=temp.tolist(),occupied_min_K=float(temp[oc].min()),occupied_max_K=float(temp[oc].max()),rooms=[p.names[i]for i in ix]))
 if not opts:continue
 best=min(opts,key=lambda x:x['kWh']);same_ahu=opts[0] if abs(opts[0]['SAT_K']-sa0)<1e-8 and abs(opts[0]['pressure_Pa']-pk0**2*200)<1e-8 else None
 orig=dict(SAT_K=float(sa0),pressure_Pa=float(pk0**2*200),kWh=float(reference),room_dampers_pct=(100*np.maximum(.1,(C[t,p.ai[ix]]+1)/2)).tolist(),room_temperature_K=T[t,ix].tolist(),occupied_min_K=float(T[t,ix][oc].min()),occupied_max_K=float(T[t,ix][oc].max()))
 allout.append(dict(step=t,timestamp=p.B[t]['timestamp'],ahu=g+1,occupied_rooms=[p.names[i]for i in ix[oc]],baseline=orig,room_only=same_ahu,joint=best,saving_pct=100*(1-best['kWh']/reference)))
allout=sorted(allout,key=lambda q:-q['saving_pct']);(r/'round2_room_examples.json').write_text(json.dumps(allout,indent=2));print(json.dumps(allout[:1],indent=2))
