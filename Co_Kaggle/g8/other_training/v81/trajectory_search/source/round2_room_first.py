"""Room-first macro candidate controller in the exact reduced thermal model.
For each shared AHU mode, solve room-specific required airflow via active set,
then choose the cheapest cost/comfort/retained-state combination. Opens room
dampers before raising shared pressure; tests SAT and OFF alternatives.
All results are retrospective proxy trajectories pending true simulator replay.
"""
import argparse,json,time,sys
from pathlib import Path
import numpy as np
from numba import njit
import round2_proxy as p
r=Path(__file__).parent.resolve();R=p.R;N=p.N;groups=p.groups;ahi=p.ahi;ai=p.ai;G=p.G;I=p.I;CM=p.CM;BM=p.BM;decay=p.decay;aw=p.aw;air=p.air;rho=p.rho;fanconst=p.fanconst;prewx=p.prewx;postwx=p.postwx;init=p.init;w=p.w;upper=p.upper;lower=p.lower
GG=np.stack([G[np.ix_(ix,ix)]for ix in groups]);I10=np.eye(10)
@njit(cache=True)
def fit_rooms(F,mat,sup,pk,tar,iterations):
 fmin=.1*air*pk;fmax=air*pk;status=np.zeros(10,np.int64);q=np.zeros(10);T=F.copy();flow=np.full(10,fmin)
 for it in range(iterations):
  M=np.empty((10,10));b=np.empty(10)
  for i in range(10):
   if status[i]==1:M[i]=mat[i];b[i]=tar[i]-F[i]
   else:
    f=fmax if status[i]==2 else fmin
    M[i]=I10[i]+f*mat[i];b[i]=f*(sup-F[i])
  q=np.linalg.solve(M,b);T=F+mat@q;changed=False
  for i in range(10):
   if status[i]==1:
    den=sup-T[i];f=q[i]/den if abs(den)>1e-8 else fmax
    if f<fmin-1e-9:status[i]=0;changed=True
    elif f>fmax+1e-9 or sup>=tar[i]-.00001:status[i]=2 if sup<tar[i] else 0;changed=True
   elif status[i]==0 and T[i]>tar[i]+1e-6 and sup<tar[i]-.00001:status[i]=1;changed=True
   elif status[i]==2 and T[i]<tar[i]-1e-6:status[i]=1;changed=True
  if not changed:break
 for i in range(10):
  if status[i]==1:
   flow[i]=min(fmax,max(fmin,q[i]/(sup-T[i]))) if abs(sup-T[i])>1e-8 else fmin
  elif status[i]==2:flow[i]=fmax
  else:flow[i]=fmin
 # End state exact after any active-set clipping.
 T=np.linalg.solve(I10+mat*flow.reshape(1,10),F+mat@(flow*sup));q=flow*(sup-T)
 return T,q,flow
@njit(cache=True)
def local_score(T,q,flow,sa,pk,rc,g,t,weight,tar,soon,refT,pen_future,retained,comfort_mult):
 ret=0.;sf=0.;val=0.
 for k in range(10):
  i=groups[g,k];ret+=aw[g,i]*T[k];sf+=flow[k];dev=max(0.,T[k]-upper[t],lower[t]-T[k]);val+=.6*weight[t,i]*comfort_mult*(dev/5. if dev<=5. else 1.+((dev-5.)/5.)**2)
  if soon[t,i]>0:
   # Penalty only for missed planned readiness, with optional credit for a
   # modest cooler state where near-term demand exists.
   val+=pen_future*soon[t,i]*max(0.,T[k]-tar[k]);val+=retained*soon[t,i]*max(-.4,T[k]-refT[t,i])
 mix=rc*ret+(1-rc)*postwx[t];cost=w[t]/12.*sf*(max(0.,mix-sa)/3.5+fanconst*pk*pk*(2-rc));return cost+val
@njit(cache=True)
def run_policy(T0,Q0,C0,D0,targets,soon,weight,menu,passes,pen_future,retained,comfort_mult,room_only,allow_off,freeze_run,iterations):
 C=C0.copy();D=D0.copy();state=np.zeros(len(decay));prev=init.copy();states=np.empty((N,R));ntrial=0
 for t in range(N):
  state=decay*state;free=T0[t]+CM@state-G@Q0[t];q=Q0[t].copy();af=np.zeros(R);sup=np.zeros(3);sas=np.zeros(3);pks=np.zeros(3);rcs=np.zeros(3);runs=np.zeros(3,np.int64)
  # Coordinate passes account for the small but nonzero room-to-room coupling
  # across AHUs. Every candidate uses the exact common pressure and SAT.
  for repeat in range(passes):
   for gg in range(3):
    g=(gg+t)%3;ii=groups[g];mat=GG[g];Fg=free[ii]+G[ii,:]@q-mat@q[ii];tar=targets[t,ii]
    ret=aw[g]@prev;best=1e30;bestq=q[ii].copy();bestf=np.zeros(10);bestsa=305.;bestpk=1.;bestrc=.7;beston=0
    if allow_off and (not freeze_run or D0[t,g]==0):
     T=Fg.copy();qoff=np.zeros(10);offscore=local_score(T,qoff,qoff,305.,1.,.7,g,t,weight,tar,soon,T0,pen_future,retained,comfort_mult);best=offscore;bestq=qoff
    if not freeze_run or D0[t,g]>0:
     for m0 in range(len(menu)+1):
      if m0==len(menu):sa=295+10*C0[t,3*g];pk=np.sqrt(max(1.,5*(1+C0[t,3*g+1])));rc=min(.7,max(0.,(1+C0[t,3*g+2])/2))
      else:
       if room_only:continue
       sa=menu[m0,0];pk=menu[m0,1];rc=menu[m0,2]
      if room_only and D0[t,g]==0:continue
      mix=rc*ret+(1-rc)*prewx[t];supply=min(sa,mix);T,q1,f=fit_rooms(Fg,mat,supply,pk,tar,iterations);val=local_score(T,q1,f,sa,pk,rc,g,t,weight,tar,soon,T0,pen_future,retained,comfort_mult);ntrial+=1
      if val<best-1e-12:best=val;bestq=q1;bestf=f;bestsa=sa;bestpk=pk;bestrc=rc;beston=1
    q[ii]=bestq;af[ii]=bestf;sas[g]=bestsa;pks[g]=bestpk;rcs[g]=bestrc;runs[g]=beston;sup[g]=min(bestsa,bestrc*ret+(1-bestrc)*prewx[t]);
  # Full exact model after coordinating all AHUs; legal commands retained.
  T=np.linalg.solve(I+G*af.reshape(1,R),free+G@(af*sup[ahi]));q=af*(sup[ahi]-T);state+=BM@(q-Q0[t]);prev=T;states[t]=T
  for g in range(3):
   D[t,g]=runs[g];C[t,3*g]=(sas[g]-295)/10;C[t,3*g+1]=pks[g]**2/5.-1;C[t,3*g+2]=2*rcs[g]-1
   for k in range(10):
    i=groups[g,k];C[t,ai[i]]=2*af[i]/(air*pks[g])-1 if runs[g] else -1.
 return C,D,states,ntrial

if __name__=='__main__':
 pa=argparse.ArgumentParser();pa.add_argument('--settings',required=True);pa.add_argument('--out',required=True);pa.add_argument('--deadline',type=float,required=True);a=pa.parse_args();out=[];receipts=[]
 for z in json.load(open(a.settings)):
  if time.time()>a.deadline-240:break
  st=time.monotonic();T0,C0,D0,Q0,gasE,gasC=p.get_anchor(z['source']);occupation=p.CO>0 if z['mode']=='oracle'else p.scoreocc;weight=p.weights if z['mode']=='oracle'else p.scorew
  # Future arrival lead time only allowed in this retrospective experiment.
  wait=np.full((N,R),999,int)
  for t in range(N-1,-1,-1):wait[t]=np.where(occupation[t],0,np.minimum(999,wait[t+1]+1)if t+1<N else 999)
  lead=z.get('lead',3);ramp=z.get('ramp',.35);margin=z.get('margin',.02);vac=z.get('vac',5.);tar=np.where(wait<=lead,np.minimum(297+vac,upper[:,None]-margin+ramp*wait),297+vac);tar=np.where(occupation,upper[:,None]-margin,tar)
  # Optional prior trajectory-aware target: only protect previous occupied
  # comfort; let vacancy temperature naturally rise up to broader bounds.
  if z.get('preserve_source',False):tar=np.where(occupation,np.minimum(tar,T0+z.get('source_offset',.01)),tar)
  soon=np.where(wait<=lead,np.exp(-wait/np.maximum(1.,lead)),0.);soon=np.where(occupation,np.maximum(soon,.5),soon)
  sats=z.get('sat_values',[285,286,287,288,289,290,291,292,293,294,295,296,297,299,301]);ps=z.get('pressure_values',[200,250,350,500,700,1000,1500,2000]);rcs=z.get('recirc_values',[.7]);menu=[]
  for sa in sats:
   for pr in ps:
    if pr>200 and sa not in [285,287,289,292,295]:continue
    for rc in rcs:menu.append([sa,np.sqrt(pr/200.),rc])
  menu=np.asarray(menu,float);C,D,T,ntrial=run_policy(T0,Q0,C0,D0,tar,soon,np.ascontiguousarray(weight),menu,z.get('passes',1),z.get('future_penalty',.02),z.get('retained',0.),z.get('comfort_mult',2.),z.get('room_only',False),z.get('allow_off',True),z.get('freeze_run',False),z.get('active_iterations',5));C=np.clip(C,-1,1).astype(np.float32);loss,tt,state=p.replay(C.astype(np.float64),D,T0,Q0,p.weights,gasE,gasC);score=dict(id=z['id'],proxy_loss=float(loss[:,0].mean()),energy=float(loss[:,1].mean()),carbon=float(loss[:,2].mean()),comfort=float(loss[:,3].mean()),peak=float(loss[:,6].max()),candidate_combinations=int(ntrial),changed=int(np.count_nonzero(np.any(C!=C0,axis=1)|np.any(D!=D0,axis=1))),anchor_consistency=float(np.max(abs(T-tt))),seconds=time.monotonic()-st,settings=z);receipts.append(score);print(json.dumps(score),flush=True);out.append(dict(id=z['id'],mode='raw_plan',plan_mode=z['mode'],raw_c=C.tolist(),raw_d=D.tolist(),settings=z,target=np.round(tt,5).tolist()));Path(a.out).write_text(json.dumps(out));Path(a.out+'.receipt.json').write_text(json.dumps(receipts,indent=2))
