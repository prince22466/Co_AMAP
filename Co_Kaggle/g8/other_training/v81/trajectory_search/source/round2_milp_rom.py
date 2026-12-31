"""Physical reduced-model mixed-integer AHU/room control combinations.
A block MILP chooses independent shared SAT/pressure mode or OFF and q for every
room. Exact linear thermal transfer response, fixed source tariff/return-air
price approximation. Recombine independent AHUs then refine using full ROM.
"""
import argparse,json,sys,time,warnings
from pathlib import Path
import numpy as np,pandas as pd,scipy.sparse as sp
from scipy.fft import rfft,irfft,next_fast_len
from scipy.optimize import milp,Bounds,LinearConstraint
p=argparse.ArgumentParser();p.add_argument('--settings',required=True);p.add_argument('--out',required=True);p.add_argument('--deadline',type=float,required=True);a=p.parse_args();r=Path(__file__).parent.resolve();root=r.parent
m=json.load(open(root/'delayed/meta.json'));rec=json.load(open(root/'occupancy_return/episodes/singapore7/receipt.json'));R=30;N=864;names=sorted('room_'+str(i+1)for i in range(R));ai=np.array([m['zone_action_indices'][n.upper().replace('ROOM','VAV')]['supply_air_damper_percentage_command']for n in names]);groups=[np.array([names.index(n)for n in v])for v in m['ahu_zone_assignments'].values()];ahi=np.zeros(R,int)
for j,ix in enumerate(groups):ahi[ix]=j
order=np.array([rec['room_names'].index(n)for n in names]);xa=np.load(root/'occupancy_return/episodes/singapore7/public_X.npy',mmap_mode='r');area=xa[0,order,rec['room_features'].index('area_cells')].astype(float);area=np.where(np.isfinite(area)&(area>0),area,1.);aw=np.zeros((3,R));
for j,ix in enumerate(groups):aw[j,ix]=area[ix]/area[ix].sum()
air=rec['thermal_constants']['AIR'];rho=rec['thermal_constants']['AIR_RHO_CP'];fanconst=200./(1000*.9*rho)
Z=np.load(r/'round2_phys_rom.npz');A=Z['decay'];BM=Z['B'];CM=Z['C'];L=N+36;F=next_fast_len(N+L);H=np.empty((L,R,R));B0=BM.copy()
for t in range(L):H[t]=CM@B0;B0=A[:,None]*B0
Hf=rfft(H,n=F,axis=0)
def conv(q):return irfft(np.einsum('fij,fj->fi',Hf,rfft(q,n=F,axis=0)),n=F,axis=0)[:L]
B=[json.loads(l)for l in open(root/'delayed/results/baseline.jsonl')][:N+3];obs=np.array([b['public_obs']for b in B],float);init=295+5*obs[1,m['zone_temp_indices']];CO=np.array([b['room_occ']for b in B[:N]],float);times=pd.to_datetime([q['timestamp']for q in B[:N]],utc=True);wdata=pd.read_csv(root/'repo/Co_Kaggle/g8/competition_material/Data/smart_buildings/weather/csv/singapore.csv');tw=pd.to_datetime(wdata.Time,utc=True).astype('int64').to_numpy();temp=wdata.TempF.to_numpy();postwx=273.15+(np.interp(times.astype('int64'),tw,temp)-32)*5/9;prewx=273.15+(np.interp((times-pd.Timedelta(minutes=5)).astype('int64'),tw,temp)-32)*5/9
hh=np.array(times.hour);dd=np.array(times.dayofweek);pr=np.where((dd>=5)|(hh<6)|(hh>=19),.16,np.where(hh<12,.18,.20));ci=np.array([88.19666493,87.79190866,87.87607686,87.83054163,88.00279618,88.19648183,89.70663283,93.97947901,98.85868291,100.7853521,101.3866866,101.7795612,102.5919168,103.4403736,104.1380294,104.7359292,102.0714466,97.04226176,93.57895651,92.46355045,91.72914657,90.69209747,89.76552213,88.99950995])[hh]/1000.;w=.2*pr/(20.*pr+51.25*7.19/293.07107)+.2*ci/(20.*ci+51.25*53.12/293.07107)
qfit=np.load(r/'score_inferred_weights.npz');active=((dd<5)&(hh>=6)&(hh<19))[:,None];upper=np.where(active,297.,298.);lower=np.where(active,294.,289.)
settings=json.load(open(a.settings));pars=[];all_receipts=[]
for z in settings:
 start=time.monotonic();sr=[json.loads(l)for l in (r/z['source']/'trace.jsonl').open()];T0=np.array([x['room_temp']for x in sr]);P0=np.vstack([init,T0[:-1]]);C0=np.array([x['action']['continuous_action']for x in sr]);D0=np.array([x['action']['discrete_action']for x in sr]);rc0=np.clip((1+C0[:,[2,5,8]])/2,0,.7);pk0=np.sqrt(np.maximum(1,5*(1+C0[:,[1,4,7]])));sat0=295+10*C0[:,[0,3,6]];dam0=np.maximum(.1,(C0[:,ai]+1)/2);run0=D0[:,:3].astype(float);mix0=rc0*(P0@aw.T)+(1-rc0)*prewx[:,None];sup0=np.minimum(sat0,mix0);af0=air*pk0[:,ahi]*dam0*run0[:,ahi];Q0=af0*(sup0[:,ahi]-T0)
 if z['mode']=='oracle':occupy=CO>0;weight=np.divide(CO,CO.sum(1,keepdims=True),out=np.zeros_like(CO),where=CO.sum(1,keepdims=True)>0)
 else:
  weight=qfit['weight_fit'].copy();weight=np.where(active,weight,0.);occupy=(weight*np.maximum(1,qfit['headcount'][:,None])>.02)&active;weight=np.where(occupy,weight,0.);weight=np.divide(weight,weight.sum(1,keepdims=True),out=np.zeros_like(weight),where=weight.sum(1,keepdims=True)>0)
 Q=Q0.copy();cmd=C0.copy();D=D0.copy();reports=[];Hlen=int(z.get('block',24));tail=int(z.get('tail',8));margin=z.get('margin',.01);mode_list=np.array(z.get('modes',[[285,200],[289,200],[292,200],[285,350]]),float);K=len(mode_list);pks=np.sqrt(mode_list[:,1]/200.);fmin=.1*air*pks;fmax=air*pks;grouporder=z.get('group_order',[0,1,2]);
 for g in grouporder:
  ii=groups[g];n=len(ii);occg=occupy[:,ii].any(1);near=occg.copy()
  for k in range(1,z.get('prelead',12)+1):near[:-k]|=occg[k:]
  # Region of interest includes source on and a reasonable preconditioning range.
  for st in range(0,N,Hlen):
   if time.time()>a.deadline-180:break
   end=min(N,st+Hlen);h=end-st;ifuse=near[st:end].any()or D0[st:end,g].any()
   if not ifuse:continue
   ht=min(N-st,h+tail);nt=h*n;xn=h*K*n;yn=h*K;sn=ht*n;offT=xn+yn;offS=offT+sn;dim=offS+sn
   idxX=np.arange(xn).reshape(h,K,n);idxY=np.arange(yn).reshape(h,K)+xn;idxT=np.arange(sn).reshape(ht,n)+offT;idxSlack=np.arange(sn).reshape(ht,n)+offS
   # Freeze other AHUs and previous committed q. Remove block's own q to get
   # exact affine temperature offset; response to x=-q is minus H*x.
   baseQ=Q.copy();baseQ[st:end,ii]=0.;F0=(T0+conv(baseQ-Q0)[:N])[st:st+ht,ii];Hblock=np.zeros((ht*n,h*n))
   for t in range(ht):
    for k in range(min(t+1,h)):Hblock[t*n:(t+1)*n,k*n:(k+1)*n]=H[t-k][np.ix_(ii,ii)]
   # x total per room/tick = sum over modes. Dense causal block sparse.
   colX=np.arange(xn).reshape(h,K,n);rep=sp.coo_matrix((np.ones(xn),(np.repeat(np.arange(h),K*n)*n+np.tile(np.arange(n),h*K),np.arange(xn))),shape=(h*n,xn)).tocsr();eq=sp.hstack([sp.csr_matrix(Hblock)@rep,sp.csr_matrix((sn,yn)),sp.eye(sn),sp.csr_matrix((sn,sn))],format='csr')
   rr=[];cc=[];vv=[];lo=[];hi=[]
   def row(items,l=-np.inf,u=np.inf):
    j=len(lo);lo.append(l);hi.append(u)
    for i,v in items:rr.append(j);cc.append(int(i));vv.append(float(v))
   c=np.zeros(dim);lb=np.zeros(dim);ub=np.full(dim,np.inf);integ=np.zeros(dim,int);ub[idxY.ravel()]=1;integ[idxY.ravel()]=1;lb[idxT.ravel()]=285.;ub[idxT.ravel()]=306.;ub[idxSlack.ravel()]=20.
   for t in range(ht):
    tt=st+t
    for k in range(n):
     # Permit slack only for true occupancy or score-inferred occupied room.
     if occupy[tt,ii[k]]:
      row([(idxT[t,k],1),(idxSlack[t,k],-1)],u=float(upper[tt,0]-margin));row([(idxT[t,k],-1),(idxSlack[t,k],-1)],u=float(-lower[tt,0]+margin));c[idxSlack[t,k]]=.12*max(weight[tt,ii[k]],.01)*z.get('slack_weight',5.)
     else:ub[idxSlack[t,k]]=0.
     # Guard future thermal carryover, soft energy charge at block end.
     if t>=h and occupy[tt,ii[k]]:c[idxSlack[t,k]]*=2.
   # Energy proxy anchored to actual return temperatures at source; small
   # extra penalty for pressure/flow incl fan. Cold SAT always below room.
   ret=T0[st:end,ii]@(area[ii]/area[ii].sum());rco=np.full(h,.7);mx=rco*ret+(1-rco)*postwx[st:end]
   for t in range(h):
    row([(j,1.)for j in idxY[t]],u=1.)
    if not near[st+t] and not D0[st+t,g]:ub[idxY[t]]=0.
    for k in range(K):
     sat=mode_list[k,0];M=50.;unit=(np.maximum(0,mx[t]-sat)/3.5+fanconst*pks[k]**2*(2-rco[t]))/np.maximum(1.,T0[st+t,ii]-sat)*w[st+t]/12.
     c[idxX[t,k]]=unit
     for ri in range(n):
      ix=idxX[t,k,ri];iy=idxY[t,k];it=idxT[t,ri]
      row([(ix,1),(iy,-M)],u=0.)
      # x=positive cooling, fmin*(T-S)<=x<=fmax*(T-S) when selected.
      row([(ix,1),(it,-fmax[k]),(iy,M)],u=M-fmax[k]*sat)
      row([(ix,-1),(it,fmin[k]),(iy,M)],u=M+fmin[k]*sat)
   mat=sp.vstack([eq,sp.coo_matrix((vv,(rr,cc)),shape=(len(lo),dim)).tocsr()],format='csr');l=np.r_[F0.ravel(),lo];u=np.r_[F0.ravel(),hi]
   try:
    with warnings.catch_warnings():
     warnings.simplefilter('ignore');res=milp(c,integrality=integ,bounds=Bounds(lb,ub),constraints=LinearConstraint(mat,l,u),options={'time_limit':float(z.get('solve_seconds',2.)),'mip_rel_gap':float(z.get('mip_gap',.015)),'presolve':True,'threads':1})
   except Exception as e:print('ERROR',g,st,str(e),flush=True);continue
   if res.x is None or not np.isfinite(res.x).all() or np.max(np.abs(res.x[idxY]-np.rint(res.x[idxY])))>1e-4:
    reports.append(dict(g=g,step=st,status='fallback',solver_status=int(res.status)));continue
   x=res.x[idxX];ys=res.x[idxY];pred=res.x[idxT];slack=res.x[idxSlack];
   # Compare approximate objective vs incumbent source same q window. Reject
   # obviously worse/unsafe incumbents rather than accept arbitrary MIP timeout.
   orig_q=-Q0[st:end,ii];orig_meter=np.maximum(0,rc0[st:end,g]*ret+(1-rc0[st:end,g])*postwx[st:end]-sat0[st:end,g])/3.5+fanconst*pk0[st:end,g]**2*(2-rc0[st:end,g]);orig_cost=float(np.sum(w[st:end]/12*orig_meter*af0[st:end,ii].sum(1)));cost=float(res.fun)
   if cost>orig_cost*1.025+.0002 or np.max(slack)>.03:
    reports.append(dict(g=g,step=st,status='rejected',solver_status=int(res.status),cost=cost,reference=orig_cost,peak_slack=float(slack.max())));continue
   Q[st:end,ii]=-x.sum(1);D[st:end,g]=np.rint(ys.sum(1)).astype(int)
   for t in range(h):
    if D[st+t,g]==0:cmd[st+t,ai[ii]]=-1;cmd[st+t,3*g:3*g+3]=[1,-1,.4];continue
    k=int(np.argmax(ys[t]));sset=mode_list[k,0];pk=pks[k];cmd[st+t,3*g:3*g+3]=[(sset-295)/10,pk**2/5-1,.4];flow=np.divide(x[t,k],pred[t]-sset,out=np.full(n,fmin[k]),where=np.abs(pred[t]-sset)>1e-8);cmd[st+t,ai[ii]]=2*np.clip(flow/(air*pk),.1,1)-1
   reports.append(dict(g=g,step=st,status='selected',solver_status=int(res.status),cost=cost,reference=orig_cost,peak_slack=float(slack.max()),on=int(D[st:end,g].sum()),dual_bound=None if getattr(res,'mip_dual_bound',None)is None else float(res.mip_dual_bound)))
   print(z['id'],g,st,'selected',res.status,'loss',round(cost,7),'ref',round(orig_cost,7),'on',int(D[st:end,g].sum()),flush=True)
  if time.time()>a.deadline-180:break
 par=dict(id=z['id'],mode='raw_plan',plan_mode=z['mode'],raw_c=np.clip(cmd,-1,1).astype(np.float32).tolist(),raw_d=D.tolist(),settings=z);pars.append(par);rr=dict(id=z['id'],reports=reports,selected=sum(q['status']=='selected'for q in reports),rejected=sum(q['status']=='rejected'for q in reports),fallback=sum(q['status']=='fallback'for q in reports),on_change=int(np.count_nonzero(D[:,:3]!=D0[:,:3])),seconds=time.monotonic()-start);all_receipts.append(rr);print('FINAL',json.dumps({k:v for k,v in rr.items()if k!='reports'}),flush=True);Path(a.out).write_text(json.dumps(pars));Path(a.out+'.receipt.json').write_text(json.dumps(all_receipts,indent=2))
