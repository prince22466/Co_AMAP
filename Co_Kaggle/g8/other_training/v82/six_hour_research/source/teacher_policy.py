"""Generate room/AHU service proposals learned from factual retrospective
trajectory distributions. Physical and uncertainty gates preserve native
safety. Live model gets only public observation and prior chosen commands.
"""
TEACHER_FRAME=None
class TransferPolicy(TransferPolicy):
 def get_action(self,obs):
  global TEACHER_FRAME
  if not hasattr(self,'_teacher_stream'):
   self._teacher_stream=TeacherStream(self.baseline,self.actor._decode_time);self._teacher_prev=None
  try:TEACHER_FRAME=self._teacher_stream.frame(obs,self._teacher_prev)
  except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError,MemoryError,AssertionError):TEACHER_FRAME=None
  try:res=super().get_action(obs)
  finally:TEACHER_FRAME=None
  self._teacher_prev={k:v.copy()for k,v in res.items()}
  return res

def _teacher_service(a,u,out,x,demand,lower,low,high,c,d,base,flush):
    cfg=globals().get('TEACHER_CONFIG',{});frame=globals().get('TEACHER_FRAME');models=globals().get('TEACHER_MODELS')
    if not cfg or frame is None or models is None:return base
    z=context(a,u,out,x,demand,lower,low,high,c,d,base,flush)
    if z is None:return base
    if cfg.get('close_only',False) and getattr(a,'_r3_phase',None)!='close':return base
    F,g,m,sig,p,air,ret,r0,s0,pk0,S0,T0=(z[k]for k in ('F','g','m','sig','p','air','ret','r0','s0','pk0','S0','T0'))
    lo,hi=a.baseline.comfort;n=len(x);sl=z['sl'];uid=a._ahu_index(u)
    xx=frame['X'][sl];gx=frame['G'][uid:uid+1]
    if xx.shape!=(n,int(models[2]['features']))or gx.shape[1]!=int(models[2]['group_features']):return base
    pred=np.clip(models[0].predict(xx),0,2.)*a.AIR*max(1.,hi-285.)
    ss_pred=285+20*float(np.clip(models[1].predict(gx)[0],0,1))
    q0=np.maximum(0.,air*(T0-S0))
    mix=float(cfg.get('mix',.45));q=(1-mix)*q0+mix*pred
    cap=z['cap'];rmax=z['rmax'];pmin=z['pmin'];dmin=z['dmin']
    robust=np.maximum(.018,float(cfg.get('sigma_mult',1.0))*sig)
    warm=np.maximum(0.,float(cfg.get('relax_K',.35)))*np.clip((float(cfg.get('pmax',.3))-p)/max(.01,float(cfg.get('pmax',.3))),0,1)
    if not a.ctx_now:warm=np.minimum(warm,.12)
    if not cfg.get('allow_reserve',False):q=np.minimum(q0,q)
    maxhot=np.maximum(T0,hi+warm-robust)
    if not a.ctx_now:
      # Before occupant arrival, preserve a readily recoverable bound
      # relative to the incumbent; no teacher's exact prior action.
      maxhot=np.minimum(maxhot,T0+float(cfg.get('opening_delta',.12)))
    goal=np.clip(F-g*q,np.minimum(T0,lo+.02),maxhot)
    q=np.maximum(0.,(F-goal)/g)
    if np.max(abs(q-q0))<1.e-7 and not cfg.get('joint',True):return base
    fan=200./(1000.*a.FAN_EFF*a.AIR_RHO_CP)
    we,*_=a._step_weights(a.horizon,a.ctx_now,a.ctx_soon);ew=float(we[0])
    def energy(s,r,pk,ar):return ew*float(ar.sum()*(fan*pk*pk*(2-r)+max(0.,r*ret+(1-r)*out-s)/a.COOL_COP))
    e0=energy(s0,r0,pk0,air);best=None;bs=0.
    svals=[s0]if not cfg.get('joint',True)else np.unique(np.clip([s0,285.,ss_pred,.5*(ss_pred+s0),np.min(np.where(q>0,goal-q/(a.AIR*pmin),np.inf))],285.,305.))
    rvals=[r0,rmax]+([0.]if out<ret-.5 else []);cold=min(285.,rmax*ret+(1-rmax)*out)
    maxar=min(a.AIR*1.6,cap/n)
    future=np.asarray(getattr(a,'_v83_pocc_future',None),float)
    prob=np.maximum(p,future[-1,sl])if future.ndim==2 and future.shape[1]==a.total_zones and np.isfinite(future).all()else p
    weights=np.maximum(z['mu'],p)/max(1.,a.ctx_people)
    for s in svals:
     for rr in sorted(set(rvals)):
      S=min(s,rr*ret+(1-rr)*out)
      if S>=np.min(x)or np.any((q>0)&(goal<=S+.02)):continue
      ar=q/np.maximum(goal-S,.05)
      row=_v82_quant_row(a,ar,s,rr,low,lower,ret,out,z['lim'],cap,'teacher')
      if row is None:continue
      ss,rr,pp,dd,aa,vv,_=row;su=min(ss,rr*ret+(1-rr)*out)
      tt=(F+g*aa*su)/(1+g*aa)
      hot=(F+robust+g*aa*min(ss,rr*(ret+.1)+(1-rr)*out))/(1+g*aa)
      oldhot=(F+robust+g*air*min(s0,r0*(ret+.1)+(1-r0)*out))/(1+g*air)
      if np.any(hot>np.maximum(oldhot,maxhot+robust*.35)+1.e-6)or np.any(tt<np.minimum(lo,T0)-1.e-6):continue
      f2=F+m*(hot-x);back=(f2+g*maxar*cold)/(1+g*maxar)
      if np.any((hot>oldhot+.005)&(back>np.maximum(hi+.03,oldhot))):continue
      rec=ew/a.COOL_COP*np.sum(np.maximum(0.,tt-T0)/g*np.maximum(prob,.05))*float(cfg.get('recovery_weight',.25))
      dis=(.6/5.)*np.dot(weights,np.maximum(0.,hot-hi)-np.maximum(0.,oldhot-hi))
      en=energy(ss,rr,pp,aa);score=en-e0+rec+dis
      if score<bs-max(1.e-8,e0*.0005):bs=score;best=dict(off=False,air=aa,S=su,sat=ss,recirc=rr,peak=pp,dampers=dd)
    V82_COUNTER['teacher_candidates']+=1
    if best is None:return base
    V82_COUNTER['teacher_selected']+=1;V82_COUNTER['teacher_proxy_gain']-=float(bs)
    return emit(best,a,u,c,d,base)
class AdaptiveBuildingActor(AdaptiveBuildingActor):
 def dispatch(self,unit,outside,current,demand,lower,low,high,continuous,discrete,*,flush_only=False):
  res=super().dispatch(unit,outside,current,demand,lower,low,high,continuous,discrete,flush_only=flush_only)
  if globals().get('TEACHER_CONFIG',{}):
   try:return _teacher_service(self,unit,outside,current,demand,lower,low,high,continuous,discrete,res,flush_only)
   except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError,MemoryError,AssertionError,np.linalg.LinAlgError):V82_COUNTER['teacher_error']+=1
  return res
