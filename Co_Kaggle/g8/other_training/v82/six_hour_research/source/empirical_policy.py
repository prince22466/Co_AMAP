"""Delayed-public-temperature, action-conditioned candidate generator.
Learns from executed commands online and explicitly gates cold-start trust.
No hidden occupancy, evaluator scores, room IDs, or archived schedules.
"""
EMP_FRAME=None
class EmpiricalKnowledge:
 def __init__(self,n,model):
  self.n=n;self.model=model;self.bias=np.zeros(n);self.sigma=np.full(n,.12);self.scale=np.ones(n);self.count=np.zeros(n,int);self.pending={};self.last=None
 def begin(self,tick,T):
  if self.last is not None and (tick-self.last)%2016!=1:self.pending.clear();self.count[:]=0;self.bias[:]=0.;self.sigma[:]=.12;self.scale[:]=1.
  self.last=tick
  record=self.pending.pop((tick-2)%2016,None)
  if record is None:return
  estimate,Q,valid,sens=record
  e=np.clip(T-estimate,-1.,1.);ok=valid&np.isfinite(e)
  # Slow gain update on sufficient excitation, bounded around empirical prior.
  eta=.025;self.bias[ok]+=eta*e[ok];self.sigma[ok]+=.05*(abs(e[ok])-self.sigma[ok]);self.count[ok]+=1
  excite=ok&(Q>.12)&(self.count>=30)
  self.scale[excite]=np.clip(self.scale[excite]-.012*(e[excite]-self.bias[excite])*sens[excite]/(.10+sens[excite]**2),.65,1.35)
  self.bias=np.clip(self.bias,-.65,.65);self.sigma=np.clip(self.sigma,.015,.6)
 def predict(self,X,T,w):
  ratio=w/float(self.model['training_width']);raw=EMP_MODEL.predict(X)*ratio
  beta=np.full(self.n,float(self.model['beta'])*ratio)*self.scale
  return T+raw+self.bias,beta
 def enqueue(self,tick,free,beta,q,valid):
  self.pending[tick]=(free-beta*q,q,valid,beta*q)
  # Modulo-week key only 3 slots live; absent/gapped observations reset.
  for k in list(self.pending):
   if (tick-k)%2016>3:del self.pending[k]
class TransferPolicy(TransferPolicy):
 def get_action(self,obs):
  global EMP_FRAME
  if not hasattr(self,'_emp_stream'):
   self._emp_stream=TeacherStream(self.baseline,self.actor._decode_time);self._emp_prev=None;self._emp_k=EmpiricalKnowledge(self._emp_stream.n,EMP_META)
  frame=None
  try:
   f=self._emp_stream.frame(obs,self._emp_prev)
   if f is not None:
    hod,dow=self.actor._decode_time(self.baseline,obs);tick=(dow*288+round(hod*12))%2016
    self._emp_k.begin(tick,f['T']);w=max(1.,self.baseline.comfort[1]-self.baseline.comfort[0]);free,beta=self._emp_k.predict(f['X'],f['T'],w)
    frame=(f,free,beta,self._emp_k.sigma.copy(),self._emp_k.count.copy(),tick)
  except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError,MemoryError,AssertionError):frame=None
  EMP_FRAME=frame
  try:res=super().get_action(obs)
  finally:EMP_FRAME=None
  self._emp_prev={k:v.copy()for k,v in res.items()}
  if frame is not None:
   f,free,beta,_,_,tick=frame
   try:
    q,_=teacher_target(f,self.baseline,res);c=res['continuous_action'];valid=np.array([c[z['valve']]<=-1+1e-7 for z in self._emp_stream.zones],bool)
    self._emp_k.enqueue(tick,free,beta,q,valid)
   except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError,MemoryError,AssertionError):pass
  return res

def _emp_service(a,u,out,x,demand,lower,low,high,c,d,base,flush):
 cfg=EMP_CONFIG;frame=EMP_FRAME
 if frame is None or not cfg:return base
 z=context(a,u,out,x,demand,lower,low,high,c,d,base,flush)
 if z is None:return base
 f,free,beta,sig,counts,tick=frame;sl=z['sl'];free=free[sl];beta=beta[sl];sig=sig[sl];counts=counts[sl]
 if not np.isfinite(np.r_[free,beta,sig]).all() or np.any(beta<=0) or np.any(counts<float(cfg.get('min_count',36))):return base
 opening=not a.ctx_now or a.ctx_hod<a.baseline.morning+.75
 if cfg.get('close_only',False) and getattr(a,'_r3_phase',None)!='close':return base
 if opening and not cfg.get('opening',True):return base
 F,g,m,p,air,ret,r0,s0,pk0,S0,T0=(z[k]for k in ('F','g','m','p','air','ret','r0','s0','pk0','S0','T0'));lo,hi=a.baseline.comfort;n=len(x)
 scale=a.AIR*max(1.,hi-285.);empS0=min(s0,r0*float(x.mean())+(1-r0)*out);q0=air*np.maximum(0.,x-empS0)/scale;native=free-beta*q0
 # Prior learned from public history; calibrate against actual delayed room
 # temperature. Limit trust by measured uncertainty and preserve high-risk
 # thermal service; risk may relax gradually for unlikely occupancy.
 pmax=float(cfg.get('pmax',.35));warm=np.maximum(0.,float(cfg.get('relax_K',.4)))*np.clip((pmax-p)/pmax,0,1)
 if opening:warm=np.minimum(warm,float(cfg.get('opening_relax',.10)))
 margin=np.maximum(.012,float(cfg.get('sig_mult',.65))*sig);target=hi+warm-margin
 qwant=np.maximum(0.,(free-target)/beta);mix=float(cfg.get('mix',.5));q=(1-mix)*q0+mix*qwant
 # Recompute candidate preferred Q based on uncertainty; controlled increase
 # allowed only in reserve ablations. Native path remains comparator.
 maxcut=float(cfg.get('maxcut',.4));q=np.maximum(q,q0*(1-maxcut))
 if not cfg.get('reserve',False):q=np.minimum(q0,q)
 cap=z['cap'];rmax=z['rmax'];pmin=z['pmin'];dmin=z['dmin'];cold=min(285.,rmax*ret+(1-rmax)*out)
 maxar=min(a.AIR*1.6,cap/n);we,*_=a._step_weights(a.horizon,a.ctx_now,a.ctx_soon);ew=float(we[0]);fan=200./(1000.*a.FAN_EFF*a.AIR_RHO_CP)
 def energy(s,r,pk,ar):return ew*float(ar.sum()*(fan*pk*pk*(2-r)+max(0.,r*ret+(1-r)*out-s)/a.COOL_COP))
 e0=energy(s0,r0,pk0,air);best=None;bscore=0.;nativehot=native+margin
 w=np.maximum(z['mu'],p+.01)/max(1.,a.ctx_people)
 if not a.ctx_now:w=p/max(1.,p.sum())*float(cfg.get('opening_weight',.75))
 native_dev=np.maximum(0.,nativehot-hi)
 native_uncertain=np.maximum(0.,x-hi)
 for mf in (.5,1.):
  want=q0+mf*(q-q0)
  svals=[s0] if not cfg.get('joint',True) else np.unique(np.clip([s0,285.,s0+1.,s0+3.,s0+5.,np.min(np.where(want>0,x-want*scale/(a.AIR*pmin),np.inf))],285.,305.))
  for s in svals:
   for rr in sorted(set([r0,rmax]+([0.]if out<ret-.5 else []))):
    S=min(s,rr*ret+(1-rr)*out)
    if S>=np.min(x):continue
    ar=want*scale/np.maximum(x-S,.05)
    row=_v82_quant_row(a,ar,s,rr,low,lower,ret,out,z['lim'],cap,'empirical')
    if row is None:continue
    ss,rr,pp,dd,aa,vv,_=row;su=min(ss,rr*ret+(1-rr)*out)
    empS=min(ss,rr*float(x.mean())+(1-rr)*out);qa=aa*np.maximum(0.,x-empS)/scale;pred=free-beta*qa;hot=pred+margin
    # Independent native physical guard on next scored temperatures, no
    # room crosses a large comfort deviation or loses legal recovery.
    t=(F+g*aa*su)/(1+g*aa);debt=np.maximum(0.,t-T0)
    maxextra=float(cfg.get('maxextra',.20))+warm
    if np.any(t>np.maximum(T0,hi+maxextra)) or np.any(t<np.minimum(lo,T0)-1.e-6):continue
    phys=(F+m*(t-x)+np.minimum(sig,.12)+g*maxar*cold)/(1+g*maxar)
    if np.any((debt>.005)&(phys>np.maximum(T0,hi+float(cfg.get('back_margin',.10))))):continue
    if np.any(hot>np.maximum(nativehot,hi+maxextra)) or np.any(hot>hi+1.5+native_uncertain):continue
    dis=(.6/5.)*np.dot(w,np.maximum(0.,hot-hi)-native_dev)*float(cfg.get('risk_weight',1.))
    rec=ew/a.COOL_COP*np.sum(debt/g*np.maximum(p,.05))*float(cfg.get('recovery_weight',.2))
    score=energy(ss,rr,pp,aa)-e0+dis+rec
    if score<bscore-max(1.e-8,e0*.0005):bscore=score;best=dict(off=False,air=aa,S=su,sat=ss,recirc=rr,peak=pp,dampers=dd)
 V82_COUNTER['emp_candidates']+=1
 if best is None:return base
 V82_COUNTER['emp_selected']+=1;V82_COUNTER['emp_proxy_gain']-=float(bscore)
 return emit(best,a,u,c,d,base)
class AdaptiveBuildingActor(AdaptiveBuildingActor):
 def dispatch(self,unit,outside,current,demand,lower,low,high,continuous,discrete,*,flush_only=False):
  res=super().dispatch(unit,outside,current,demand,lower,low,high,continuous,discrete,flush_only=flush_only)
  if globals().get('EMP_CONFIG',{}):
   try:return _emp_service(self,unit,outside,current,demand,lower,low,high,continuous,discrete,res,flush_only)
   except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError,MemoryError,AssertionError,np.linalg.LinAlgError):V82_COUNTER['emp_error']+=1
  return res
