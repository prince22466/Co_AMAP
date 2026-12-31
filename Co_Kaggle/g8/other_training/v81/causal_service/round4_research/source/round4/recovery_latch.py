"""Per-room thermal debt monitor for newly reduced service. Causal actual room
readings and own predicted endpoint (two callbacks later), no evaluator loss
or hidden occupancy. Only interventions that warmed a room relative to the
incumbent are tracked. A persistent warm/error signal reinstates native
comfort demand until recovery is measured.
"""
def _r4_latch_init(a):
 n=a.total_zones
 a._r4_latch_state=dict(last=None,remaining=np.zeros(n,int),streak=np.zeros(n,int),integral=np.zeros(n),latch=np.zeros(n,bool),queue={})

def _r4_latch_begin(a,current,lo,hi):
 cfg=globals().get('V83_CONFIG',{});n=a.total_zones;tick=int(getattr(a,'_v72_call_tick',-1));st=getattr(a,'_r4_latch_state',None)
 if st is None or len(st['remaining'])!=n or (st['last'] is not None and (tick-st['last'])%2016 not in (0,1)):_r4_latch_init(a);st=a._r4_latch_state
 if st['last']==tick:return st['latch']
 st['last']=tick;actual=np.asarray(getattr(a.response,'last',current),float)
 if actual.shape!=(n,) or not np.isfinite(actual).all() or tick<0:_r4_latch_init(a);return np.zeros(n,bool)
 if not a.ctx_now or a.ctx_empty or a.ctx_eod_off or a.holiday_mode:
  # At closure there are no new service releases; next-opening planner must
  # still account for physical residual thermal state through its model.
  st['remaining'][:]=0;st['streak'][:]=0;st['integral'][:]=0.;st['latch'][:]=False;st['queue'].clear();return st['latch']
 tracked=st['remaining']>0;st['remaining']=np.maximum(0,st['remaining']-1)
 excess=np.maximum(0.,actual-hi);warm=tracked&(excess>.10)
 st['streak']=np.where(warm,st['streak']+1,np.maximum(0,st['streak']-1));st['integral']=np.where(warm,st['integral']+excess,np.maximum(0.,st['integral']-.12))
 p=np.asarray(getattr(a,'_v83_pocc',None),float);gg=np.asarray(getattr(a,'_r3_flow_gap',None),float);cc=np.asarray(getattr(a,'_r3_flow_count',None),float);hp=np.asarray(getattr(a,'_r3_heat_prob',None),float)
 strong=(gg>=8.)&(cc==0)&(hp<.35)&(p<.08)if gg.shape==(n,)and cc.shape==(n,)and hp.shape==(n,)and p.shape==(n,)else np.zeros(n,bool)
 limit=np.where(strong,int(cfg.get('r4_latch_strong_steps',6)),int(cfg.get('r4_latch_weak_steps',2)));budget=np.where(strong,float(cfg.get('r4_latch_strong_integral',2.)),float(cfg.get('r4_latch_weak_integral',.35)))
 prior=st['queue'].pop(tick,None);bad=np.zeros(n,bool)
 if prior is not None:
  expected,mask=prior;err=actual-expected;sig=np.clip(a.response.sigma,.003,.25);bad=mask&(err>np.maximum(.05,sig*float(cfg.get('r4_latch_err_mult',1.5))))&(excess>.1)&(~strong)
 new=(tracked&((st['streak']>=limit)|(st['integral']>=budget)))|bad
 st['latch']|=new;V82_COUNTER['r4_latch_triggers']+=int(new.sum())
 # Recover until measured temperature is back inside comfort; preserve one
 # callback hysteresis for pending HVAC service alignment.
 release=(actual<=hi-.04)&(np.asarray(current)<=hi-.015);st['latch']&=~release;st['streak'][release]=0;st['integral'][release]=0
 V82_COUNTER['r4_latch_room_frames']+=int(st['latch'].sum());return st['latch']
def _r4_latch_mark(a,sl,T0,Tnew):
 cfg=globals().get('V83_CONFIG',{});st=getattr(a,'_r4_latch_state',None)
 if not cfg.get('r4_latch',False) or st is None:return
 # Track only newly reduced thermal service that predicts a warmer endpoint.
 mask=(Tnew>T0+.012)&(Tnew>a.baseline.comfort[1]+.03)
 if not mask.any():return
 n=a.total_zones;idx=np.arange(n)[sl];st['remaining'][idx[mask]]=max(4,int(cfg.get('r4_latch_track',8)));key=(st['last']+2)%2016
 expected,mm=st['queue'].get(key,(np.zeros(n),np.zeros(n,bool)));expected[idx[mask]]=Tnew[mask];mm[idx[mask]]=True;st['queue'][key]=(expected,mm);V82_COUNTER['r4_latch_marks']+=int(mask.sum())
class AdaptiveBuildingActor(AdaptiveBuildingActor):
 def _v73_plan_targets(self,baseline,now,soon,people,low,high,current,idle):
  L,U=super()._v73_plan_targets(baseline,now,soon,people,low,high,current,idle)
  if globals().get('V83_CONFIG',{}).get('r4_latch',False):
   try:
    lo,hi=baseline.comfort;latch=_r4_latch_begin(self,current,lo,hi)
    if np.any(latch):L=np.where(latch,lo+.025,L);U=np.where(latch,hi-.025,U)
   except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError,MemoryError,AssertionError):V82_COUNTER['r4_latch_error']+=1
  return L,U
