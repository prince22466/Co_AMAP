"""Sparse room/AHU service interventions with explicit recovery interval.
Probe a small physical allocation change for a bounded sequence, then return
to native feedback. Select on public normalized building state, never actual
loss, known room identity or future readings. Offline-trained macro selector
optional; default light room service model is simple and auditable.
"""
def _r4_macro_features(a,current):
 P=np.asarray(getattr(a,'_v83_pocc',None),float);M=np.asarray(getattr(a,'_v83_count_forecast',None),float);gap=np.asarray(getattr(a,'_r3_flow_gap',None),float);cc=np.asarray(getattr(a,'_r3_flow_count',None),float);n=a.total_zones
 if P.shape!=(n,) or not np.isfinite(P).all():return None
 if M.shape!=(n,)or not np.isfinite(M).all():return None
 strong=(cc==0)&(gap>=4)if gap.shape==P.shape and cc.shape==P.shape else np.zeros(n,bool);strong8=(cc==0)&(gap>=8)if gap.shape==P.shape and cc.shape==P.shape else np.zeros(n,bool)
 base_temp=np.asarray(getattr(a.response,'prev_current',current),float);base_temp=base_temp if base_temp.shape==(n,)else np.asarray(current,float);hi=a.baseline.comfort[1];features=dict(people_per_room=float(a.ctx_people/max(1,n)),hours_to_close=float(a.baseline.evening-a.ctx_hod),relative_hour=float(a.ctx_hod-a.baseline.morning),phase_close=float(getattr(a,'_r3_phase',None)=='close'),outside_mean=float(np.mean(a.ctx_outdoor)),pocc_mean=float(P.mean()),pocc_low=float(np.mean(P<.3)),vstrong=float(strong.mean()),vstrong8=float(strong8.mean()),temp_mean_diff=float(np.mean(base_temp-hi)),temp_max_diff=float(np.max(base_temp-hi)),temp_std=float(np.std(base_temp)))
 return features,P,strong

def _r4_macro_tick(a,current):
 cfg=globals().get('V83_CONFIG',{});C=V82_COUNTER
 if not cfg.get('r4_macro',False):return
 tick=int(getattr(a,'_v72_call_tick',-1));last=getattr(a,'_r4_macro_last',None)
 if last==tick:return
 if last is None or tick<0 or (tick-last)%2016!=1:a._r4_macro_remaining=0;a._r4_macro_cooldown=0;a._r4_macro_choice=None
 a._r4_macro_last=tick
 valid=a.ctx_now and not a.ctx_empty and not a.ctx_eod_off and not a.holiday_mode and not getattr(a,'_v73_planner_blocked',True) and not getattr(a,'_dayrx_failed',False) and a.mpc_enabled and a.ctx_people>0 and a.ctx_hod>=a.baseline.morning+float(cfg.get('r4_macro_min_hour',1.5)) and a.ctx_hod<=a.baseline.evening-.15
 if not valid:a._r4_macro_remaining=0;a._r4_macro_choice=None;return
 payload=_r4_macro_features(a,current)
 if payload is None:a._r4_macro_remaining=0;a._r4_macro_choice=None;return
 f,p,strong=payload;hi=a.baseline.comfort[1]
 if np.any((p>.4)&(np.asarray(current)>hi+.18)):
  a._r4_macro_remaining=0;a._r4_macro_choice=None;a._r4_macro_cooldown=max(a._r4_macro_cooldown,4);return
 if a._r4_macro_remaining>0:
  a._r4_macro_remaining-=1
  if a._r4_macro_remaining==0:
   a._r4_macro_choice=None
   if cfg.get('r4_macro_variable',False):
    st=getattr(a,'_r4_latch_state',None);risk_debt=0.
    if st is not None:risk_debt=float(np.sum(st['integral']));latched=int(np.sum(st['latch']))
    else:latched=0
    # Keep recovery longer if new service created observed thermal debt or
    # if occupancy risk rose. Shorter recovery only when the actual measured
    # room state, public count and high-confidence vacancy remain supportive.
    if latched or risk_debt>float(cfg.get('r4_macro_debt_threshold',.8)):a._r4_macro_cooldown=max(a._r4_macro_cooldown,24)
    elif f['phase_close']>.5 and f['vstrong']>.2 and f['people_per_room']<.8:a._r4_macro_cooldown=int(cfg.get('r4_macro_fast_cooldown',4))
  return
 if a._r4_macro_cooldown>0:a._r4_macro_cooldown-=1;return
 if cfg.get('r4_macro_phase','all')=='close'and f['phase_close']<.5:return
 if f['people_per_room']>float(cfg.get('r4_macro_people',1.6)) or f['pocc_low']<float(cfg.get('r4_macro_plow',.15)) or (f['phase_close']<.5 and f['vstrong']<float(cfg.get('r4_macro_gap_share',.04))):return
 # Require observable prior airflow opportunity in likely vacant rooms.
 pend=getattr(a.response,'pending',None)
 if not isinstance(pend,(tuple,list))or len(pend)!=2:return
 ar=np.asarray(pend[1],float)
 if ar.shape!=p.shape or not np.isfinite(ar).all()or ar.sum()<=1.e-9:return
 floor=a.AIR*.1;op=float(np.maximum(0.,ar[p<.35]-floor).sum()/ar.sum())
 if op<float(cfg.get('r4_macro_opp',.02)):return
 choice=cfg.get('r4_macro_fixed','room_light')
 if choice=='adaptive':
  # Shared SAT affects the unavoidable cooling at the damper floor, while
  # local room control is usually cheaper when floor airflow is small.
  floor_share=float(ar[(ar>0)&(ar<=floor*1.03)].sum()/ar.sum())
  choice='economic_joint'if f['phase_close']>.5 and floor_share>=float(cfg.get('r4_macro_joint_floor',.18))else 'economic_room'
 if cfg.get('r4_macro_model'):
  # Stable immutable artifact, loaded at construction by runner. No sensor
  # histories or raw occupancy labels and no runtime external services.
  model=globals().get('V85_MACRO_SELECTOR',None)
  if model is not None:choice=model.choose(f)
  else:choice=None
 if choice not in ('room_light','room_medium','room_strong','economic_room','economic_joint','economic_relaxed'):return
 a._r4_macro_choice=choice;a._r4_macro_remaining=int(cfg.get('r4_macro_steps',4));a._r4_macro_cooldown=int(cfg.get('r4_macro_cooldown',12));C['r4_macro_starts_'+choice]+=1

class AdaptiveBuildingActor(AdaptiveBuildingActor):
 def _v73_plan_targets(self,baseline,now,soon,people,low,high,current,idle):
  q=super()._v73_plan_targets(baseline,now,soon,people,low,high,current,idle)
  if globals().get('V83_CONFIG',{}).get('r4_macro',False):
   try:_r4_macro_tick(self,current)
   except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError,MemoryError,AssertionError):V82_COUNTER['r4_macro_error']+=1;self._r4_macro_choice=None
  return q
 def dispatch(self,unit,outside,current,demand,lower,low,high,continuous,discrete,*,flush_only=False):
  cfg=globals().get('V83_CONFIG',{});choice=getattr(self,'_r4_macro_choice',None)if cfg.get('r4_macro',False) else None
  if choice is None:return super().dispatch(unit,outside,current,demand,lower,low,high,continuous,discrete,flush_only=flush_only)
  variants={'room_light':dict(r4_probe=True,r4_probe_p=.35,r4_probe_K=.35,r4_probe_frac=.82),'room_medium':dict(r4_probe=True,r4_probe_p=.5,r4_probe_K=.65,r4_probe_frac=.65),'room_strong':dict(r4_probe=True,r4_probe_p=.6,r4_probe_K=1.2,r4_probe_frac=.45)}
  eco=dict(r4_econ=True,r4_econ_phase='all',r4_econ_open_skip=1.5,r4_econ_K_close=1.5,r4_econ_K_core=.6,r4_econ_gap_close=4.,r4_econ_gap_core=4.,r4_econ_p=.3,r4_econ_floor=.035,r4_econ_off=True)
  variants.update(economic_room=eco|dict(r4_econ_joint=False),economic_joint=eco,economic_relaxed=eco|dict(r4_econ_K_close=2.,r4_econ_K_core=.85,r4_econ_floor=.02,r4_econ_p=.5,r4_econ_debt_close=.2));change=variants.get(choice,{})
  old={k:cfg.get(k)for k in change};present={k:k in cfg for k in change}
  try:
   cfg.update(change);return super().dispatch(unit,outside,current,demand,lower,low,high,continuous,discrete,flush_only=flush_only)
  finally:
   for k in change:
    if present[k]:cfg[k]=old[k]
    else:del cfg[k]
