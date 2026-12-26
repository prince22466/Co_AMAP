"""Experimental whole-day AHU cold-storage scheduler; not a hot-water policy."""
import numpy as np
import math
class PlantDayBook:
    def __init__(self):self.key=self.slot=None;self.days={}
    def begin(self,slot,group,key):
        n=len(key); same=self.key==key and self.slot is not None and slot==(self.slot+1)%288
        if not same:
            self.days={};self.seen=0;self.epoch_group=group
        elif slot==0:
            if self.seen==288 and self.epoch_group is not None:
                c,acc=self.days.get(self.epoch_group,(0,np.zeros_like(self.work)))
                self.days[self.epoch_group]=(c+1,acc+self.work)
            self.seen=0;self.epoch_group=group
        if not same or slot==0:
            self.work=np.zeros((288,n,2));self.reserved=np.zeros((288,n));self.key=key
        if group!=self.epoch_group:self.epoch_group=None
        self.slot=slot;self.seen+=1
    def future(self,group):
        if self.epoch_group!=group or group not in self.days or self.slot>=287:return None
        c,acc=self.days[group];return acc[self.slot+1:]/c

def plant_costs(actor,hour,group):
    p=(actor.WEEKDAY_PRICE if group else actor.WEEKEND_PRICE)[hour]/100.
    c=actor.GRID_CARBON[hour]/1000.
    # Dynamic normalization follows native model's annual-average gas price;
    # only E/C ratio comparisons use these, not competition score reporting.
    return p/(80*p+205*actor.GAS_PRICE_USD_KWH),c/(80*c+205*actor.GAS_CARBON_KG_KWH)

class AdaptiveBuildingActor(AdaptiveBuildingActor):
    def reset(self):
        super().reset();self._plant_book=PlantDayBook();self._plant_supported=False
    def _v73_plan_targets(self,b,now,soon,people,low,high,current,idle):
        out=super()._v73_plan_targets(b,now,soon,people,low,high,current,idle)
        self._plant_supported=False
        try:
            if not (getattr(b,'_v73_complete_mapping',False) and self.tou_enabled and math.isfinite(self.ctx_hod)):
                self._plant_book=PlantDayBook();return out
            slot=round(self.ctx_hod*12)%288
            key=tuple((u['run'],z['damper'],z['valve']) for u in b.ahus for z in u['zones'])
            if len(set(key))!=len(key) or len(key)!=len(current):self._plant_book=PlantDayBook();return out
            self._plant_book.begin(slot,bool(self.ctx_weekday),key);self._plant_supported=True
        except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError):self._plant_book=PlantDayBook();self._v73_note('plant_clock_invalid')
        return out
    def dispatch(self,unit,outside,current,demand,lower,low,high,continuous,discrete,*,flush_only=False):
        native=super().dispatch(unit,outside,current,demand,lower,low,high,continuous,discrete,flush_only=flush_only)
        if (not self._plant_supported or flush_only or not self.ctx_now or self.ctx_empty or self.ctx_eod_off
            or not discrete[unit['run']] or getattr(self,'_v73_planner_blocked',True)):return native
        try:
            sl=self.slices[id(unit)];ar,inter,v=native
            if np.any(v) or not np.isfinite(ar).all() or ar.sum()<=0:return native
            mix_rc=.5*(1+float(continuous[unit['recirc']]));ret=float(self.areas[id(unit)]@current)
            mix=mix_rc*ret+(1-mix_rc)*outside;sat=295.+10.*float(continuous[unit['supply']]);supply=min(sat,mix)
            if not np.isfinite([sat,ret,mix, outside]).all() or not (285.-1e-6<=sat<=305.+1e-6 and 0<=mix_rc<=1):return native
            if not np.allclose(inter,ar*supply,rtol=2e-6,atol=2e-6):return native
            b=self._plant_book;s=b.slot;wd=bool(self.ctx_weekday)
            # Native proposal conditioned on the candidate's actual causal trajectory.
            q=ar*np.maximum(0.,current-supply);kwh_proxy=ar*max(0.,mix-supply)/self.COOL_COP
            b.work[s,sl,0]=q;b.work[s,sl,1]=np.where(q>0,kwh_proxy,0.)
            history=b.future(wd)
            self._v73_note('plant_pure_cooling_native')
            if history is None:return native
            self._v73_note('plant_history_support')
            lo,hi=self.baseline.comfort;g=self.response.gain[sl];sigma=self.response.sigma[sl];idle=low-g*lower
            if (np.any(ar<=0) or not all(np.isfinite(x).all() for x in (current,idle,g,sigma)) or np.any(g<=0) or np.any(sigma<0)
               or any(self._emergency_risk(current,idle,np.ones_like(v,bool),lo,hi,True))):return native
            # Need independent margin to both true comfort lower bound and
            # the controller's actual target. No new cooling of cold rooms.
            native_t=(idle+g*ar*supply)/(1.+g*ar)
            safety=np.maximum(0.,(native_t-np.maximum(low,lo)-sigma)*(1+g*ar)/(g*ar))
            cap=min(supply-285.,float(np.min(safety)))
            if cap<=1e-5:self._v73_note('plant_no_physical_headroom');return native
            self._v73_note('plant_safe_capacity')
            # Directly lowering SAT: incremental compressor heat per K equals
            # flow, independent of mix. If old supply is free/constrained by mix,
            # old `supply` (not looser old setpoint) is start of this calculation.
            qf=history[:,sl,0];ef=history[:,sl,1]
            use=np.maximum(0.,qf-b.reserved[s+1:,sl]);ratio=np.divide(ef,qf,out=np.zeros_like(qf),where=qf>0)
            h=np.arange(1,288-s);hours=((s+h+1)//12)%24
            c0,g0=plant_costs(self,((s+1)//12)%24,wd);cf,gf=plant_costs(self,hours,wd)
            leak=np.clip(self.response.slab_coupling[sl]+self.response.ua_env[sl],0.,1.)
            rho=(1-leak[None,:])**h[:,None]
            if not np.isfinite(rho).all():return native
            # Maximum single SAT decrement funded by one later slot; all rooms
            # share SAT, therefore require overlapping heat removal opportunities.
            budget=np.min(np.divide(use,rho*ar[None,:],out=np.zeros_like(use),where=rho*ar[None,:]>1e-9),axis=1)
            ds=np.minimum(cap,budget);saved=(rho*ar[None,:]*ratio).sum(axis=1);spent=ar.sum()/self.COOL_COP
            physical=ds*(saved-spent);dollar=ds*(saved*cf-spent*c0);carbon=ds*(saved*gf-spent*g0)
            value=np.where((s+h+1<288)&(physical>0)&(dollar>0)&(carbon>0),dollar+carbon,0.)
            if value.max()<=0:self._v73_note('plant_no_dominating_slot');return native
            k=int(np.argmax(value));target=supply-ds[k]
            encoded=np.float32(np.clip((target-295.)/10.,-1.,1.));actual=295.+10.*float(encoded);extra=supply-actual
            # Quantized gateway must remain inside room and reservation budget.
            if extra<1e-5 or extra>ds[k]+1e-7:return native
            continuous[unit['supply']]=encoded;b.reserved[s+1+k,sl]+=extra*rho[k]*ar
            self._v73_note('plant_shift_selected');self._v73_note('plant_lead_ticks',int(h[k]))
            return ar,ar*actual,v
        except (TypeError,ValueError,IndexError,KeyError,AttributeError,ArithmeticError):
            self._v73_note('plant_checked_fallback');return native
class TransferPolicy(TransferPolicy):
    pass
