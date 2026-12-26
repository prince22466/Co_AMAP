"""Partial-target development policy. Existing individual-room vacancy admission remains unchanged."""
import math
import numpy as np

def partial_targets(low, high, current, idle, measured, sigma, memory, gain, corroboration,
                    urgency, valid, real_low, real_high, *, two_step):
    """Expand only existing active comfort target toward true bounds by physical/risk slack."""
    data=[np.asarray(z,dtype=float) for z in (low,high,current,idle,measured,sigma,memory,gain,corroboration,urgency)]
    l,h,c,i,m,s,mem,g,p,u=data
    if l.ndim!=1 or any(z.shape!=l.shape for z in data) or np.shape(valid)!=l.shape:
        raise ValueError('room shape')
    if not (math.isfinite(real_low) and math.isfinite(real_high) and real_high>real_low):
        raise ValueError('comfort bounds')
    good=np.asarray(valid,bool)&np.logical_and.reduce([np.isfinite(z) for z in data])
    good&=(l>=real_low)&(h<=real_high)&(l<=h)&(s>=0)&(mem>=0)&(mem<=1)&(g>0)&(p>=0)&(p<=1)&(u>=0)&(u<=1)
    good&=(m>=real_low)&(m<=real_high)&(c>=real_low)&(c<=real_high)
    reserve_lo=real_low+2*s
    reserve_hi=real_high-2*s
    if two_step:
        # After commanded T1, native _advance says next unforced temp
        # = idle + memory*(T1-current); solve for required first T1.
        nz=mem>1.e-8
        delta_lo=np.divide(reserve_lo-i,mem,out=np.zeros_like(l),where=nz)
        delta_hi=np.divide(reserve_hi-i,mem,out=np.zeros_like(l),where=nz)
        reserve_lo=np.maximum(reserve_lo,np.where(nz,c+delta_lo,real_low+2*s))
        reserve_hi=np.minimum(reserve_hi,np.where(nz,c+delta_hi,real_high-2*s))
        good&=nz|((i>=real_low+2*s)&(i<=real_high-2*s))
    good&=reserve_lo<=reserve_hi
    confidence=np.where(good,p*(1.-u),0.)
    # Use only the currently demanded side, preserving native future opposing band.
    heat=np.maximum(0.,l-i)
    cool=np.maximum(0.,i-h)
    lo_slack=np.maximum(0.,np.minimum(heat,l-reserve_lo))
    hi_slack=np.maximum(0.,np.minimum(cool,reserve_hi-h))
    a=np.where(good&(heat>0),l-confidence*lo_slack,l)
    z=np.where(good&(cool>0),h+confidence*hi_slack,h)
    # No target crosses true band or changes active/vacancy status; fail closed.
    changed=(a!=l)|(z!=h)
    if np.any((a[changed]<real_low)|(z[changed]>real_high)|(a[changed]>z[changed])):
        return l.copy(),h.copy()
    return a,z

def partial_probability(actor,people,n):
    pred=actor._v72_prediction
    if (not actor._v72_ready or not isinstance(pred,dict) or not pred.get('supported')
            or not math.isfinite(people) or people<=0 or abs(people-round(people))>1.e-5):return None
    cp=pred.get('count_prediction')
    if not isinstance(cp,dict) or not cp.get('supported'):return None
    cur=cp.get('current')
    tick=actor._v72_call_tick
    if not isinstance(tick,(int,np.integer)) or not isinstance(cur,dict) or cur.get('observed_aggregate')!=int(round(people)) or tuple(cur.get('interval_minutes',()))!=(-5,0) or cp.get('observed_slot')!=(tick-1)%288:return None
    mass=_v73_validate_count_distribution(cur,n)
    if mass is None or mass.shape[1]!=int(round(people))+1 or abs(float((mass@np.arange(mass.shape[1])).sum())-people)>1.e-4:return None
    a=np.asarray(pred.get('vacancy_now'),float);b=np.asarray(pred.get('vacancy_action'),float)
    v=actor._v72_room_valid
    if a.shape!=(n,) or b.shape!=(n,) or np.shape(v)!=(n,):return None
    v=np.asarray(v,bool)&np.isfinite(a)&np.isfinite(b)&(a>=0)&(a<=1)&(b>=0)&(b<=1)
    if pred.get('room_supported') is not None:
        sup=np.asarray(pred['room_supported'],bool)
        if sup.shape!=(n,):return None
        v&=sup
    return np.where(v,np.minimum(np.minimum(a,b),mass[:,0]),0.),v

class AdaptiveBuildingActor(AdaptiveBuildingActor):
    def _v73_plan_targets(self,baseline,now,soon,people,low,high,current,idle):
        # Retain exact parent V74 combined planning and storage logic.
        low,high=super()._v73_plan_targets(baseline,now,soon,people,low,high,current,idle)
        if not (now and not self.ctx_empty and not self.ctx_eod_off
                and getattr(baseline,'_v73_complete_mapping',False)
                and not getattr(self,'_v73_planner_blocked',True)):
            return low,high
        self._v73_note('partial_calls')
        try:
            n=len(low)
            result=partial_probability(self,float(people),n)
            if result is None:self._v73_note('partial_unsupported');return low,high
            p,v=result
            u=np.zeros(n)
            if self._v73_planning_intent is not None:
                u=np.asarray(self._v73_planning_intent['urgency'],float)
                if u.shape!=(n,) or not np.isfinite(u).all() or np.any((u<0)|(u>1)):
                    return low,high
            real_low,real_high=map(float,baseline.comfort)
            l,h=partial_targets(low,high,current,idle,self.response.last,self.response.sigma,
                self.response.memory,self.response.gain,p,u,v,real_low,real_high,
                two_step=V74_PARTIAL_TWO_STEP)
            original_mask=(low<real_low-.5)&(high>real_high+.5)
            if not np.array_equal(original_mask,(l<real_low-.5)&(h>real_high+.5)):return low,high
            # Preserve native emergency checks jointly per AHU, including other rooms.
            for unit in baseline.ahus:
                sl=self.slices.get(id(unit))
                if sl is None:continue
                if any(self._emergency_risk(current[sl],idle[sl],~original_mask[sl],real_low,real_high,True)):
                    l[sl]=low[sl];h[sl]=high[sl]
            changed=(l!=low)|(h!=high)
            if np.any(changed):
                self._v73_note('partial_steps')
                self._v73_note('partial_room_ticks',int(changed.sum()))
                self._v73_note('partial_millikelvin_total',int(round(1000.*float(((low-l)+(h-high)).sum()))))
            return l,h
        except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError):
            self._v73_note('partial_invalid')
            return low,high

class TransferPolicy(TransferPolicy):
    pass
