"""Research: schedule room coasting and recoverability across an entire known-pattern day.
Only completed posterior arrays and current-sensor inference; no true room counts,
future day traces, scenario IDs or wall-clock lookup tables."""
import numpy as np


def room_day_windows(hist, room_count):
    # Upper envelope of observed prior-day occupancy: one plausible occupied
    # historical day is sufficient to move the reservation earlier.
    profiles=[]
    for p,h,v in hist[-10:]:
        if (p.ndim!=3 or p.shape[:2]!=(288,room_count) or p.shape[2]<1
            or h.shape!=(288,) or v.shape!=(288,) or not np.all(v)): continue
        z=np.asarray(p[:,:,0],float)
        if not np.isfinite(z).all() or np.any((z<0.)|(z>1.)):return None
        profiles.append(1.-z)
    if len(profiles)<3:return None
    upper=np.max(profiles,axis=0)
    # A reservation is an occupancy possibility, NOT a factual arrival.
    reservation=upper>=.20
    # Whole-day backwards pass. Last slot is always reserved: do not
    # extrapolate beyond observation-day or manufacture late-day free time.
    deadline=np.empty((288,room_count),np.int16)
    deadline[-1]=287
    for j in range(286,-1,-1):
        deadline[j]=np.where(reservation[j],j,deadline[j+1])
    return upper, deadline


def plan_room_targets(lo,hi,now,idle,meas,sigma,mem,gain,prob_now,prob_next,p60,
                      upper,next_slot,k,lo_true,hi_true):
    """Use one bidirectional service envelope per room, receding every 5 min.
    Relax only the currently demanded side, and not across the parent's
    binary vacancy threshold; neither plant schedule nor protection is changed."""
    l,h,c,i,m,s,r,g,p0,p1,p6,u,deadline=map(np.asarray,
        (lo,hi,now,idle,meas,sigma,mem,gain,prob_now,prob_next,p60,upper,next_slot))
    if (l.ndim!=1 or any(x.shape!=l.shape or not np.isfinite(x).all() for x in [h,c,i,m,s,r,g,p0,p1,p6,u,deadline]) or not np.isfinite(l).all()
        or not np.isfinite([lo_true,hi_true]).all() or hi_true-lo_true<=1.
        or any(np.any((p<0.)|(p>1.)) for p in (p0,p1,p6,u))
        or np.any((s<0.)|(r<0.)|(r>=1.)|(g<=0.)) or np.any(l>h)):
        return l,h
    delay=deadline-k
    # Protect any candidate arrival now, on next-action bin, in the hour
    # head, or in previously occupied slots. No inference of physical vacancy.
    confidence=1.-np.maximum.reduce([p0,p1,p6,u])
    eligible=(confidence>.8)&(delay>=3)&(l>=lo_true)&(h<=hi_true)
    eligible&=(m>=lo_true)&(m<=hi_true)&(c>=lo_true)&(c<=hi_true)
    # Keep both the one-step idle projection and decaying passive trend
    # from indicating an emergency. Restore the native envelope ahead of a
    # predicted return by reserving two full bins for sensing and actuation.
    drift=i-c
    usable=np.maximum(0.,delay-2.)
    net=np.maximum(0.,g*.5/(1.+g*.5)-2.*s-np.abs(drift))
    # .5 kW is a common *conservative modeled* unit of recovery per zone,
    # not a measured plant capability. Predicted recoverability is not proof.
    available=np.minimum(.40,np.maximum(0.,net)*usable)
    spread=(np.maximum.reduce([s*2.,np.abs(drift)*r,s*0.]))
    # Quantities are relative to the real comfort boundary, not the native
    # controller's optional inner comfort margin.
    grace=available*confidence
    grace=np.maximum(0.,grace-spread)
    hl=np.maximum(l-np.maximum(i,lo_true-grace),0.)
    hh=np.maximum(np.minimum(i,hi_true+grace)-h,0.)
    a=np.where(eligible,l-hl,l)
    z=np.where(eligible,h+hh,h)
    return a,z


class AdaptiveBuildingActor(AdaptiveBuildingActor):
    def reset(self):
        super().reset()
        self._day_room_cache=None

    def _v73_plan_targets(self,b,now,soon,people,low,high,current,idle):
        low,high=super()._v73_plan_targets(b,now,soon,people,low,high,current,idle)
        intent=self._v73_planning_intent
        if not(now and not self.ctx_empty and not self.ctx_eod_off and people>0. and intent is not None
               and not getattr(self,'_v73_planner_blocked',True)
               and getattr(b,'_v73_complete_mapping',False)):return low,high
        try:
            cp=self._v72_prediction
            ac=1.-np.asarray(cp['vacancy_action'],float)
            n=len(low)
            h=self._v72_model.model.trajectory_history;days=h._completed[h._group]
            # Completed buffers are immutable, unlike the evolving new day.
            cache=getattr(self,'_day_room_cache',None)
            key=(h._group,n,len(days),id(days[-1][0]))
            if cache is None or cache[0]!=key:
                cache=(key,room_day_windows(days,n))
                self._day_room_cache=cache
            if cache[1] is None:return low,high
            upper,deadline=cache[1]
            slot=int(intent['forecast_slot'])+1
            u=upper[slot];end=deadline[slot]
            a,z=plan_room_targets(low,high,current,idle,self.response.last,self.response.sigma,
                self.response.memory,self.response.gain,intent['current_occupancy_mass'],ac,
                intent['future60_occupancy_mass'],u,end,slot,*b.comfort)
            lreal,hreal=b.comfort
            mask=(low<lreal-.5)&(high>hreal+.5)
            if not np.array_equal((a<lreal-.5)&(z>hreal+.5),mask):return low,high
            for unit in b.ahus:
                sl=self.slices[id(unit)]
                if any(self._emergency_risk(current[sl],idle[sl],~mask[sl],lreal,hreal,True)):
                    a[sl]=low[sl];z[sl]=high[sl]
            ch=(a!=low)|(z!=high)
            self._v73_note('day_room_clock_evaluations',n)
            self._v73_note('day_room_low_risk_slots',int(np.count_nonzero((u<.2)&(end-slot>=3))))
            self._v73_note('day_room_adjusted',int(ch.sum()))
            return a,z
        except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError):
            self._v73_note('day_room_invalid')
            return low,high

class TransferPolicy(TransferPolicy):
    pass
