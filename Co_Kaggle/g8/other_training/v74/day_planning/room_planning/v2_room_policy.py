"""Whole-day room-count reservations (causal research extension to V72).
V72 supplies its current posterior, action-bin vacancy, and the original +60
distribution. Historical inputs are completed original room-count posteriors,
not simulator room-occupancy labels. No future headcount or weather is used."""
import numpy as np


def day_count_mixture(hist,n,observed_slot,start,stop,head):
    """Distribution for each room over each remaining requested same-day bin.
    V72's matching cost uses its frozen room/building trajectory distances at
    2/6 h and cumulative day prefix plus a lag/recency prior. This extension
    uses the observed prefix INCLUDING the latest reading and renormalizes at
    each target slot over complete historical days with a valid shifted bin.
    A predictor for lead=12 so constructed need not exactly equal native V72;
    the selector still consults the unmodified V72 +60 head explicitly.
    """
    if not (0<=observed_slot<start<stop<=288 and hist._group in (0,1)
            and not hist._future_disabled_day):return None
    valid_days={id(d[0]) for d in hist._completed[hist._group] if np.all(d[2])}
    if len(valid_days)<3:return None
    source=hist._candidates
    active=[j for j,(d,off,pen) in enumerate(source) if id(d[0]) in valid_days
            and 0<=observed_slot+off<288 and d[2][observed_slot+off]]
    if not active:return None
    K=max(source[j][0][0].shape[2] for j in active)
    H=stop-start
    if n<1 or K<1 or H*n*K*8*3>V72_TRAJECTORY_SCRATCH_BYTES:return None
    # Use AT MOST one donor directly in memory, never D*H*R*K.
    sums=[hist._ratio(a)[active,:] for a in (hist._sum24,hist._sum72,hist._sum_all)]
    d24,d72,day=sums;den=hist._sum72[active,:,1]
    err=den/(den+3.)*(.2*d24+.5*d72+.3*day)
    donor_h=np.array([source[j][0][1][observed_slot+source[j][1]] for j in active])
    diff=((head-donor_h)/(1.+.5*(head+donor_h)))**2
    adj=err[:,-1]+.35*diff
    penalty=np.array([source[j][2] for j in active])
    logits=-6.*(.65*err[:,:n]+.35*adj[:,None])+penalty[:,None]
    if not np.isfinite(logits).all():return None
    w=np.exp(logits-logits.max(axis=0))
    total=np.zeros((H,n),dtype=float)
    prob=np.zeros((H,n,K),dtype=float)
    for k,j in enumerate(active):
        (p,_,valid),ofs,_=source[j]
        first=max(start,-ofs);last=min(stop,288-ofs)
        if last<=first:continue
        L=slice(first-start,last-start)
        P=p[first+ofs:last+ofs]
        if P.shape[1]!=n:return None
        total[L]+=w[k]
        prob[L,:,:P.shape[2]]+=P*w[k][None,:,None]
    if np.any(total<=0.) or not np.isfinite(total).all():return None
    # Posterior storage is fp32. Normalize count mass for every time/room.
    if not np.allclose(prob.sum(-1),total,rtol=3.e-6,atol=1.e-7):return None
    prob/=prob.sum(-1,keepdims=True)
    if np.any((prob<-1e-10)|(prob>1.+1e-10)) or not np.isfinite(prob).all():return None
    return prob


def day_reservation(dist):
    """Compute person-weighted reservations and per-room first duty deadline.
    .2 expected occupants weighs multi-person sessions more heavily than
    single-person events at the same occupancy probability; also protect
    uncertain tails that put >=20% mass on any occupancy. No p across adjacent
    bins is multiplied (the time marginals are not independent)."""
    mass=1.-dist[:,:,0];expected=dist@np.arange(dist.shape[2],dtype=float)
    reserved=(mass>=.2)|(expected>=.2)
    reserved[-1]=True # midnight / right edge is never unbounded free time
    return np.argmax(reserved,axis=0),expected,mass


class AdaptiveBuildingActor(AdaptiveBuildingActor):
    def _v73_plan_targets(self,b,now,soon,people,low,high,current,idle):
        low,high=super()._v73_plan_targets(b,now,soon,people,low,high,current,idle)
        intent=self._v73_planning_intent
        if not (now and not self.ctx_empty and not self.ctx_eod_off and people>0. and intent is not None
                and getattr(b,'_v73_complete_mapping',False)
                and not getattr(self,'_v73_planner_blocked',True)):return low,high
        try:
            cp=self._v72_prediction
            ac=1.-np.asarray(cp['vacancy_action'],float)
            n=len(low);h=self._v72_model.model.trajectory_history
            S=int(intent['forecast_slot'])+1
            q=day_count_mixture(h,n,S-2,S,288,float(people))
            if q is None:self._v73_note('day_mix_abstain');return low,high
            delay,expected,mass=day_reservation(q)
            p0=np.asarray(intent['current_occupancy_mass'])
            p6=np.asarray(intent['future60_occupancy_mass'])
            r=self.response;lo,hi=map(float,b.comfort)
            s=np.asarray(r.sigma);g=np.asarray(r.gain);m=np.asarray(r.memory)
            if (any(x.shape!=(n,) or not np.isfinite(x).all() for x in
                    [ac,p0,p6,s,g,m,low,high,current,idle,r.last]) or any(np.any((p<0.)|(p>1.)) for p in (ac,p0,p6))
                or np.any((g<=0.)|(s<0.)|(m<0.)|(m>=1.)) or hi-lo<=1.):
                self._v73_note('day_mix_bad_sensor');return low,high
            mask=(low<lo-.5)&(high>hi+.5)
            # Uncertain or positive current evidence is never a reason to
            # coast. At actionable late deadlines the native V72 +60 head must
            # independently corroborate low occupancy. Keep plausible early
            # returns as service reservations regardless of +60 marginal.
            use=(low>=lo)&(high<=hi)&(p0<.20)&(ac<.20)&((delay<9)|(p6<.20))
            use&=(r.last>=lo)&(r.last<=hi)&(current>=lo)&(current<=hi)
            drift=idle-current
            slack=np.maximum(0.,delay-2) # reserve 10 min for feedback/actuation
            rate=np.maximum(0.,g*.5/(1.+g*.5)-2.*s-np.abs(drift))
            budget=np.maximum(0.,np.minimum(.4,rate*slack)-np.maximum(2.*s,np.abs(drift)*m))
            conf=1.-np.maximum.reduce([p0,ac,mass[0],np.minimum(1.,expected[0])])
            de=budget*conf
            a=np.where(use&(delay>=3),np.maximum(np.minimum(low,idle),lo-de),low)
            z=np.where(use&(delay>=3),np.minimum(np.maximum(high,idle),hi+de),high)
            # Distinct approach/reopening action: an already thermally exposed
            # room receives a risk-weighted *terminal reserve* when its expected
            # count is rising, rather than always pressing the comfort target.
            # Incorporate the moving pulse: pre-opening/return profile must
            # cross at least 0.5 expected person and rise by >=0.25 people,
            # with a physically relevant adverse drift. Native standby windows,
            # vacancy classifications, observed-present rooms and no-demand
            # zones are unchanged. Sign is determined by thermal forecast.
            early=min(13,len(expected));lead=np.argmax(expected[:early]>=.5,axis=0)
            future=(expected[:early].max(axis=0)>=.5)&(expected[:early].max(axis=0)-expected[0]>=.25)
            peak=np.max(expected[:early],axis=0)
            close=(p0<.5)&(ac<.5)&(expected[0]<.5)&(~mask)&(low>=lo)&(high<=hi)
            # Use projected short-memory change across ETA to reserve sufficient
            # distance inside comfort before observed arrival, not a calendar
            # threshold. Bounded by <=.4 K and >=0; cannot narrow across itself.
            tendency=drift*(1.-np.power(m,lead+1))/np.maximum(1.-m,1e-6)
            res=np.minimum(.4,np.minimum((hi-lo)/4.,np.maximum(0.,np.abs(tendency)-s)))*np.minimum(1.,peak)
            pre=future&close&(lead>=1)&(lead<=12)
            a=np.where(pre&(drift<0)&(idle<=low),np.maximum(low,lo+res),a)
            z=np.where(pre&(drift>0)&(idle>=high),np.minimum(high,hi-res),z)
            if np.any(a>z) or not np.array_equal((a<lo-.5)&(z>hi+.5),mask):return low,high
            for unit in b.ahus:
                sl=self.slices[id(unit)]
                if any(self._emergency_risk(current[sl],idle[sl],~mask[sl],lo,hi,True)):
                    a[sl]=low[sl];z[sl]=high[sl]
            ch=(a!=low)|(z!=high)
            self._v73_note('day_mix_evaluated')
            self._v73_note('day_mix_horizon_room_slots',q.shape[0]*n)
            self._v73_note('day_mix_softened_room_ticks',int((ch&~pre).sum()))
            self._v73_note('day_mix_rising_reserved_room_ticks',int((ch&pre).sum()))
            return a,z
        except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError,MemoryError):
            self._v73_note('day_mix_invalid');return low,high

class TransferPolicy(TransferPolicy):
    pass
