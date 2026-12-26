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


def event_aligned_role(history,obs_slot,H,n):
    # Previous matching days only. Use ALL three posterior bins after first
    # positive public headcount on each day, not the unreliable single bin.
    starts=[];weights=[]
    for p,head,valid in history[-10:]:
        if (p.shape[:2]!=(288,n) or head.shape!=(288,) or valid.shape!=(288,) or not valid.all()):continue
        pos=np.flatnonzero(head>0)
        if not len(pos) or pos[0]+3>288:continue
        f=int(pos[0]);y=p[f:f+3]@np.arange(p.shape[2],dtype=float)
        mu=y.mean(axis=0)
        if not np.isfinite(mu).all() or mu.sum()<=0.:continue
        starts.append(f);weights.append(mu)
    if len(starts)<3:return None
    mu=np.mean(weights,axis=0)
    # Room expected share rather than binary whitelist; one prior uniform
    # day worth of mass retains backup coverage for rarer first rooms.
    share=(len(starts)*mu/mu.sum()+1./n)/(len(starts)+1.)
    # Public headcount at the decision describes the interval ending now.
    # Action interval starts a slot later than the decision. A donor already
    # contradicted by observed zero is downweighted smoothly, not dropped.
    starts=np.asarray(starts,dtype=float)
    scale=max(2.,float(np.percentile(starts,75)-np.percentile(starts,25))/1.349)
    relevance=np.exp(-np.minimum(12.,np.maximum(0.,obs_slot-starts)/scale))
    targets=np.arange(obs_slot+2,obs_slot+2+H)
    # Empirical smoothed first-arrival CDF; predictive, not a guarantee.
    z=np.clip((targets[:,None]-starts[None,:])/scale,-30.,30.)
    cdf=(1./(1.+np.exp(-z)))@relevance/relevance.sum()
    return cdf[:,None]*share[None,:]

def room_first_arrival_cdf(history,start,horizon,n):
    """Lower probability envelope P(room has opened by each historical slot).
    For any temporally dependent occupancy sequence:
    P(any occupied bin by t) >= max_{j<=t} P(occupied bin j). Use a trailing
    three-bin smooth posterior to avoid a single spurious high estimate; the
    maximum of such averages stays a lower bound if marginals are calibrated.
    Average previous complete matching days, not the current day's future.
    Consequently this describes a historical model, not ground-truth coverage.
    """
    profiles=[]
    for p,head,valid in history[-10:]:
        if not (p.shape[:2]==(288,n) and valid.all()):continue
        pos=np.flatnonzero(head>0)
        if not len(pos):profiles.append(np.zeros((horizon,n)));continue
        # Aggregate zero is a factual prior-day constraint. Leading zeros
        # supply padding only; no circular wrap across midnight.
        mass=np.where(head[:,None]>0,1.-p[:,:,0],0.)
        x=np.pad(mass,((2,0),(0,0)),constant_values=0.)
        avg=(x[:-2]+x[1:-1]+x[2:])/3.
        cdf=np.maximum.accumulate(avg,axis=0)[start:start+horizon]
        if cdf.shape!=(horizon,n) or not np.isfinite(cdf).all():return None
        profiles.append(cdf)
    return np.mean(profiles,axis=0) if len(profiles)>=3 else None

def physical_recovery_capacity(actor,b,current,idle):
    """Conservative available K/5 min, estimated from V71 room gains, shared
    AHU capacity, tank, supply bounds and net passive drift. No simulator state."""
    rates=np.zeros_like(current);cold=np.zeros_like(current);hot=np.zeros_like(current)
    for j,u in enumerate(b.ahus):
        sl=actor.slices[id(u)];cur=current[sl];gain=actor.response.gain[sl]
        outside=actor.ctx_outdoor[j];tank=actor.ctx_tank
        if not (np.isfinite(tank) and 310<=tank<=350 and np.isfinite(outside)):return None
        mix=.7*np.mean(cur)+.3*outside
        # Local water/reheat and supply-air ceiling, deliberately derated.
        air=actor.AIR*1.10
        airh=np.minimum(air,actor.WATER*max(0.,tank-mix)/max(1.,actor.DISCHARGE-mix))
        qh=np.minimum(airh*np.maximum(0.,actor.DISCHARGE-cur),
            np.maximum(0.,actor.WATER*max(0.,tank-mix)+airh*(mix-cur)))
        qc=air*np.maximum(0.,cur-min(285.,mix))
        drift=idle[sl]-cur
        cold[sl]=np.maximum(.05,.55*gain*qh/(1.+gain*airh)-np.maximum(0.,-drift))
        hot[sl]=np.maximum(.05,.55*gain*qc/(1.+gain*air)-np.maximum(0.,drift))
    return cold,hot

def _firstroom_protect(q,c,i,m,g,s,lo,hi,role,roomcdf,cap):
    """Deadline glide path from a *graded* first-occupancy risk over all rooms.
    We never infer that rooms ranked low will be empty or switch their heat
    off. Pure positive reserve when the native controller is in standby."""
    H=min(13,q.shape[0])
    occ=1.-q[:H,:,0]
    count=q[:H]@np.arange(q.shape[2],dtype=float)
    # Proxy of expected person/room exposure. Occupancy floor gives a surprise
    # singleton meaningful weight, while capped count avoids assuming a large
    # meeting deserves arbitrarily many times as much heating as another space.
    weight=np.clip((occ+np.minimum(1.,count))/2.,0.,1.)
    if role is not None:weight=np.maximum(weight,role)
    # For each possible action-relative time infer native passive shortfall
    # in comfort and recoverable demand necessary to avert it.
    steps=np.arange(H,dtype=float)[:,None]+1.
    drift=i-c
    multiplier=(1.-m[None,:]**steps)/np.maximum(.05,1.-m[None,:])
    coast=c[None,:]+drift[None,:]*multiplier
    error=np.minimum(.75,s[None,:]*np.sqrt(steps))
    cold=np.maximum(0.,lo+error-coast)
    hot=np.maximum(0.,coast+error-hi)
    # A required change per remaining interval; take the most urgent credible
    # weighted deadline. The clipped inner goal never exceeds the true comfort
    # band, unlike speculative mass charging into the opposite temperature edge.
    weighted_heat=weight*cold/steps
    weighted_cool=weight*hot/steps
    if roomcdf is not None and cap is not None:
        # Distinct candidate: act before the earliest credible individualized
        # historical opening slot where native full-service recovery would
        # require ALL remaining time (plus one observation/action lag).
        # No condition can remove native protection or penalize a low-ranked room.
        hr,cr=cap
        heating_eta=np.ceil(cold/hr[None,:])+1
        cooling_eta=np.ceil(hot/cr[None,:])+1
        weighted_heat=np.maximum(weighted_heat,np.where(heating_eta>=steps,roomcdf*cold/steps,0.))
        weighted_cool=np.maximum(weighted_cool,np.where(cooling_eta>=steps,roomcdf*hot/steps,0.))
    heat=np.max(weighted_heat,axis=0)
    cool=np.max(weighted_cool,axis=0)
    heat=np.minimum(heat,np.maximum(0.,lo-i))
    cool=np.minimum(cool,np.maximum(0.,i-hi))
    return heat,cool


class AdaptiveBuildingActor(AdaptiveBuildingActor):
    def _v73_plan_targets(self,b,now,soon,people,low,high,current,idle):
        self._day_first=None
        low,high=super()._v73_plan_targets(b,now,soon,people,low,high,current,idle)
        intent=self._v73_planning_intent
        if not ((now or soon) and people==0. and not self.ctx_eod_off and intent is not None
                and getattr(b,'_v73_complete_mapping',False)
                and not getattr(self,'_v73_planner_blocked',True)):
            return low,high
        try:
            n=len(low);h=self._v72_model.model.trajectory_history;S=int(intent['forecast_slot'])+1;s=S-2
            # Must have observed this day continuously from its first interval,
            # and not yet seen positive public headcount. Unseen future is not
            # assumed vacant, and cached current-day profile is never a label.
            if (not h._current_valid[:s+1].all() or np.any(h._current_h[:s+1]>0)):return low,high
            q=day_count_mixture(h,n,s,S,288,0.)
            if q is None:return low,high
            lo,hi=map(float,b.comfort);r=self.response
            arr=(current,idle,r.memory,r.gain,r.sigma)
            if (not all(x.shape==(n,) and np.isfinite(x).all() for x in arr) or hi-lo<=.4
                or np.any((r.memory<0)|(r.memory>=1)|(r.sigma<0)|(r.gain<=0))):return low,high
            role=event_aligned_role(h._completed[h._group],s,min(13,len(q)),n)
            cdf=room_first_arrival_cdf(h._completed[h._group],S,min(13,len(q)),n)
            cap=physical_recovery_capacity(self,b,current,idle)
            heat,cool=_firstroom_protect(q,*arr,lo,hi,role,cdf,cap)
            # Ignore less than one native .06 kW dispatch quantum. Guard BOTH
            # directions: no accidental extra service for an idle/uncertain room.
            ah=heat>r.gain*.06;ac=cool>r.gain*.06
            self._day_first=(ah,ac,np.where(ah,idle+heat,-np.inf),np.where(ac,idle-cool,np.inf))
            self._v73_note('day_first_eligible_window')
            self._v73_note('day_first_thermal_opportunity_rooms',int((ah|ac).sum()))
            if not now:return low,high
            aa=np.where(ah,np.maximum(low,idle+heat),low)
            zz=np.where(ac,np.minimum(high,idle-cool),high)
            if np.any(aa>zz):return low,high
            self._v73_note('day_first_active_changes',int(((aa!=low)|(zz!=high)).sum()))
            return aa,zz
        except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError,MemoryError):
            self._v73_note('day_first_invalid');self._day_first=None;return low,high

    def _pre_recovery_targets(self,outside,current,idle,sl,b):
        old=super()._pre_recovery_targets(outside,current,idle,sl,b)
        plan=getattr(self,'_day_first',None)
        if plan is None or (old is not None and old[2]):return old
        ah,ac,L,U=plan;ah=ah[sl];ac=ac[sl]
        if not np.any(ah|ac):return old
        # New service can only start inside *public* pre-opening and only on a
        # confirmed modeled deficit. All other rooms use zero direct demand
        # when the original pre-opening AHU action was None.
        if old is None:
            lo,hi=b.comfort
            l=np.minimum(np.full_like(idle,lo-4.),idle)
            u=np.maximum(np.full_like(idle,hi+4.),idle)
        else:
            l,u,_=old
        a=np.where(ah,np.maximum(l,L[sl]),l)
        z=np.where(ac,np.minimum(u,U[sl]),u)
        if np.any(a>z):return old
        self._v73_note('day_first_pre_changes',int(((a!=l)|(z!=u)).sum()))
        return a,z,False

class TransferPolicy(TransferPolicy):
    pass
