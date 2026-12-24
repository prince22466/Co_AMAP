"""Public-only precharge evidence. No score, room identities, dates or simulator internals."""
import math
import numpy as np

class NativePrechargeEvidence:
    # Competition command bounds; not inferred room/weather-specific tuning.
    LOW, HIGH = 310.,350.
    QUANT = 2. * float(np.spacing(np.float32(HIGH)))

    def __init__(self):
        self.last = None
        self.cycle = None
        self.completed = []
        self.after_hold = []
        self.short_or_unsupported = False
        self.local_rate_lower = None

    def _need(self,rate):
        # Full supported setpoint span, not just the previously observed partial cooling.
        # One extra control interval allows the decision witness of reached temperature;
        # never take target on an inferred update that has not been observed.
        return math.ceil((self.HIGH-self.LOW)/rate)+1 if rate is not None and rate>0. else None

    def observe(self,tick,target,tank,peak):
        if (tick is None or not all(math.isfinite(q) for q in (target,tank,peak))
                or not self.LOW<=tank<=self.HIGH or not self.LOW<=target<=self.HIGH
                or peak<0.):
            self.__init__();return
        prev=self.last
        if prev is None or tick-prev['tick']!=1:
            self.__init__()
            prev=None
        c=self.cycle
        # The t sensor witnesses prior commands; use only true native, no-flow,
        # unsaturated upward transitions. A hold-tainted cycle never trains.
        if c is not None and prev is not None and not c['held']:
            if prev['peak']==0. and prev['target']==self.HIGH and prev['tank']<self.HIGH-self.QUANT:
                if tank<self.HIGH-self.QUANT:
                    # Include zero/negative unsupported slew: cannot call it a known rate.
                    c['rates'].append(tank-prev['tank'])
                # Arrival exactly at the physical cap is censored, not a full-rate sample.
            if prev['peak']==0. and tank<c['origin']-self.QUANT:
                c['cooled']=True
                c['trough']=min(c['trough'],tank)
        self.last={'tick':tick,'target':target,'tank':tank,'peak':float(peak),'held':False}
        if peak>0.:
            if c is not None:
                if c['held']:
                    # No positive training after intervention. A shorter future native
                    # precharge than the conservative requirement invalidates authorization.
                    need=self._need(self.local_rate_lower)
                    bad=(need is None or c['lead']<need or tank<self.HIGH-self.QUANT)
                    self.after_hold.append({'lead':c['lead'],'required':need,'tank_before_valve':float(tank),'short':bool(bad)})
                    if bad:self.short_or_unsupported=True
                else:
                    # A complete cycle must include real cooling and a full setpoint
                    # reached in causal sensor data before the very first positive valve.
                    rate=min(c['rates'])-self.QUANT if len(c['rates'])>=3 else None
                    rate=rate if rate is not None and rate>0. else None
                    need=self._need(rate)
                    good=(c['cooled'] and need is not None and c['lead']>=need and tank>=self.HIGH-self.QUANT)
                    row=dict(lead=c['lead'],required=need,tank_before_valve=float(tank),cooldown_origin=c['origin'],
                             trough=c['trough'],native_cooling_seen=bool(c['cooled']),warming_samples=len(c['rates']),
                             min_observed_slew=float(min(c['rates'])) if c['rates'] else None,lower_slew=rate,confirmed_safe=bool(good))
                    self.completed.append(row)
                    if not good:self.short_or_unsupported=True
                    elif self.local_rate_lower is None:self.local_rate_lower=float(rate)
                    else:self.local_rate_lower=min(self.local_rate_lower,float(rate))
                self.cycle=None
            return
        if target<tank-self.QUANT:
            if c is None:
                c=self.cycle={'held':False,'cooled':False,'origin':float(tank),'trough':float(tank),'lead':0,'rates':[]}
            # Interrupted precharge cannot be reused as continuous no-flow lead.
            c['lead']=0;c['rates'].clear()
        elif c is not None:
            if target==self.HIGH:
                c['lead']+=1
            else:
                c['lead']=0;c['rates'].clear()

    def authorize(self):
        if self.last is None or self.cycle is None or self.last['peak']>0. or self.short_or_unsupported:
            return False
        need=self._need(self.local_rate_lower)
        return bool(need is not None and self.completed and all(x['confirmed_safe'] and x['lead']>=need for x in self.completed))

    def mark_hold(self):
        # Keep the cycle's "tainted" state across multiple accepted holds and
        # restored native steps, until a positive valve terminates that cycle.
        if self.cycle is None or self.last is None or not self.authorize():
            raise ValueError('hold without supported native cycle')
        self.cycle['held']=True
        self.last['held']=True
