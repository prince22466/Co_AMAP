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

# Independent V68 experimental variant; append this class after V68, then
# TransferPolicy resolves the final AdaptiveBuildingActor at construction.
class AdaptiveBuildingActor(AdaptiveBuildingActor):
    """Retain already stored sensible heat when recurrent service justifies it.

    No modification to active heating, AHU actions, ventilation, thermal model,
    candidate scoring, pumps, or room targets. A tank is insulated; actively
    requesting a colder tank and reheating it a few hours later wastes its
    stored energy. Compare expected avoided inventory discard with an upper
    estimate of the incremental shell loss. Use only observed temperatures,
    commands, the public schedule and prior heat requests. Fail closed if data
    or slew evidence is missing. Physical constants are the published Boiler
    defaults, not fitted per-building configurations.
    """

    def reset(self):
        super().reset()
        self._tank_hold_tick = None
        self._tank_hold_abs = 0
        self._tank_hold_days = {}
        self._tank_hold_rates = []
        self.tank_hold_steps = 0
        self.precharge = NativePrechargeEvidence()
        self.precharge_denied_steps = 0

    def apply(self,b,obs,nominal):
        hod,dow=self._decode_time(b,obs)
        tick=288*dow+round(12*hod)%288 if dow is not None and math.isfinite(hod) else None
        previous=self._tank_hold_tick
        if tick is None or previous is None or (tick-previous)%(7*288)!=1 or self.baseline is not b:
            self._tank_hold_days.clear()
            self._tank_hold_rates.clear()
            self.precharge = NativePrechargeEvidence()
            self._tank_hold_abs=tick if tick is not None else 0
        else:
            self._tank_hold_abs+=1
        self._tank_hold_tick=tick
        result=super().apply(b,obs,nominal)
        # Base reset on first building clears the tick; restore it only after
        # the initial call, without crediting heat or a missing transition.
        if self._tank_hold_tick is None and self.response is not None:
            self._tank_hold_tick=tick
            self._tank_hold_abs=tick if tick is not None else 0
        return result

    def _water_supply_command(self,b,peak,outdoor,temperature,tank,now,soon):
        native=super()._water_supply_command(b,peak,outdoor,temperature,tank,now,soon)
        self.precharge.observe(self._tank_hold_abs if self._tank_hold_tick is not None else None,
                               330.+20.*native,tank,peak)
        # The old command and previous measured tank are still available here.
        if (self._tank_hold_tick is None or self.hvac_id is None or self.hvac_id.is_ashp
                or self.instant_boiler is not False or not math.isfinite(tank)
                or not 310.<=tank<=350. or not math.isfinite(self.previous_tank)
                or self.last_tank_cmd is None or not 310.<=self.previous_tank<=350.
                or not 0<=b.morning<b.evening<=24):
            return native
        prev=float(self.previous_tank)
        if self.last_tank_cmd < prev-2. and prev-tank>0.02 and prev-tank<=5.:
            self._tank_hold_rates.append(prev-tank)
            self._tank_hold_rates=self._tank_hold_rates[-8:]
        day=self._tank_hold_abs//288
        days=self._tank_hold_days
        for k in list(days):
            if k<day-6:del days[k]
        if day not in days:days[day]=[False,False,False]
        rec=days[day]
        # A partial day may provide positive evidence, but negative evidence
        # requires having observed its opening and end of service.
        if soon and not now:rec[0]=True
        if peak>0. and (now or soon):rec[1]=True
        if rec[0] and self.ctx_hod>=b.evening and not now and not soon:rec[2]=True
        if peak>0. or len(self._tank_hold_rates)<3 or not any(v[1] for v in days.values()):return native
        target=330.+20.*native
        if target>=tank-1e-6:return native
        # Predict recurrence from positive requests and complete no-heat days,
        # with a uniform Beta prior (no city/date/building lookup).
        pos=sum(int(v[1]) for v in days.values())
        neg=sum(int(v[0] and v[2] and not v[1]) for v in days.values())
        heat_probability=(1.+pos)/(2.+pos+neg)
        # Time to next public scheduled opening; preserve across a normal
        # overnight only if expected energy saved pays for shell heat loss.
        hod=self.ctx_hod;wd=self._tank_hold_tick//288
        if not math.isfinite(hod):return native
        if self.hours_until_next_occupancy is not None and self.hours_until_next_occupancy>0.:
            hours=self.hours_until_next_occupancy
        else:
            days_ahead=0 if hod<b.morning and wd<5 else 1
            while (wd+days_ahead)%7>=5:days_ahead+=1
            hours=b.morning+24.*days_ahead-hod
        if not 0.<hours<=7.*24.:return native
        cooling_rate=float(np.median(self._tank_hold_rates)) # K per 5 min, observed
        discard=min(tank-target,cooling_rate*12.*hours)
        # Sensible tank storage [kWh/K] and shell heat conductance [kW/K]
        # follow the documented default 1.5 m³ boiler, R=.5 m, L=2 m,
        # insulation=.06 m, k=.067 W/(m K), film h=5.6 W/(m² K).
        C=1.5*1000.*4180./3.6e6
        UA=2.*math.pi*2./(math.log(.56/.5)/.067+1./5.6/.56)/1000.
        expected_reheat=heat_probability*C*discard
        extra_shell=UA*(tank-target)*hours # overestimates gradual cooling
        if expected_reheat<=extra_shell:return native
        # Command no higher than the already measured inventory; avoid
        # inadvertent tiny upward rounding in the normalized float32 command.
        hold=float(np.nextafter(np.float32((tank-330.)/20.),np.float32(-np.inf)))
        hold=float(np.clip(hold,-1.,1.))
        if hold<=native:return native
        if not self.precharge.authorize():
            self.precharge_denied_steps += 1
            return native
        self.precharge.mark_hold()
        self.tank_hold_steps+=1
        return hold
