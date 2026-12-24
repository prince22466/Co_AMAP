"""Experimental partial-retention/rejoin on measured native precharge lead.

The parent virtual native-water reference and inverse fallback are unchanged.
A real active-service gap is recorded as a failed rejoin, NOT proof of safety.
"""
import math
import numpy as np

class NativeLeadWitness:
    LOW,HIGH=310.,350.
    QUANT=2.*float(np.spacing(np.float32(HIGH)))

    def __init__(self):
        self.prev=None
        self.cooldown=False
        self.started=False
        self.lead=0
        self.tainted=False
        self.native_full=[]
        self.native_other=[]
        self.adverse_after_hold=[]
        self.invalid=False

    def observe(self,tick,target,tank,reference,peak):
        if (tick is None or not all(math.isfinite(x) for x in (target,tank,reference,peak))
                or not self.LOW<=target<=self.HIGH or not self.LOW<=tank<=self.HIGH
                or not self.LOW<=reference<=self.HIGH or peak<0.):
            self.__init__();self.invalid=True;return
        p=self.prev
        if p is None or tick-p['tick']!=1:
            self.__init__();p=None
        if p is not None and not self.tainted and p['peak']==0 and p['target']<p['tank']-self.QUANT and tank<p['tank']-self.QUANT:
            self.cooldown=True
        self.prev=dict(tick=tick,target=target,tank=tank,peak=peak)
        if peak>0:
            # First service after a completely observed lower -> max-target
            # transition. Immediate requests after genuine cooldown count 0.
            if self.cooldown or self.started:
                row=dict(lead=int(self.lead if self.started else 0),tank_at_first_service=float(tank),
                         reference_at_first_service=float(reference),observed_native_cooldown=bool(self.cooldown),
                         prior_intervention=bool(self.tainted))
                if self.tainted:
                    # An earlier observed lead can only lower the safety bound.
                    self.adverse_after_hold.append(row)
                elif self.cooldown:self.native_full.append(row)
                else:self.native_other.append(row)
            self.cooldown=False;self.started=False;self.lead=0;self.tainted=False
            return
        if target==self.HIGH:
            if self.started:self.lead+=1
            elif p is not None and p['target']<self.HIGH and p['peak']==0:
                self.started=True;self.lead=1
        else:self.started=False;self.lead=0

    def mark_change(self):
        self.tainted=True

    def max_extra_K(self,rise_samples):
        if self.invalid or not self.native_full or len(rise_samples)<3:return 0.
        rates=np.asarray(rise_samples,dtype=float)
        if not np.all(np.isfinite(rates)) or np.any(rates<=self.QUANT):return 0.
        # Startup partial rises cannot create positive support, but their earlier
        # service onset is real evidence and can reduce the admissible lead.
        leads=[q['lead'] for q in self.native_full+self.native_other+self.adverse_after_hold]
        # Reserve one observed-control and one actuation interval; larger
        # empirical lead variation costs correspondingly more reserve.
        # The incomplete/startup tank-warm lead is not another full-cycle
        # draw from the comparable cooldown duration distribution. It still
        # caps the admissible lead directly; estimate variability from full
        # native cycles and any observed earlier service after an intervention.
        complete=[q['lead'] for q in self.native_full+self.adverse_after_hold]
        reserve=max(2,max(complete)-min(complete))
        return max(0.,min(leads)-reserve)*(float(rates.min())-self.QUANT)


def _rejoin_no_flow_target(native,reference,actual,rise,fall):
    """Keep retained water unraised until lower native reference catches it."""
    if not (310.<=reference<=actual<=350. and native>reference and rise>0. and fall>0.):
        return None
    next_ref=min(native,reference+rise)
    # If stock reaches our warmer tank now, request exactly that one-step
    # reference target, NOT native high, which would advance us by extra slew.
    return min(native,max(actual,next_ref)) if actual<=native else None


class AdaptiveBuildingActor(AdaptiveBuildingActor):
    def reset(self):
        super().reset()
        self._join_lead=NativeLeadWitness()
        self.join_floor_steps=0;self.join_wait_steps=0;self.join_denied_steps=0
        self.join_active_gap_steps=0;self.join_max_active_gap_K=0.
        self.join_unverified_steps=0;self.join_max_floor_K=310.
        self._join_gap_possible=False;self._join_broken=False
        self.join_events=[]

    def apply(self,b,obs,nominal):
        hod,dow=self._decode_time(b,obs)
        tick=288*dow+round(12*hod)%288 if dow is not None and math.isfinite(hod) else None
        prior=self._tank_hold_tick
        same=tick is not None and prior is not None and (tick-prior)%(7*288)==1 and self.baseline is b
        if not same:
            if self.baseline is b and self._join_gap_possible:
                self.join_unverified_steps+=1;self._join_broken=True
            self._join_lead=NativeLeadWitness()
        return super().apply(b,obs,nominal)

    def _water_supply_command(self,b,peak,outdoor,temperature,tank,now,soon):
        before=self.tank_hold_steps
        proposal=super()._water_supply_command(b,peak,outdoor,temperature,tank,now,soon)
        self.tank_hold_steps=before
        native=self._service_native
        ref=self._service_reference
        if native is None or not math.isfinite(native):
            if self._join_gap_possible:self.join_unverified_steps+=1;self._join_broken=True
            return proposal
        base=(native-330.)/20.
        if self._service_rates is None or ref is None:
            # Learn observed lead even before slew is identified; prior real tank
            # is the only supported native reference until first intervention.
            if not self._join_gap_possible and math.isfinite(tank):
                self._join_lead.observe(self._tank_hold_abs if self._tank_hold_tick is not None else None,native,tank,tank,peak)
            elif self._join_gap_possible:
                self.join_unverified_steps+=1;self._join_broken=True
            return base
        self._join_lead.observe(self._tank_hold_abs if self._tank_hold_tick is not None else None,native,tank,ref,peak)
        gap=tank-ref
        # Empirical rejoin is evaluated at the real first water input BEFORE the
        # post-command slew. Any active gap invalidates claimed rejoin safety.
        if peak>0.:
            if gap>NativeLeadWitness.QUANT:
                self.join_active_gap_steps+=1
                self.join_max_active_gap_K=max(self.join_max_active_gap_K,float(gap))
                self._join_broken=True
                self.join_events.append((self._tank_hold_abs,'ACTIVE_GAP',float(tank),float(ref),float(native),float(peak)))
            return base # inherited compensation remains diagnostic fallback only
        if gap<=NativeLeadWitness.QUANT:
            self._join_gap_possible=False
        rise,fall=self._service_rates
        if gap>NativeLeadWitness.QUANT and native>ref:
            desired=_rejoin_no_flow_target(native,ref,tank,rise,fall)
            if desired is not None and desired<native-1.e-6:
                final=float(np.float32((desired-330.)/20.))
                self._join_gap_possible=True;self.join_wait_steps+=1
                self.join_events.append((self._tank_hold_abs,'REJOIN',float(tank),float(ref),float(native),330.+20.*final))
                self._join_lead.mark_change()
                return final
        # Parent's actual storage economics is a necessary condition, not an
        # authorization to hold all known inventory.
        if proposal<=base or self._join_broken:return base
        extra=self._join_lead.max_extra_K(self._service_rise)
        desired=min(float(tank),float(native+extra),330.+20.*float(proposal))
        if desired<=native+1.e-6:
            self.join_denied_steps+=1
            return base
        final=float(np.nextafter(np.float32((desired-330.)/20.),np.float32(-np.inf)))
        if final<=base:
            self.join_denied_steps+=1
            return base
        self.tank_hold_steps+=1;self.join_floor_steps+=1;self._join_gap_possible=True
        self.join_max_floor_K=max(self.join_max_floor_K,330.+20.*final)
        self._join_lead.mark_change()
        self.join_events.append((self._tank_hold_abs,'FLOOR',float(tank),float(ref),float(native),330.+20.*final))
        return final
