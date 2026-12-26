"""Research oracle schedule. Not a competition-deployable input/interface."""
_ORACLE_ARM='disabled'
_ORACLE_PLAN=None

class _OracleTankGuard(V71TankSafety):
    def prepare(self, baseline, obs, actor):
        old=self.rate_transition_contradictions
        super().prepare(baseline,obs,actor)
        actor._oracle_blocked=bool(not self.valid or self.rate_transition_contradictions!=old
            or self.fault_latched or self.outstanding_unverified or self.actual!=self.reference)

class AdaptiveBuildingActor(AdaptiveBuildingActor):
    def _oracle_note(self,k,n=1):
        self._oracle_diag[k]=self._oracle_diag.get(k,0)+int(n)

    def _oracle_info(self,baseline,people,lead):
        """One-day exact planned per-room occupancy; no future weather/state."""
        p=_ORACLE_PLAN
        if _ORACLE_ARM=='disabled' or p is None:return None
        t=getattr(self,'_oracle_tick',-1)
        if not (p['start']<=t<p['end']):return None
        self._oracle_note('inside_day_calls')
        if getattr(self,'_oracle_blocked',True):
            self._oracle_note('storage_abstention');return None
        k=t-p['start']
        # All planned bins belong to this day. Index k+1 is the exact
        # reward interval for decision t; never fetch tomorrow or yesterday.
        last=k+1+lead//5
        if last>=288:
            self._oracle_note('day_boundary_abstention');return None
        b=np.asarray(p['bins'],dtype=float)
        rev={i:key for key,i in baseline.fields.items()}
        names=[rev[z['temperature']].split('_zone_air_temperature_sensor')[0].replace('VAV_','room_',1)
               for u in baseline.ahus for z in u['zones']]
        if names!=p['room_names']:
            self._oracle_note('room_mapping_mismatch');return None
        if b.shape!=(288,len(names)) or len(names)==0 or not math.isfinite(people) or people<0.:
            self._oracle_note('invalid_input');return None
        # The real public aggregate remains authoritative; compare only
        # preceding within-day bin where known. No previous-day oracle.
        if (k==0 and people>0.) or (k>0 and float(b[k-1].sum())!=float(people)):
            self._oracle_note('aggregate_mismatch');return None
        if self.response is None or self.baseline is not baseline:
            self._oracle_note('invalid_input');return None
        r=self.response
        arrays=(r.gain,r.sigma,r.last)
        if any(np.asarray(x).shape!=(len(names),) or not np.isfinite(x).all() for x in arrays) or np.any(r.gain<=0.):
            self._oracle_note('invalid_input');return None
        mandatory=np.any(b[max(0,k-1):k+2]>0.,axis=0)
        f=(b[k+1:last+1]>0.)
        avail=np.any(f,axis=0)
        delay=np.where(avail,np.argmax(f,axis=0),lead//5+2)
        delay=np.where(mandatory,0,delay)
        return mandatory,mandatory|avail,delay

    def _oracle_vacant(self,baseline,now,soon,people,empty,eod_off,vacant):
        # Mask arm only alters service targets inside the original native
        # occupied schedule and never changes standby/pre-recovery call flow.
        if _ORACLE_ARM!='oracle-mask' or not (now and not empty and not eod_off):
            return vacant
        try:
            q=self._oracle_info(baseline,people,60)
        except (ValueError,TypeError,ArithmeticError,AttributeError,IndexError):
            return vacant
        if q is None:return vacant
        mandatory,near,_=q
        planned=~near
        self._oracle_note('supported_calls')
        self._oracle_note('changed_vacancy_rooms',np.count_nonzero(planned!=vacant))
        return planned

    def _oracle_day_targets(self,baseline,now,soon,people,low,high,current,idle):
        # Lead arms adjust targets and service only after the native thermal
        # predictor, schedule tracking and targets have been executed normally.
        # Original native dispatch computes legal actions and physical pending.
        if _ORACLE_ARM not in ('oracle-lead60','oracle-lead120'):
            return low,high,now,soon
        lead=60 if _ORACLE_ARM=='oracle-lead60' else 120
        try:
            q=self._oracle_info(baseline,people,lead)
        except (ValueError,TypeError,ArithmeticError,AttributeError,IndexError):
            return low,high,now,soon
        if q is None:return low,high,now,soon
        mandatory,near,delay=q
        if not all(np.isfinite(v).all() for v in (low,high,current,idle)):
            self._oracle_note('invalid_input');return low,high,now,soon
        lo,hi=map(float,baseline.comfort)
        if hi-lo<=.4:return low,high,now,soon
        margin=np.clip(self.base_margin+self.sigma_mult*self.response.sigma,.02,min(.10,.5*(hi-lo)))
        # Retain native safety tails and bounded vacancy widening. Rooms
        # currently/soon occupied are never relaxed vs native targets.
        widen=float(self.vacant_widen_k if self.tail_safe else 4.)
        target_lo=np.minimum(low,lo-widen)
        target_hi=np.maximum(high,hi+widen)
        goal_lo=lo+margin
        goal_hi=hi-margin
        outside=np.concatenate([np.full(len(u['zones']),self.ctx_outdoor[j])
                                for j,u in enumerate(baseline.ahus)])
        # Only known tariff and currently observed ambient can be used.
        # A cold-gas preheat is not credited with electric price arbitrage.
        if _ORACLE_ARM=='oracle-lead120':
            p=_ORACLE_PLAN;k=getattr(self,'_oracle_tick')-p['start']
            # Day-ahead schedule is local simulator day, with known UTC
            # tariff in organizer. Test cases have no UTC shift. Prereg
            # includes fixed weekdays; candidate comparison never sees weather.
            prices=self.WEEKDAY_PRICE if self.ctx_weekday else self.WEEKEND_PRICE
            hour=(k//12)%24
            future_hr=((k+1+delay)//12)%24
            cheap=np.asarray(prices)[hour]<np.asarray(prices)[future_hr]
            reserve=near&~mandatory&cheap&(outside>hi+2.)&(goal_hi-goal_lo>.5)
            goal_hi=np.where(reserve,goal_hi-.25,goal_hi)
            self._oracle_note('priced_reserve_rooms',np.count_nonzero(reserve))
        steps=np.maximum(1.,delay.astype(float))
        step_lo=np.where(idle>=goal_lo,goal_lo,np.minimum(goal_lo,current+np.maximum(0.,goal_lo-current)/steps))
        step_hi=np.where(idle<=goal_hi,goal_hi,np.maximum(goal_hi,current-np.maximum(0.,current-goal_hi)/steps))
        step_lo=np.where(mandatory,goal_lo,step_lo)
        step_hi=np.where(mandatory,goal_hi,step_hi)
        target_lo=np.where(near,np.maximum(low,step_lo),target_lo)
        target_hi=np.where(near,np.minimum(high,step_hi),target_hi)
        if not np.isfinite(target_lo).all() or not np.isfinite(target_hi).all() or np.any(target_lo>target_hi):
            self._oracle_note('invalid_target');return low,high,now,soon
        self._oracle_note('supported_calls')
        self._oracle_note('changed_target_rooms',np.count_nonzero((target_lo!=low)|(target_hi!=high)))
        self._oracle_note('mandatory_room_calls',np.count_nonzero(mandatory))
        self._oracle_note('future_room_calls',np.count_nonzero(near&~mandatory))
        if np.any(near):
            # Service overrides are forecast planning only. Do not alter the
            # observed occupancy or original physical-response schedule.
            # Candidate still runs original tail/emergency branches.
            self._oracle_note('service_override',int(not(now and soon and not self.ctx_empty and not self.ctx_eod_off)))
            self.ctx_now=True;self.ctx_soon=True;self.ctx_empty=False;self.ctx_eod_off=False
            return target_lo,target_hi,True,True
        # If no connected rooms need service within lead, allow vacancy
        # targets only under original context; no forced plant-state switch.
        return target_lo,target_hi,now,soon

    def apply(self,b,obs,nominal):
        self._oracle_diag={}
        return super().apply(b,obs,nominal)

class TransferPolicy(TransferPolicy):
    def __init__(self,building_meta_data,action_spec):
        super().__init__(building_meta_data,action_spec)
        self.storage_safety=_OracleTankGuard()
        self._oracle_step=0
        self.oracle_statistics={}
    def get_action(self,obs):
        self.actor._oracle_tick=self._oracle_step
        answer=super().get_action(obs)
        for k,v in getattr(self.actor,'_oracle_diag',{}).items():
            self.oracle_statistics[k]=self.oracle_statistics.get(k,0)+v
        self._oracle_step+=1
        return answer
