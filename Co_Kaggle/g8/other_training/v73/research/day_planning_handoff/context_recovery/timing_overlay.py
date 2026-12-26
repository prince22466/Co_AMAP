"""Small FIT-only recovery timing interventions. Not deployable learned weights."""
_V73_TIMING_PLAN = None
_V73_DISCOVER = False

class AdaptiveBuildingActor(AdaptiveBuildingActor):
    def _pre_recovery_targets(self,outside,current,idle,sl,baseline):
        native = super()._pre_recovery_targets(outside,current,idle,sl,baseline)
        row = self._v73_context_rows[-1]
        plan = _V73_TIMING_PLAN
        if not (_V73_DISCOVER or plan is not None):
            return native
        if (row['storage_blocked'] or row['flush'] or not self.ctx_soon or self.ctx_now
                or self.ctx_people != 0. or self.holiday_mode or len(current)==0):
            return native
        if plan is not None and (getattr(self,'_v73_timing_active',False) is not True or sl.start!=plan['ahu']):
            return native
        lo,hi = baseline.comfort
        gain=np.asarray(self.response.gain[sl],dtype=float)
        sig=np.asarray(self.response.sigma[sl],dtype=float)
        if (not math.isfinite(outside) or
                not all(np.isfinite(v).all() for v in (current,idle,gain,sig)) or
                np.any(gain<=0.) or np.any(sig<0.)):
            return native
        # Both currently unsafe rooms and strong idle-forecast excursions go to
        # the incumbent. This is eligibility, not a proof of later comfort.
        risks=self._emergency_risk(current,idle,np.ones(len(current),dtype=bool),lo,hi,True)
        if any(risks) or bool(np.any(idle<lo-2.0)):
            return native
        def demand(band):
            if band is None:return np.zeros_like(gain)
            return np.clip(np.zeros_like(gain),(band[0]-idle)/gain,(band[1]-idle)/gain)
        old=demand(native)
        offsets=(-1,1) if _V73_DISCOVER else (plan['shift'],)
        for shift in offsets:
            try:
                self._v73_countdown_delta=shift
                trial=_V73FitNativeActor._pre_recovery_targets(self,outside,current,idle,sl,baseline)
            finally:
                self._v73_countdown_delta=0
            if (trial is None or trial[2] or np.any(trial[0]>trial[1])
                    or not np.isfinite(trial[0]).all() or not np.isfinite(trial[1]).all()):
                continue
            update=demand(trial)
            if (np.max(np.abs(update))<.06 or np.array_equal(old,update)
                    or np.any((old*update)<0.)):
                continue
            if plan is not None:
                row['applied_shift']=shift
                return trial
            row.setdefault('dry_shifts',[]).append(shift)
        return native

    def apply(self,b,obs,nominal):
        plan=_V73_TIMING_PLAN
        ordinal=getattr(self,'_v73_ordinal',-1)
        self._v73_timing_active=bool(plan is not None and plan['step']<=ordinal<plan['step']+2)
        return super().apply(b,obs,nominal)

class TransferPolicy(TransferPolicy):
    def __init__(self,building_meta_data,action_spec):
        super().__init__(building_meta_data,action_spec)
        self._v73_timing_step=0
    def get_action(self,obs):
        self.actor._v73_ordinal=self._v73_timing_step
        answer=super().get_action(obs)
        self._v73_timing_step+=1
        return answer
