"""Evaluator-only matched direct-OFF counterfactual, NOT a deployed policy.
At most one specified AHU on one callback; preserves native emergency vetoes,
hardware bounds, and the shared thermal/water transaction.
"""
V82_A1_MODE = "joint"
V82_A1_FORCE = None
V82_A1_COUNTER=collections.Counter()
class AdaptiveBuildingActor(AdaptiveBuildingActor):
    def dispatch(self,unit,outside,current,demand,lower,low,high,continuous,discrete,*,flush_only=False):
        result=super().dispatch(unit,outside,current,demand,lower,low,high,continuous,discrete,flush_only=flush_only)
        if V82_A1_MODE!='direct_off_probe' or self._ahu_index(unit)!=V82_A1_FORCE:return result
        C=V82_A1_COUNTER;sl=self.slices.get(id(unit))
        if (sl is None or flush_only or not self.ctx_now or self.ctx_empty or self.ctx_eod_off
            or self.holiday_mode or not self.mpc_enabled or getattr(self,'_v73_planner_blocked',True)
            or getattr(self,'_dayrx_failed',False) or not getattr(self.baseline,'_v73_complete_mapping',False)
            or not discrete[unit['run']] or np.any(result[2]>1.e-9) or np.any(demand>1.e-8)):
            C['context_veto']+=1;return result
        lo,hi=self.baseline.comfort;F=low-self.response.gain[sl]*lower
        if not np.isfinite(np.r_[current,F,outside]).all() or any(self._emergency_risk(current,F,np.ones(len(F),dtype=bool),lo,hi,True)):
            C['emergency_veto']+=1;return result
        C['max_free_hot_K']=float(np.max(F-hi));C['max_current_hot_K']=float(np.max(current-hi))
        if np.any(current<lo+.03) or np.any(current>hi+.5) or np.any(F<lo+.015) or np.any(F>hi+1.5):
            C['bounded_probe_veto']+=1;return result
        C['forced_off']+=1;C['proxy_max_hot_K']+=float(np.max(F-hi))
        discrete[unit['run']]=0
        continuous[unit['pressure']]=-1.
        continuous[unit['supply']]=1.
        continuous[unit['recirc']]=1.
        for z in unit['zones']:continuous[z['damper']]=-1.
        z=np.zeros_like(current)
        return z,z.copy(),z.copy()
