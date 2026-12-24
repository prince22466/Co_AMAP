# Passive mixing optimization that preserves the actual supply-temperature setpoint.
class AdaptiveBuildingActor(AdaptiveBuildingActor):
    def dispatch(self,unit,outside,current,demand,lower,low,high,continuous,discrete,*,flush_only=False):
        veto=("emergency_tail_safe","fallback_extreme","forecast_handled_by_mpc")
        before=tuple(self.decisions.get(k,0) for k in veto)
        air,q,v=super().dispatch(unit,outside,current,demand,lower,low,high,continuous,discrete,flush_only=flush_only)
        if (not discrete[unit["run"]] or flush_only or not self.ctx_now or self.ctx_empty
            or self.ctx_eod_off or not self.mpc_enabled or id(unit) not in self.slices
            or tuple(self.decisions.get(k,0) for k in veto)!=before):
            return air,q,v
        if not np.isfinite(outside) or not np.all(np.isfinite(current)):
            return air,q,v
        rec0=.5*(1+float(continuous[unit['recirc']]))
        sat=295+10*float(continuous[unit['supply']])
        pressure=1000.*(1+float(continuous[unit['pressure']]))
        # Retain exactly the same supply temperature across both native return-temperature corners.
        # Extra outside air is worthwhile only where freed coil electricity exceeds added exhaust.
        ret=float(current@self.areas[id(unit)])-.25
        if not (outside<ret and (ret-outside)/self.COOL_COP>pressure/(1000*self.AIR_RHO_CP*self.FAN_EFF)):
            return air,q,v
        rec=float(np.clip((sat-outside)/(ret-outside),0.,rec0))
        if rec<rec0-1e-7:
            continuous[unit['recirc']]=np.clip(2*rec-1,-1,1)
            self.decisions['v70_passive_mix']=self.decisions.get('v70_passive_mix',0)+1
        return air,q,v
