"""Warm cooling SAT-only known-FIT intervention overlay, no learned weights."""
_V73_COOL_PLAN=None
_V73_DISCOVER=False

class AdaptiveBuildingActor(AdaptiveBuildingActor):
    def _v73_cool_choice(self,sat,recirc,peak,air,valve,outside,current,idle,gain,w_area,
                         real_low,real_high,sl,forecast_risk):
        row=dict(first=sl.start,stop=sl.stop,base_sat=float(sat))
        self._v73_context_rows.append(row)
        plan=_V73_COOL_PLAN
        if plan is not None and (not self._v73_cool_active or sl.start!=plan['ahu']):
            return sat
        if (not (_V73_DISCOVER or plan is not None) or forecast_risk
                or not self.ctx_now or self.ctx_empty or self.ctx_eod_off
                or getattr(self,'_v73_context_blocked',True)
                or not math.isfinite(self.ctx_people) or self.ctx_people<=0.):
            return sat
        if self.hvac_id is None or self.hvac_id.is_ashp or not np.isfinite(valve).all() or np.any(valve!=0.):
            return sat
        if (not np.isfinite([sat,recirc,peak,outside,real_low,real_high]).all()
                or not 285.<=sat<=305. or not 0.<=recirc<=1. or peak<=0. or self.AIR<=0.
                or not len(air) or not np.isfinite(air).all() or np.any(air<=0.)):
            return sat
        # Exact gateway encoding then configured floors; same commands in both
        # arms except decoded SAT. Flow cap applies equally to both arms.
        pc=np.float32(np.clip(.2*peak**2-1.,-1.,1.))
        rc=np.float32(np.clip(2.*recirc-1.,-1.,1.))
        sc=np.float32(np.clip((sat-295.)/10.,-1.,1.))
        sd=_v71_native(sc,285.,305.)
        pk=max(math.sqrt(max(0.,5.*(float(pc)+1.))),self.hvac_id.min_peak)
        rd=min(_v71_native(rc,0.,1.),self.hvac_id.max_recirc)
        d=air/(self.AIR*peak)
        if np.any(d>1.+1e-12):return sat
        d=np.clip(2.*d-1.,-1.,1.).astype(np.float32)
        effective_d=np.maximum(.5*(1.+d.astype(float)),self.hvac_id.min_damper)
        flow=self.AIR*pk*effective_d
        cap=float(self.hvac_id.get_ahu_max_flow(self._cur_ahu_idx,emergency=False))*self.AIR_RHO_CP
        if not math.isfinite(cap) or cap<=0. or not np.isfinite(flow).all() or flow.sum()<=0.:
            return sat
        flow*=min(1.,cap/flow.sum())
        sig=np.asarray(self.response.sigma[sl],dtype=float)
        if (sig.shape!=flow.shape or not all(np.isfinite(v).all() for v in (gain,sig,current,idle,w_area))
                or np.any(gain<=0.) or np.any(sig<0.)):
            return sat
        half=np.maximum(sig,.02)
        ret=float(current@w_area)
        row.update(corner_low=float(np.min(idle-half)),corner_high=float(np.max(idle+half)),
                   outside=float(outside), airflow=float(flow.sum()))
        shifts=(.25,.50) if _V73_DISCOVER else (plan['shift'],)
        for shift in shifts:
            q=sat+shift
            if q>305.:continue  # no clipped new proposal
            normal=np.float32(np.clip((q-295.)/10.,-1.,1.))
            sq=_v71_native(normal,285.,305.)
            if not sd<sq<=305.:continue
            # At both mixed-air corners compressor must remain active, so
            # supply equals decoded SAT for both and these cases bound cooling.
            lowest_mix=rd*(ret-.25)+(1.-rd)*(outside-.25)
            if lowest_mix<=sq:continue
            plus=(idle+half+gain*flow*sq)/(1.+gain*flow)
            minus=(idle-half+gain*flow*sq)/(1.+gain*flow)
            safe=np.all(minus>=real_low+.02) and np.all(plus<=real_high-.10)
            if not safe:continue
            if plan is not None:
                row['applied_shift']=shift
                return q
            row.setdefault('dry_shifts',[]).append(shift)
        return sat

    def apply(self,b,obs,nominal):
        plan=_V73_COOL_PLAN
        ordinal=getattr(self,'_v73_ordinal',-1)
        self._v73_cool_active=bool(plan is not None and plan['step']<=ordinal<plan['step']+2)
        return super().apply(b,obs,nominal)

class TransferPolicy(TransferPolicy):
    def __init__(self,building_meta_data,action_spec):
        super().__init__(building_meta_data,action_spec)
        self._v73_cooling_step=0
    def get_action(self,obs):
        self.actor._v73_ordinal=self._v73_cooling_step
        answer=super().get_action(obs)
        self._v73_cooling_step+=1
        return answer
