"""Causal native-conditioned false-vacancy hazard features (NumPy only)."""
from collections import deque
import numpy as np
FEATURES=(
 'native_confidence_error_kW','native_confidence_valid','native_confidence_over_noise','departure_count_over_cap','native_cap',
 'vacancy_latch_age_log','since_native_count_change_log','native_count_change_now','native_count_change_lag1',
 'public_headcount_fraction','public_headcount_delta_per_room','public_headcount_2tick_change_per_room','public_headcount_6tick_change_per_room',
 'clock_sin','clock_cos','measured_minus_low_K','high_minus_measured_K',
 'current_forecast_minus_low_K','high_minus_current_forecast_K','idle_forecast_minus_low_K','high_minus_idle_forecast_K',
 'unforced_comfort_risk_K','native_sigma_K','thermal_gain','thermal_memory',
 'innovation_centered_kW','innovation_raw_kW','innovation_centered_lag1','innovation_centered_lag2','innovation_pulse_kW',
 'prior_innovation_noise_kW','innovation_signal_over_noise','observed_net_kW','pending_net_kW',
 'observed_net_change_kW','pending_minus_observed_net_kW','damper_change_prev_commands','valve_change_prev_commands',
 'previous1_ahu_run','previous1_water_run','tank_change_K','outdoor_minus_room_K','uncertainty_envelope_risk_K')
class HazardFeatures:
    """Consumes only observable actor features/native proposal, before action."""
    def __init__(self,room_features,global_features):
        self.r={k:i for i,k in enumerate(room_features)};self.g={k:i for i,k in enumerate(global_features)}
        self.reset()
    def reset(self):
        self.history=deque(maxlen=24);self.public=deque(maxlen=6);self.errs=deque(maxlen=288)
        self.prev_counts=None;self.prev_count_change=None;self.latch=None;self.age=None;self.prev_current=None;self.prev_service=False
    def one(self,X,G,proposal,counts,confidence,*,reset=False):
        X=np.asarray(X,float);G=np.asarray(G,float);prop=np.asarray(proposal,bool);cnt=np.asarray(counts,float);conf=np.asarray(confidence,float);R=len(X)
        if reset or self.latch is None or len(self.latch)!=R:self.reset();self.latch=np.zeros(R,int);self.age=np.zeros(R,int)
        x=lambda k:X[:,self.r[k]]
        g=lambda k:float(G[self.g[k]])
        push=cnt-self.prev_counts if self.prev_counts is not None else np.zeros(R)
        lagpush=self.prev_count_change if self.prev_count_change is not None else np.zeros(R)
        changed=(np.abs(push)>.5)&np.isfinite(push)
        self.latch=np.where(prop,self.latch+1,0);self.age=np.where(changed,0,self.age+1)
        n=g('headcount_gateway');cap=g('inferred_room_cap')
        hour=g('clock_hour');base=g('comfort_low_K');top=g('comfort_high_K')
        current=x('current_pred_K');idle=x('idle_pred_K');measured=x('measured_K');sigma=x('prediction_sigma_K');gain=x('gain_K_per_kW')
        centered=x('innovation_centered_kW');raw=x('innovation_kW');observed=x('observed_net_kW');pending=x('pending_net_kW')
        prior=list(self.history);glob=list(self.public)
        l1=prior[-1] if prior else np.stack([centered,observed]);l2=prior[-min(2,len(prior))] if prior else l1
        hist=np.stack([z[0] for z in prior]) if prior else centered[None,:]
        with np.errstate(invalid='ignore'):
            mid=np.nanmedian(hist,axis=0);noise=1.4826*np.nanmedian(np.abs(hist-mid),axis=0)
        # Native sigma is kelvin; dividing by measured thermal gain produces a
        # power-scale uncertainty comparable with the departure pulse error.
        scale=np.sqrt(noise**2+(sigma/np.maximum(np.abs(gain),1e-8))**2+1e-12)
        p2=glob[-min(2,len(glob))] if glob else (n,g('measured_tank_K'));p6=glob[-min(6,len(glob))] if glob else p2
        pt=glob[-1] if glob else p2
        service=bool(g('schedule_now')>.5 and np.isfinite(n) and n>0)
        if service and self.prev_service and self.prev_current is not None:
            e=np.abs(measured-self.prev_current)
            if np.isfinite(e).all():self.errs.append(e.copy())
        radius=np.maximum(0.,sigma)
        if len(self.errs)>=24:
            vals=np.stack(self.errs);j=min(len(vals)-1,int(np.ceil(.90*(len(vals)+1)))-1);radius=np.maximum(radius,np.partition(vals,j,axis=0)[j])
        lo=np.minimum(np.minimum(measured,current),idle);hi=np.maximum(np.maximum(measured,current),idle)
        risk=np.maximum(np.maximum(base-lo,hi-top),0.)
        guard_risk=np.maximum(base-lo+radius,hi+radius-top)
        bcast=lambda v:np.full(R,v,float)
        arr=np.column_stack([conf,np.isfinite(conf).astype(float),conf/scale,cnt/max(1.,cap),bcast(cap),
             np.log1p(self.latch),np.log1p(self.age),push,lagpush,
             bcast(n/(R*max(1.,cap))),bcast(g('headcount_delta')/R),bcast((n-p2[0])/R),bcast((n-p6[0])/R),
             bcast(np.sin(2*np.pi*hour/24.)),bcast(np.cos(2*np.pi*hour/24.)),
             measured-base,top-measured,current-base,top-current,idle-base,top-idle,
             risk,sigma,gain,x('thermal_memory'),centered,raw,l1[0],l2[0],centered-.5*(l1[0]+l2[0]),noise,centered/scale,
             observed,pending,observed-l1[1],pending-observed,
             x('previous1_damper_cmd')-x('previous2_damper_cmd'),x('previous1_valve_cmd')-x('previous2_valve_cmd'),
             x('previous1_ahu_run'),x('previous1_water_run'),bcast(g('measured_tank_K')-pt[1]),x('outdoor_K')-measured,guard_risk])
        assert arr.shape==(R,len(FEATURES))
        masks=np.isfinite(arr);feat=np.concatenate([np.where(masks,arr,0.),masks.astype(float)],axis=1).astype(np.float32)
        baselines={'native_confidence':np.where(np.isfinite(conf/scale),conf/scale,1e6),
                   'fresh_latch':-np.log1p(self.latch),'old_latch':np.log1p(self.latch),
                   'thermal_envelope':np.where(np.isfinite(guard_risk),guard_risk,1e6)}
        self.history.append(np.stack([centered.copy(),observed.copy()]));self.public.append((n,g('measured_tank_K')))
        self.prev_counts=cnt.copy();self.prev_count_change=push.copy();self.prev_current=current.copy() if service else None;self.prev_service=service
        return feat,baselines
