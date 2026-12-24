"""Supplemental exact causal features for V71 native-request forecasting.
The already-selected native action and target bands at t are known inputs,
not per-room truth. Physical labels from env.step never enter this function.
"""
import math
import numpy as np
from tank_features import CausalTankFeatures,FEATURE_NAMES,EPS
EXTRA_FEATURES=('native_selected_water_target_K','native_selected_water_run','native_selected_pressure_fraction',
                'native_selected_flow_sum','native_selected_flow_max',
                'native_selected_low_margin_min_K','native_selected_low_margin_mean_K','native_selected_low_margin_max_K',
                'native_selected_high_margin_min_K','native_selected_high_margin_mean_K','native_selected_high_margin_max_K',
                'native_idle_pred_low_margin_min_K','native_idle_pred_low_margin_mean_K','native_current_pred_low_margin_min_K',
                'native_reference_tank_K','native_current_storage_gap_K','native_supported_rise_K_tick','native_supported_fall_K_tick','native_supported_slew_flag',
                'known_hours_until_public_opening','known_hours_until_public_close')
ENRICHED_FEATURE_NAMES=FEATURE_NAMES+EXTRA_FEATURES

def _stat(a):
    x=np.asarray(a,float);return [float(x.min()),float(x.mean()),float(x.max())]
def _native_scalar(norm,lo,hi):
    return float(np.float32(((np.float32(norm)-np.float32(-1.))/np.float32(2.))*np.float32(hi-lo)+np.float32(lo)))

class EnrichedTankFeatures:
    """Sequential causal actor snapshot before native target bookkeeping;
    selected current native command/target context appended after dispatch.
    A peek/commit caller can deepcopy this state, then commit exactly once on
    final selected actor after any V71 rollback. No post-step labels.
    """
    def __init__(self,rf,gf):
        self.base=CausalTankFeatures(rf,gf);self.r={k:i for i,k in enumerate(rf)};self.g={k:i for i,k in enumerate(gf)}
    def reset(self):self.base.reset()
    def step(self,X,G,raw_schedule,ahu_count,*,native_continuous,native_discrete,water_run_index,water_target_index,water_pressure_index,valve_indices,low_K,high_K,reference_K,storage_gap_K,supported_rise_K_tick,supported_fall_K_tick,public_morning,public_evening,reset=False):
        f=self.base.step(X,G,raw_schedule,ahu_count,reset=reset)
        if f is None:return None
        X=np.asarray(X,float);G=np.asarray(G,float);c=np.asarray(native_continuous,np.float32);d=np.asarray(native_discrete,np.int32);R=len(X)
        low=np.asarray(low_K,float);high=np.asarray(high_K,float);r,g=self.r,self.g
        if not (low.shape==(R,)==high.shape and np.isfinite(low).all() and np.isfinite(high).all() and np.all(high>=low) and np.isfinite(c).all() and (abs(c)<=1).all() and np.all((d==0)|(d==1)) and len(valve_indices)==R and 0<=public_morning<public_evening<=24.):
            self.reset();return None
        p=_native_scalar(c[water_pressure_index],0.,20.)/20.
        val=np.asarray([_native_scalar(c[i],0.,1.) for i in valve_indices],float);wr=bool(d[water_run_index]);flow=math.sqrt(max(0.,p))*val*float(wr)
        target=_native_scalar(c[water_target_index],310.,350.)
        tank=float(G[g['measured_tank_K']]);ref=float(reference_K);gap=float(storage_gap_K)
        if not (math.isfinite(ref) and math.isfinite(gap) and 310.-EPS<=ref<=tank+4.*EPS and gap>=0.):
            self.reset();return None
        rise,fall=float(supported_rise_K_tick),float(supported_fall_K_tick);rate_ok=all(math.isfinite(x) and EPS<x<=5. for x in (rise,fall))
        T=X[:,r['measured_K']];I=X[:,r['idle_pred_K']];P=X[:,r['current_pred_K']]
        # Time to published physical schedule (not inferred occupancy truth).
        hour=float(G[g['clock_hour']]);dow=int(G[g['weekday']]);ahead=0 if dow<5 and hour<public_morning else 1
        while (dow+ahead)%7>=5:ahead+=1
        until_open=public_morning+24.*ahead-hour
        close_ahead=0 if dow<5 and hour<public_evening else 1
        while (dow+close_ahead)%7>=5:close_ahead+=1
        until_close=public_evening+24.*close_ahead-hour
        extra=[target,float(wr),p,float(flow.sum()),float(flow.max()),*_stat(T-low),*_stat(high-T),float((I-low).min()),float((I-low).mean()),float((P-low).min()),ref,gap,rise if rate_ok else math.nan,fall if rate_ok else math.nan,float(rate_ok),until_open,until_close]
        result=np.r_[f,np.asarray(extra,np.float32)].astype(np.float32);assert result.shape==(len(ENRICHED_FEATURE_NAMES),)
        return result
