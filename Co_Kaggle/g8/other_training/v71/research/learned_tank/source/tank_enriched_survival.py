"""Small NumPy inference for supplemental V71 native-policy request survival.
Forecasts recorded native requests, factual delivered reheat, not true need
or causal energy savings. Auxiliary fixed-command retention forecast only if
independent support/qualification gates pass; otherwise fail closed to e119.
"""
import numpy as np
from tank_features import HORIZONS,CLOCK_ONLY_NAMES,WINDOWS
from tank_enriched_features import ENRICHED_FEATURE_NAMES
H=np.array(HORIZONS,int);START=np.r_[0,H[:-1]]
DEMAND_ENDS=np.array([6,24,96,288]);DEMAND_STARTS=np.r_[0,DEMAND_ENDS[:-1]]
FORMAT='v71-enriched-native-request-survival-v1'
MAIN_FEATURES=tuple(dict.fromkeys(CLOCK_ONLY_NAMES+(
 'room_count','ahu_count','public_area_cells_logsum','comfort_low_K','measured_tank_K','tank_delta_K',
 'previous_actual_target_K','previous_actual_water_run','previous_actual_pressure_fraction',
 'previous_actual_flow_sum','previous_actual_flow_max','previous_actual_positive_room_fraction',
 'prior_command_available','seen_prior_request','log_ticks_since_prior_request','log_contiguous_empty_ticks',
 'causal_rise_K_tick','causal_fall_K_tick','causal_full_step_rates_supported',
 'temperature_minus_comfort_low_min','temperature_minus_comfort_low_mean','temperature_minus_comfort_low_max',
 'idle_minus_comfort_low_min','current_pred_minus_comfort_low_min','delta_measured_K_min','delta_measured_K_mean',
 'prediction_sigma_K_max','gain_K_per_kW_mean','thermal_memory_mean','innovation_kW_mean','observed_net_kW_mean','pending_net_kW_mean',
 'native_selected_water_target_K','native_selected_water_run','native_selected_pressure_fraction',
 'native_selected_low_margin_min_K','native_selected_low_margin_mean_K','native_selected_low_margin_max_K',
 'native_selected_high_margin_min_K','native_idle_pred_low_margin_min_K','native_idle_pred_low_margin_mean_K',
 'native_current_pred_low_margin_min_K','native_reference_tank_K','native_current_storage_gap_K',
 'native_supported_rise_K_tick','native_supported_fall_K_tick','native_supported_slew_flag',
 'known_hours_until_public_opening','known_hours_until_public_close')+
 tuple(f'{k}_{n}' for n in (3,12,48,288) for k in ('past_active_fraction','past_requested_flow_mean','past_tank_mean_K','past_coldest_margin_mean_K','past_history_available_fraction'))))
assert all(k in ENRICHED_FEATURE_NAMES for k in MAIN_FEATURES)

def sigmoid(x):return 1./(1.+np.exp(-np.clip(np.asarray(x,float),-60.,60.)))
def encode_base(F,encoder):
    x=np.asarray(F,float)[...,np.asarray(encoder['indices'],int)];m=np.asarray(encoder['median']);s=np.asarray(encoder['scale']);ok=np.isfinite(x)
    return np.concatenate([np.clip((np.where(ok,x,m)-m)/s,-8.,8.),(~ok).astype(float)],axis=-1)
def bin_design(F,encoder,ends=H,starts=START):
    F=np.asarray(F,float);assert F.ndim==2 and F.shape[1]==len(ENRICHED_FEATURE_NAMES)
    z=encode_base(F,encoder);n=len(F);K=len(ends);clock=np.arctan2(F[:,0],F[:,1])%(2*np.pi);dow=np.arctan2(F[:,2],F[:,3])%(2*np.pi)
    mid=.5*(np.asarray(ends)+np.asarray(starts));phase=clock[:,None]+2*np.pi*mid[None,:]/288.;day=dow[:,None]+2*np.pi*np.floor(phase/(2*np.pi))/7.
    b=np.concatenate([np.broadcast_to(z[:,None,:],(n,K,z.shape[1])),np.broadcast_to(np.eye(K)[None,:,:],(n,K,K)),
                      np.broadcast_to(np.log1p(np.asarray(ends)-np.asarray(starts))[None,:,None],(n,K,1)),
                      np.sin(phase)[...,None],np.cos(phase)[...,None],np.sin(day)[...,None],np.cos(day)[...,None]],axis=-1)
    return b.astype(np.float32)
def tree_value(z,tree):
    feature=np.asarray(tree['feature_idx'],int);value=np.asarray(tree['value'],float);threshold=np.asarray(tree['threshold'],float);left=np.asarray(tree['left'],int);right=np.asarray(tree['right'],int);leaf=np.asarray(tree['is_leaf'],bool);missing=np.asarray(tree['missing_go_to_left'],bool)
    node=np.zeros(len(z),int);live=np.ones(len(z),bool)
    while np.any(live):
        i=np.flatnonzero(live);k=node[i];on=~leaf[k]
        live[i[~on]]=False;i=i[on];k=k[on]
        x=z[i,feature[k]];go=np.where(np.isfinite(x),x<=threshold[k],missing[k]);node[i]=np.where(go,left[k],right[k])
    return value[node]
def logits(F,model,ends=H,starts=START):
    d=bin_design(F,model['encoder'],ends,starts)
    if model['kind']=='logistic':
        return d@np.asarray(model['coef'],float)+float(model['intercept'])
    if model['kind']!='small_hist_gradient_boost':raise ValueError('unknown hazard model')
    flat=d.reshape(-1,d.shape[-1]);out=np.full(len(flat),float(model['intercept']))
    for tr in model['trees']:out+=tree_value(flat,tr)
    return out.reshape(d.shape[:-1])
def cdf(F,model,cal=None):
    raw=logits(F,model)
    if cal is not None:raw=float(cal['slope'])*raw+float(cal['intercept'])
    return 1.-np.cumprod(1.-sigmoid(raw),axis=1)
def demand_curve(F,model):
    z=bin_design(F,model['encoder'],DEMAND_ENDS,DEMAND_STARTS)
    return np.cumsum(np.exp(np.clip(z@np.asarray(model['coef'])+float(model['intercept']),-25.,20.)),axis=1)
def wait_bounds(p):
    p=np.asarray(p,float);m=np.diff(np.r_[0.,p]);tail=1.-p[-1]
    return float((m@(START+1)+tail*H[-1])/12),float((m@H+tail*H[-1])/12)

class TankForecastDiagnostic:
    def __init__(self,a):
        self.a=a
        if a['format']!=FORMAT or tuple(a['feature_names'])!=ENRICHED_FEATURE_NAMES:raise ValueError('artifact feature schema mismatch')
    def predict(self,f):
        if f is None:return dict(prediction_supported=False,supported=False,reason='missing_causal_features')
        f=np.asarray(f,float)[None,:];p=cdf(f,self.a['selected_model'],self.a.get('calibration'))[0];lo,hi=wait_bounds(p)
        heat=demand_curve(f,self.a['delivered_heat_model'])[0] if self.a.get('delivered_heat_model') else None
        flow=demand_curve(f,self.a['requested_flow_model'])[0] if self.a.get('requested_flow_model') else None
        return dict(prediction_supported=True,supported=False,qualified_for_control=False,
                    reason='research forecast only; scalar useful-rejoin/gap-risk approval distinct',
                    horizon_ticks=tuple(H),cdf_native_positive_request=p,restricted_wait_lower_hours=lo,restricted_wait_upper_hours=hi,
                    demand_horizon_ticks=tuple(DEMAND_ENDS),expected_actual_positive_delivered_coil_kwh=heat,expected_native_requested_valve_flow_hours=flow,
                    use_probability_lower=0.,wait_hours_upper=None,active_gap_steps_upper=None,label_delta_limit_K=None)
