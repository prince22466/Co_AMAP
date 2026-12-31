"""Public static causal features for cross-building opening thermal rebound."""
import numpy as np
def prior_features(X,G,rn,gn,morning,evening,h=0):
    X=np.asarray(X,float);G=np.asarray(G,float);n=len(X);r=dict(zip(rn,X.T));g=dict(zip(gn,G))
    b=lambda x:np.full(n,float(x))
    T=r['measured_K'];O=r['outdoor_K'];lo=g['comfort_low_K'];hi=g['comfort_high_K'];hr=g['clock_hour']
    area=np.maximum(1.,r['area_cells']);rel=lambda x:x-np.nanmedian(x)
    feat=[T-hi,T-lo,r['current_pred_K']-hi,r['idle_pred_K']-hi,r['idle_pred_K']-r['current_pred_K'],O-T,O-hi,r['delta_measured_K'],r['gain_K_per_kW'],r['thermal_memory'],r['prediction_sigma_K'],r['slab_gap_K'],r['slab_coupling'],r['ua_env'],r['observed_net_kW'],r['pending_net_kW'],r['pending_net_kW']-r['observed_net_kW'],r['observed_conductance_kW_per_K'],r['pending_conductance_kW_per_K'],r['innovation_kW'],r['innovation_centered_kW'],np.log1p(area),np.log(area)-np.nanmedian(np.log(area)),r['wall_exposure'],r['ahu_area_fraction'],rel(T),rel(r['delta_measured_K']),rel(r['pending_net_kW']),r['previous1_ahu_run'],r['previous2_ahu_run'],r['previous1_ahu_sat_cmd'],r['previous2_ahu_sat_cmd'],r['previous1_damper_cmd']-r['previous2_damper_cmd'],
          b(g['headcount_gateway']/n),b(g['headcount_delta']/n),b(g['schedule_now']),b(g['schedule_soon']),b(np.clip((hr-morning)*12,-48.,48.)),b(np.clip((hr-evening)*12,-48.,48.)),b(g['skip_adapt']),b(h),b(g['day_steps'])]
    return np.stack(feat,axis=1).astype(np.float32)
