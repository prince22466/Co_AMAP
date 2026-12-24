"""One targeted post-CAL-exposure alternative, FIT-only model research.
At public-empty, off-schedule native-idle landmarks, fit a strongly shrunk
horizon-specific residual to the native-like recurrence CDF. Never fit all-idle
cycling/occupied decisions or inspect ATL/DEN. Sparse horizons unchanged.
"""
import numpy as np
from tank_enriched_features import ENRICHED_FEATURE_NAMES
from tank_features import HORIZONS
H=np.array(HORIZONS,int)
FORMAT='v71-standby-landmark-native-residual-v1'
RIDGE_LAMBDA=.25
MIN_EVT_TICKS=5
MIN_GROUPS=2
NAMES=(
 'hod_sin','hod_cos','dow_sin','dow_cos','weekend','outdoor_min_K','outdoor_mean_K','outdoor_max_K',
 'room_count','public_area_cells_logsum','measured_tank_K','tank_delta_K','previous_actual_target_K',
 'previous_actual_flow_sum','seen_prior_request','log_ticks_since_prior_request','log_contiguous_empty_ticks',
 'temperature_minus_comfort_low_min','temperature_minus_comfort_low_mean','idle_minus_comfort_low_min',
 'delta_measured_K_mean','prediction_sigma_K_max','gain_K_per_kW_mean','native_selected_water_target_K',
 'native_selected_low_margin_min_K','native_selected_low_margin_mean_K','native_selected_high_margin_min_K',
 'native_idle_pred_low_margin_min_K','native_current_pred_low_margin_min_K','native_reference_tank_K',
 'native_current_storage_gap_K','native_supported_slew_flag','known_hours_until_public_opening',
 'past_active_fraction_12','past_active_fraction_48','past_active_fraction_288',
 'past_requested_flow_mean_48','past_requested_flow_mean_288','past_tank_mean_K_48',
 'past_coldest_margin_mean_K_48','past_history_available_fraction_288')
assert len(NAMES)==len(set(NAMES)) and all(k in ENRICHED_FEATURE_NAMES for k in NAMES)

def spells(mask):
    """Contiguous current public-standby landmarks; no target/future label."""
    mask=np.asarray(mask,bool)
    starts=mask&~np.r_[False,mask[:-1]]
    ids=np.cumsum(starts)-1
    return np.where(mask,ids,-1)

def encoder(es):
    J=[ENRICHED_FEATURE_NAMES.index(k) for k in NAMES]
    x=np.concatenate([e['F'][e['standby']][:,J] for e in es]);med=[];scale=[]
    for j in range(len(J)):
        v=x[:,j];v=v[np.isfinite(v)]
        m=float(np.median(v)) if len(v) else 0.;s=float(np.std(v)) if len(v) else 1.
        med.append(m);scale.append(s if s>1.e-6 else 1.)
    return dict(indices=J,median=med,scale=scale,feature_names=list(NAMES))

def design(F,enc):
    x=np.asarray(F,float)[:,np.asarray(enc['indices'],int)]
    med=np.asarray(enc['median']);scale=np.asarray(enc['scale']);ok=np.isfinite(x)
    z=np.clip((np.where(ok,x,med)-med)/scale,-6.,6.)
    # Penalized intercept: zero coefficients recover native recurrence.
    return np.c_[np.ones(len(z)),z,(~ok).astype(float)]

def observed(e,h):
    event=e['event']&(e['duration']<=h)
    return e['standby']&(event|(e['duration']>=h)),event

def fit(es):
    enc=encoder(es);F={e['id']:design(e['F'],enc) for e in es}
    coefficients=[];supported=[];reports=[]
    for j,h in enumerate(H):
        xs=[];ys=[];ws=[];n_positive_events=0;n_positive_groups=0
        for e in es:
            m,y=observed(e,h)
            if not np.any(m):continue
            pp=e['native_cdf'][m,j];label=y[m].astype(float)
            gsp=spells(e['standby'])[m];unique,counts=np.unique(gsp,return_counts=True)
            freq=dict(zip(unique,counts))
            # Each contiguous standby spell gets equal total weight within
            # the case; each case then gets equal total weight. Repeated
            # landmarks do not count as independent heat events.
            w=np.asarray([1./(len(unique)*freq[k]) for k in gsp],float)
            xs.append(F[e['id']][m]);ys.append(label-pp);ws.append(w)
            n_event=len(set(e['event_index'][m&y].tolist()))
            n_positive_events+=n_event;n_positive_groups+=int(n_event>0)
        if not xs:raise ValueError('no FIT standby landmarks')
        X=np.concatenate(xs);Y=np.concatenate(ys);W=np.concatenate(ws);W=W/W.sum()
        ok=(n_positive_events>=MIN_EVT_TICKS and n_positive_groups>=MIN_GROUPS)
        if ok:
            # Weighted Brier residual ridge around exact native baseline;
            # fixed λ with all coefficients/intercept penalized. No search.
            lhs=X.T@(X*W[:,None])+RIDGE_LAMBDA*np.eye(X.shape[1])
            rhs=X.T@(W*Y);beta=np.linalg.solve(lhs,rhs)
        else:beta=np.zeros(X.shape[1])
        coefficients.append(beta.tolist());supported.append(ok)
        reports.append(dict(horizon_ticks=int(h),fit_landmarks=len(Y),fit_positive_distinct_event_ticks=n_positive_events,fit_positive_groups=n_positive_groups,
                            residual_supported=ok,ridge_lambda=RIDGE_LAMBDA))
    return dict(format=FORMAT,encoder=enc,coefficients=coefficients,residual_supported=supported,fit_support=reports,ridge_lambda=RIDGE_LAMBDA,
                qualified_for_control=False,scope='FIT-only standby probability residual, no calibrated useful heat/gap-risk model')

def pava(y):
    """Equal-horizon L2 isotonic projection, no tuning threshold."""
    v=[];w=[];ns=[]
    for x in np.asarray(y,float):
        v.append(float(x));w.append(1.);ns.append(1)
        while len(v)>1 and v[-2]>v[-1]:
            a,b=v[-2:];wa,wb=w[-2:]
            v[-2:]=[(a*wa+b*wb)/(wa+wb)];w[-2:]=[wa+wb];ns[-2:]=[ns[-2]+ns[-1]]
    return np.repeat(np.asarray(v,float),ns)
def monotone_fixed_prior(p,native,supported):
    """Keep horizon outputs with insufficient FIT support exactly native.
    Isotonic-project contiguous learned segments between monotone native
    fixed knots, with segment bounds. No guessed early probability.
    """
    p=np.asarray(p,float).copy();native=np.asarray(native,float);supported=np.asarray(supported,bool)
    assert p.shape==native.shape==supported.shape and np.all(np.diff(native)>=-1.e-12)
    fixed=np.flatnonzero(~supported);p[fixed]=native[fixed]
    knots=np.r_[-1,fixed,len(p)]
    for a,b in zip(knots[:-1],knots[1:]):
        if b<=a+1:continue
        lo=native[a] if a>=0 else 0.;hi=native[b] if b<len(p) else 1.
        p[a+1:b]=pava(np.clip(p[a+1:b],lo,hi))
    assert np.all(np.diff(p)>=-1.e-12) and np.all(p>=0.) and np.all(p<=1.) and np.array_equal(p[fixed],native[fixed])
    return p
def predict(F,native,model,standby=None):
    raw=np.clip(np.asarray(native,float)+design(F,model['encoder'])@np.asarray(model['coefficients'],float).T,0.,1.)
    if standby is None:standby=np.ones(len(raw),bool)
    ans=np.asarray(native,float).copy()
    for i in np.flatnonzero(standby):
        ans[i]=monotone_fixed_prior(raw[i],native[i],model['residual_supported'])
    return ans
