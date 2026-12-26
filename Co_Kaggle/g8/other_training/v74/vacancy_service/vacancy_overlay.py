"""Experimental service-admission guard. No modification of occupancy predictions.

The V73 native vacancy proposal is an inference, not permission to widen
comfort targets. Recheck causal occupancy corroboration and reserve in the
thermal model before each such permission. The model's coasting envelope does
not certify min-ventilation or shared plant effects; actual closed-loop testing
is required. Source contains no simulator labels or room/climate identities.
"""
import math
import numpy as np


def v74_coast_support(measured, current, idle, memory, sigma, low, high, n):
    """Two-step unforced thermal excursion screen using native uncertainty."""
    data = [np.asarray(x, dtype=float) for x in (measured,current,idle,memory,sigma)]
    if not all(x.shape==(n,) for x in data) or not (
            math.isfinite(low) and math.isfinite(high) and low < high):
        return np.zeros(n,dtype=bool)
    m,c,i,mem,sig = data
    valid = np.logical_and.reduce([np.isfinite(x) for x in data])
    valid &= (mem>=0.)&(mem<=1.)&(sig>=0.)
    # _advance with no air or intercept gives (temp=idle, free=idle+mem*(idle-current)).
    coast = i + mem*(i-c)
    # 2 sigma is a declared engineering guard, NOT a calibrated probability
    # bound. Require safe measured, pending, action, and next-step central estimates.
    mn = np.minimum.reduce([m,c,i,coast])-2*sig
    mx = np.maximum.reduce([m,c,i,coast])+2*sig
    return valid & (mn>=low) & (mx<=high)


def v74_probability_support(pred, people, tick, n, threshold):
    """Frozen FIT corroboration rule, separate from reliability score."""
    out=np.zeros(n,dtype=bool)
    if threshold is None:
        return out
    if not (isinstance(pred,dict) and pred.get('supported')
            and math.isfinite(threshold) and 0 <= threshold <= 1
            and math.isfinite(people) and people > 0
            and abs(people-round(people)) <= 1e-5
            and isinstance(tick,(int,np.integer))):
        return out
    p=np.asarray(pred.get('vacancy_now'),dtype=float)
    a=np.asarray(pred.get('vacancy_action'),dtype=float)
    cp=pred.get('count_prediction')
    if not isinstance(cp,dict) or not cp.get('supported'):
        return out
    cur=cp.get('current')
    if (not isinstance(cur,dict) or cur.get('observed_aggregate')!=int(round(people))
            or tuple(cur.get('interval_minutes',()))!=(-5,0)
            or cp.get('observed_slot')!=(tick-1)%288):
        return out
    count=_v73_validate_count_distribution(cur,n)
    if count is None or count.shape[1]!=int(round(people))+1:
        return out
    expected=count@np.arange(count.shape[1])
    if abs(float(expected.sum())-people)>1.e-4:
        return out
    if p.shape!=(n,) or a.shape!=(n,):
        return out
    valid=np.isfinite(p)&np.isfinite(a)&(p>=0.)&(p<=1.)&(a>=0.)&(a<=1.)
    return valid & (np.minimum(np.minimum(p,a),count[:,0])>=threshold)


def v74_projection(original,thermal,previous,corroborated):
    """Require two adjacent safe thermal states; never expand native proposals."""
    n=len(original)
    if any(np.asarray(x).shape!=(n,) for x in (thermal,previous,corroborated)):
        return np.zeros(n,dtype=bool)
    return (np.asarray(original,bool)&np.asarray(thermal,bool)&np.asarray(previous,bool)
            &np.asarray(corroborated,bool))


class AdaptiveBuildingActor(AdaptiveBuildingActor):
    def reset(self):
        super().reset()
        self._v74_last_coast_tick=None
        self._v74_last_safe_coast=None
        self._v74_vacancy_diag={}

    def apply(self,b,obs,nominal):
        self._v74_vacancy_diag={}
        return super().apply(b,obs,nominal)

    def _v72_predict_vacant(self,b,now,soon,people,empty,eod_off,n_z):
        raw=super()._v72_predict_vacant(b,now,soon,people,empty,eod_off,n_z)
        if not V74_VACANCY_ENABLED:
            return raw
        prev=getattr(self,'_v74_last_safe_coast',None)
        last=getattr(self,'_v74_last_coast_tick',None)
        tick=self._v72_call_tick
        # Invalid/unsupported state clears the permission history, never
        # restores original vacancy permission under an exception.
        safe=prob=np.zeros(n_z,dtype=bool)
        try:
            if (self._v72_ready and self._v72_room_valid is not None
                    and self._v72_room_valid.shape==(n_z,)
                    and getattr(b,'_v73_complete_mapping',False)
                    and not getattr(self,'_v73_planner_blocked',True)
                    and now and not empty and not eod_off and people > 0
                    and isinstance(tick,(int,np.integer))):
                r=self.response
                ct=r._v72_predict_contract
                safe=v74_coast_support(r.last,ct['cur'],ct['idle'],r.memory,r.sigma,
                                      *b.comfort,n_z)&self._v72_room_valid
                if V74_VACANCY_MODE=='physical':
                    # Diagnostic comparator only, no learned probability admission.
                    prob=np.ones(n_z,dtype=bool)
                else:
                    prob=v74_probability_support(self._v72_prediction,float(people),tick,n_z,V74_CORROBORATION_THRESHOLD)
            if (prev is None or not isinstance(last,(int,np.integer))
                    or not isinstance(tick,(int,np.integer))
                    or (tick-last)%(7*288)!=1):
                prev=np.zeros(n_z,dtype=bool)
            selected=v74_projection(raw,safe,prev,prob)
        except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError):
            safe=prob=selected=np.zeros(n_z,dtype=bool)
            prev=safe
        self._v74_last_coast_tick=tick
        self._v74_last_safe_coast=safe.copy()
        q=self._v72_last
        q['v74_original_vacant']=raw.copy()
        q['vacant']=selected.copy()
        if np.any(raw!=selected):
            q['reason']='v74_risk_veto'
        self._v74_vacancy_diag={
            'proposed_room_ticks':int(raw.sum()),
            'admitted_room_ticks':int(selected.sum()),
            'vetoed_room_ticks':int(np.sum(raw&~selected)),
            'thermal_veto_room_ticks':int(np.sum(raw&~(safe&prev))),
            'probability_veto_room_ticks':int(np.sum(raw&~prob))}
        return selected


class TransferPolicy(TransferPolicy):
    def __init__(self,building_meta_data,action_spec):
        super().__init__(building_meta_data,action_spec)
        self.v74_vacancy_statistics={}

    def get_action(self,obs):
        action=super().get_action(obs)
        for k,v in getattr(self.actor,'_v74_vacancy_diag',{}).items():
            self.v74_vacancy_statistics[k]=self.v74_vacancy_statistics.get(k,0)+int(v)
        return action
