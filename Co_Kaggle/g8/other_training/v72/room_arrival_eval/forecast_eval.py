"""Score explicit future per-room arrival probabilities and recovery deadlines.
No predictor training or oracle input; use only saved causal forecast outputs
from a separately frozen model. The same event definition is used for labels.
"""
from __future__ import annotations
import numpy as np
from room_events import STEP_MIN, LOOKBACK, detect_room_events, require


def score_forecast_events(count_action, decision_time, probability, supported, recovery_minutes, *, horizon_minutes, threshold, lookback=LOOKBACK):
    """Inputs T×R probability of >=1 qualifying arrival inside (t,t+H].
    Each positive event's reward interval starts decision_time[event]+5 min.
    `supported` is the recorded causal eligibility, not derived from truth.
    `recovery_minutes` comes from a causal room thermal-recovery estimator,
    including actuation delay if modeled; NaN means unavailable, not zero.
    Only event windows with full pre-arrival horizon are scored for recall.
    Alerts have one rising edge per supported above-threshold spell. Match
    that edge to at most one future event. An unmatched spell with full
    follow-up is false, one near the right boundary is censored. Forecasts
    with incomplete future horizon or incomplete prior vacancy lookback
    are excluded from proper scoring.
    No threshold selection, no room-temperature outcome used for deadline.
    """
    y=np.asarray(count_action,float);p=np.asarray(probability,float);s=np.asarray(supported,bool);rec=np.asarray(recovery_minutes,float)
    require(y.ndim==2 and p.shape==s.shape==rec.shape==y.shape,'forecast shape mismatch')
    require(isinstance(horizon_minutes,int) and horizon_minutes>=STEP_MIN and horizon_minutes%STEP_MIN==0,'invalid horizon')
    require(np.isfinite(threshold) and 0<=threshold<=1,'invalid fixed threshold')
    require(np.isfinite(p[s]).all() and ((0<=p[s])&(p[s]<=1)).all(),'invalid supported probability')
    require(not np.isinf(rec).any() and not (rec[np.isfinite(rec)]<0).any(),'invalid recovery time')
    ev,_=detect_room_events(y,decision_time,lookback);ev=[e for e in ev if e['kind']=='long'];n,r=y.shape;h=horizon_minutes//STEP_MIN
    # The first eligible target interval is start=decision+5m.  A horizon H
    # covers action labels t through t+H/5-1.  No future row is an input.
    event_indicator=np.zeros(y.shape,bool)
    for e in ev:event_indicator[e['t'],e['room']]=True
    target=np.zeros(y.shape,bool);full=np.zeros(y.shape,bool)
    for t in range(lookback-1,n-h+1):
        target[t]=event_indicator[t:t+h].any(axis=0);full[t]=True
    valid=s&full;err=(p[valid]-target[valid])**2
    counts={'events':0,'left_censored_events':0,'matched_events':0,'missed_events':0,'timely':0,'late':0,'matched_recovery_unknown':0,'matched_recovery_exceeds_horizon':0,'alert_spells':0,'false_alert_spells':0,'false_alert_minutes':0,'duplicate_alert_spells':0,'duplicate_alert_minutes':0,'right_censored_alert_spells':0,'matched_to_left_censored_event':0,'eligible_probability_rows':int(valid.sum()),'unsupported_full_horizon_rows':int((~s&full).sum()),'probability_positive_rows':int(target[valid].sum()),'brier':float(err.mean()) if len(err) else None,'slack_minutes_values':[]}
    for j in range(r):
        events=[e for e in ev if e['room']==j]; matched=set();scorable={e['t'] for e in events if e['t']+1>=h};counts['events']+=len(scorable);counts['left_censored_events']+=len(events)-len(scorable)
        alert=s[:,j]&(p[:,j]>=threshold)
        edges=np.flatnonzero(alert&~np.r_[False,alert[:-1]])
        for t in edges:
            counts['alert_spells']+=1
            end=t+1
            while end<n and alert[end]:end+=1
            duration=(end-t)*STEP_MIN
            # Match only to the next true event inside this alert's original
            # horizon. A spell cannot keep extending that horizon or skip a
            # first event just to claim a later one.
            opening=next((e['t'] for e in events if t<=e['t']<t+h),None)
            if opening is None:
                if t+h>n:counts['right_censored_alert_spells']+=1
                else:
                    counts['false_alert_spells']+=1;counts['false_alert_minutes']+=duration
                continue
            if opening in matched:
                # Repeated independent alerts about the same arrival count
                # as duplicate spells, not extra true positives.
                counts['duplicate_alert_spells']+=1;counts['duplicate_alert_minutes']+=duration;continue
            matched.add(opening)
            if opening not in scorable:counts['matched_to_left_censored_event']+=1;continue
            counts['matched_events']+=1;lead=(opening-t+1)*STEP_MIN;need=rec[t,j]
            if np.isfinite(need):
                counts['matched_recovery_exceeds_horizon']+=int(need>horizon_minutes)
                slack=float(lead-need);counts['slack_minutes_values'].append(slack);counts['timely' if slack>=0 else 'late']+=1
            else:counts['matched_recovery_unknown']+=1
        counts['missed_events']+=len(scorable-matched)
    slack=counts.pop('slack_minutes_values');counts['recovery_slack_median_minutes']=float(np.median(slack)) if slack else None;counts['recovery_slack_min_minutes']=min(slack) if slack else None
    counts['event_recall']=counts['matched_events']/counts['events'] if counts['events'] else None
    counts['timely_fraction_of_all_events']=counts['timely']/counts['events'] if counts['events'] else None
    counts['horizon_minutes']=horizon_minutes;counts['fixed_threshold']=float(threshold);counts['lookback_minutes']=lookback*STEP_MIN
    return counts
