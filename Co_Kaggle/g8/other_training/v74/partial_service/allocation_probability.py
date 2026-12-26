def partial_probability(actor,people,n):
    pred=actor._v72_prediction
    if (not actor._v72_ready or not isinstance(pred,dict) or not pred.get('supported')
            or not math.isfinite(people) or people<=0 or abs(people-round(people))>1.e-5):return None
    cp=pred.get('count_prediction')
    if not isinstance(cp,dict) or not cp.get('supported'):return None
    cur=cp.get('current')
    tick=actor._v72_call_tick
    if not isinstance(tick,(int,np.integer)) or not isinstance(cur,dict) or cur.get('observed_aggregate')!=int(round(people)) or tuple(cur.get('interval_minutes',()))!=(-5,0) or cp.get('observed_slot')!=(tick-1)%288:return None
    mass=_v73_validate_count_distribution(cur,n)
    if mass is None or mass.shape[1]!=int(round(people))+1 or abs(float((mass@np.arange(mass.shape[1])).sum())-people)>1.e-4:return None
    a=np.asarray(pred.get('vacancy_now'),float);b=np.asarray(pred.get('vacancy_action'),float)
    v=actor._v72_room_valid
    if a.shape!=(n,) or b.shape!=(n,) or np.shape(v)!=(n,):return None
    v=np.asarray(v,bool)&np.isfinite(a)&np.isfinite(b)&(a>=0)&(a<=1)&(b>=0)&(b<=1)
    if pred.get('room_supported') is not None:
        sup=np.asarray(pred['room_supported'],bool)
        if sup.shape!=(n,):return None
        v&=sup
    return np.where(v,np.minimum(np.minimum(a,b),mass[:,0]),0.),v
