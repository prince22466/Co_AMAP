"""Conservative, label-free projection of a learned vacancy prediction."""
import math
import numpy as np


def project_v72_vacancies(prediction, people, service, ready, required_room_valid):
    """Use direct learned admissions, never intersect with native proposals.

    `prediction` is calculated from causal public observations only. Unsupported
    model/aggregate/features mean ordinary occupied comfort for every uncertain
    room. An observed positive building count cannot justify all rooms vacant.
    No per-room capacity or actual occupancy label is consulted here.
    """
    valid=np.asarray(required_room_valid,dtype=bool)
    if valid.ndim!=1: raise ValueError('room support must be a vector')
    n=len(valid);empty=np.zeros(n,dtype=bool)
    if not service:return empty,'not_in_service'
    if not math.isfinite(float(people)) or people<=0 or abs(people-round(people))>1.e-5:
        return empty,'no_supported_positive_aggregate'
    if not ready:return empty,'uncertain_history'
    if prediction is None or not bool(prediction.get('supported',False)):
        return empty,'model_unsupported'
    score=np.asarray(prediction.get('admission_score'),dtype=float)
    p_now=np.asarray(prediction.get('vacancy_now'),dtype=float)
    p_action=np.asarray(prediction.get('vacancy_action'),dtype=float)
    threshold=float(prediction.get('threshold',math.nan))
    if score.shape!=(n,) or p_now.shape!=(n,) or p_action.shape!=(n,) or not math.isfinite(threshold) or threshold<0.:
        return empty,'model_contract_invalid'
    room_ok=valid&np.isfinite(score)&np.isfinite(p_now)&np.isfinite(p_action)&(score>=0.)&(score<=1.)&(p_now>=0.)&(p_now<=1.)&(p_action>=0.)&(p_action<=1.)
    # Model may supply room-specific support learned exclusively from public data.
    if prediction.get('room_supported') is not None:
        rs=np.asarray(prediction['room_supported'],dtype=bool)
        if rs.shape!=(n,):return empty,'model_contract_invalid'
        room_ok &= rs
    proposed=room_ok&(score>=threshold)
    if prediction.get('admit_vacant') is not None:
        learned_admit=np.asarray(prediction['admit_vacant'],dtype=bool)
        if learned_admit.shape!=(n,):return empty,'model_contract_invalid'
        proposed &= learned_admit  # frozen direct model's own public-aggregate projection
    # No assumption of identical bounded room capacities; only the necessary
    # logical consistency condition for a positive actual aggregate.
    if proposed.all():return empty,'aggregate_contradiction'
    return proposed,'learned_direct'
