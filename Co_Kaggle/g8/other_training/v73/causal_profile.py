"""Pure completed-day causal occupancy intent. No simulator, truth or reward API."""
import math
import numpy as np

def v73_profile_mass(days, rooms, slot):
    """Return lower empirical occupancy mass profile for action-aligned 13 bins.

    V72's completed original posterior rows represent intervals [s,s+5min).
    At decision slot k, the official reward interval is bin k+1; the 60-min
    lead uses that bin through k+13 inclusive. No cross-day extrapolation.
    """
    if not isinstance(slot,(int,np.integer)) or not 1<=slot<=274 or rooms<1:
        return None
    profiles=[]
    for d in list(days)[-10:]:
        if not isinstance(d,(tuple,list)) or len(d)!=3:
            return None
        p,h,valid=d
        if not (isinstance(p,np.ndarray) and p.ndim==3 and p.shape[:2]==(288,rooms)
                and p.shape[2]>=1 and h.shape==(288,) and valid.shape==(288,)):
            return None
        if not np.all(valid):continue # full completed observed days only
        selected=p[slot+1:slot+14]
        if (not np.isfinite(selected).all() or np.any(selected<0.)
                or not np.allclose(selected.sum(axis=2),1.,atol=2.e-6,rtol=0.)):
            return None
        profiles.append(np.clip(1.-selected[:,:,0],0.,1.))
    if len(profiles)<3:return None
    x=np.asarray(profiles,dtype=float)
    return np.quantile(x,.25,axis=0),len(x)

def v73_positive_intent(profile,threshold,future_occ):
    """Positive evidence only; no output label grants vacancy."""
    if threshold is None:return None
    m,days=profile
    if (m.ndim!=2 or len(m)!=13 or days<3 or not np.isfinite(m).all()
            or np.any(m<0.) or np.any(m>1.) or not .0<threshold<1.):
        return None
    f=np.asarray(future_occ,dtype=float)
    if f.shape!=(m.shape[1],) or not np.isfinite(f).all() or np.any((f<0.)|(f>1.)):
        return None
    hit=m>=threshold
    near=np.any(hit,axis=0)
    delay=np.argmax(hit,axis=0)
    # A 55–60 minute marginal is not a forecast of the whole next hour.
    # Require it to confirm late prior-only events; earlier visits may end
    # before +60 min, so no extrapolation of that marginal.
    near&=(delay<9)|(f>=threshold)
    delay=np.where(near,delay,14)
    return near,delay
