"""Pure, causal storage/service separation helpers (also in standalone NB)."""
def _service_slew(tank, target, rise, fall):
    """One 5-min lag estimate toward command, from observed full slew."""
    return min(target,tank+rise) if target>=tank else max(target,tank-fall)


def _service_supported_rate(samples):
    """Conservative support gate, not a city/layout-specific fitted threshold."""
    if len(samples)<3:return None
    a=np.asarray(samples,dtype=float)
    if not np.all(np.isfinite(a)) or np.any(a<=0.):return None
    m=float(np.median(a))
    return m if float(np.ptp(a))<=max(.05,.1*m) else None


def _service_reheat(flow,air,supply,tank,water,discharge):
    """Positive reheat kW, bounded by both water and outgoing air."""
    return np.minimum(water*flow*np.maximum(0.,tank-supply),
                      air*np.maximum(0.,np.minimum(tank,discharge)-supply))


def _service_match(flow,air,supply,reference,actual,water,discharge):
    """Inverse hydraulic flow for the same coil duty at the hotter tank.

    This is based on the published stock zero-header-resistance water-loop
    equation. Scale each effective valve by the water-to-air delta ratio,
    checking cap equality as well as range. Return None if unsupported.
    """
    flow=np.asarray(flow,dtype=float);air=np.asarray(air,dtype=float);supply=np.asarray(supply,dtype=float)
    if (flow.shape!=air.shape or air.shape!=supply.shape or
        not np.all(np.isfinite([flow,air,supply])) or
        np.any(flow<0.) or np.any(flow>1.+1e-7) or np.any(air<0.) or
        not 310.<=reference<=actual<=350. or np.any(supply>=reference)):
        return None
    old=_service_reheat(flow,air,supply,reference,water,discharge)
    new=flow*(reference-supply)/(actual-supply)
    check=_service_reheat(new,air,supply,actual,water,discharge)
    if np.any(new>flow+1e-8) or np.any(new<0.) or not np.allclose(old,check,rtol=1e-8,atol=1e-8):return None
    return np.minimum(new,1.),old
