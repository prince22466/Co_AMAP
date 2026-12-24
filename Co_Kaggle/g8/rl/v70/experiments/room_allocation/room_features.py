"""Public-observation-only event features; same implementation in notebook."""
import numpy as np
def departure_event_features(history):
    """Five chronological (room x 13) snapshots centered on a past count drop.
    Input at current decision t uses no post-decision measurements.
    """
    hist=np.asarray(history,dtype=float)
    if hist.shape[0]!=5: raise ValueError('five consecutive observations required')
    features=[]
    # Noise and actuation are heterogeneous across rooms. Local response innovations
    # are measured in equivalent kW by V68; a centered negative impulse is an occupant departure cue.
    inn=hist[:,:,3]
    centered=inn-np.median(inn,axis=1)[:,None]
    for k in range(1,4):
        imp=centered[k]-0.5*(centered[k-1]+centered[k+1]); robust=imp-np.median(imp)
        features.extend([centered[k],robust,np.abs(robust),np.sqrt(np.abs(robust))])
    # Stabilized cues to HVAC aliasing and thermal-estimation error; no room identity.
    for k in (1,2,3):
        features.extend([hist[k,:,4],np.abs(hist[k,:,4]),hist[k,:,8],hist[k,:,9],hist[k,:,6],hist[k,:,7],
                         np.abs(hist[k,:,5]-hist[k-1,:,5]),np.abs(hist[k,:,12]-hist[k-1,:,12])])
    return np.column_stack(features)
