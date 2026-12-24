"""One learner for signed entry/exit residuals. Unknown entrant identities stay uncertain."""
from pathlib import Path
import numpy as np
from room_features import departure_event_features
def signed_x(history,change):
    f=np.array(history,copy=True)
    if change>0: f[:,:,3]*=-1
    return departure_event_features(f)
def shared_extract(path):
    d=np.load(path);f=d['f'];y=d['y'];c=f[:,0,0];assert np.allclose(c[3:-3],y.sum(axis=1)[1:-5]);rows=[]
    for t in range(3,len(f)-3):
        dc=round(c[t]-c[t-1])
        if not dc or not f[t,0,2] or c[t]<=0:continue
        matched=(y[t-2]-y[t-3])*np.sign(dc)
        if not np.all(matched>=0) or not np.isclose(matched.sum(),abs(dc)):continue
        rows.append((signed_x(f[t-1:t+4],dc),matched,abs(dc),np.sign(dc)))
    return rows
