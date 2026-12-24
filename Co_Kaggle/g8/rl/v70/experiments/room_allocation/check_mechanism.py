"""Mechanism tests using frozen public-evidence-only input; no simulator actions."""
from pathlib import Path
import numpy as np
from types import SimpleNamespace
import json
from room_features import departure_event_features
from fit import extracted,fit
ns={'np':np,'departure_event_features':departure_event_features};exec(Path('runtime.py').read_text().split('class AdaptiveBuildingActor(')[0],ns);Room=ns['RoomDepartureBelief']
paths=['m1_phoenix_native/traces.npz','m4_fairbanks_native/traces.npz']
g=[r for p in paths for r in extracted(p)]
m=fit(g); model=json.loads(Path('event_model.json').read_text());q=float(json.loads(Path('calibration.json').read_text())['threshold'])
x=np.vstack([r[0] for r in g]);np.testing.assert_allclose(ns['event_logits'](x,model),m.decision_function(x),rtol=0,atol=2e-14)
# Row order cannot change estimated departure probability of any room.
s=x[:26]; perm=np.arange(len(s))[::-1];np.testing.assert_array_equal(ns['event_logits'](s[perm],model),ns['event_logits'](s,model)[perm])
mixed=np.column_stack([np.linspace(0,.2,26),np.linspace(0,.1,26)]);A=ns['fuse_departure'](mixed,ns['event_logits'](s,model),2);B=ns['fuse_departure'](mixed[perm],ns['event_logits'](s,model)[perm],2)
np.testing.assert_allclose(A[perm],B,atol=1.e-14)
F=np.load(paths[0])['f'][100];a=SimpleNamespace(ctx_hod=10.,_inferred_room_cap=lambda:2,departures=True)
r=Room();r.step(a,True,10.,F,model);a.ctx_hod=12.;v=r.step(a,True,11.,F,model);assert not np.any(v) and r.features==[]
F=F.copy();F[0,6]=np.nan;assert not np.any(r.step(a,True,11.,F,model))
assert not np.any(r.step(a,False,11.,F,model))
print('Passed: exact sklearn logits; permutation invariance; probability fusion; missing tick / invalid / out-of-schedule abstention; q=',q)
