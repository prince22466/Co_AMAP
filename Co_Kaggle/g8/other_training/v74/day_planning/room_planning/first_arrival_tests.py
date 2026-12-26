"""Portable pure tests; call from this directory. The actual competition
entry point was separately exercised by paired full closed-loop replays."""
import numpy as np
from pathlib import Path
from types import SimpleNamespace
def defs(path):
    ns={'np':np,'V72_TRAJECTORY_SCRATCH_BYTES':16*1024*1024}
    txt=Path(path).read_text().split('class AdaptiveBuildingActor')[0];exec(txt,ns)
    return ns
def mock():
    # Build three days with unequal count supports; include incomplete and
    # shifted profile support so marginal and midnight normalization is tested.
    days=[]
    for day in range(3):
        q=np.zeros((288,2,day+2));q[:,:,0]=1.
        for t in range(94,103):
            q[t,0,0]=0.; q[t,0,min(2,day+1)]=1.
        h=np.round((q@np.arange(q.shape[-1])).sum(1));v=np.ones(288,bool)
        days.append((q,h,v))
    candidates=[(d,off,0.) for d in days for off in (-1,0,1)]
    arr=np.zeros((len(candidates),3,2));arr[...,1]=2.
    return SimpleNamespace(_group=0,_completed=[days,[]],_candidates=candidates,_sum24=arr.copy(),_sum72=arr.copy(),_sum_all=arr.copy(),_future_disabled_day=False,
         _ratio=lambda x:np.divide(x[...,0],x[...,1],out=np.zeros(x.shape[:-1]),where=x[...,1]>0))
def test_rollout():
    n=defs('v2_room_policy.py');h=mock()
    p=n['day_count_mixture'](h,2,91,93,288,0.)
    assert p.shape==(195,2,4) and np.allclose(p.sum(-1),1) and np.all(p>=0)
    eta,expected,mass=n['day_reservation'](p)
    assert eta[0]<eta[1] and np.max(expected[:,0])>1
    assert n['day_count_mixture'](h,2,288,289,290,0.) is None
    h._future_disabled_day=True
    assert n['day_count_mixture'](h,2,91,93,288,0.) is None
    h=mock();h._completed[0][1][2][0]=False
    assert n['day_count_mixture'](h,2,91,93,288,0.) is None
def test_event():
    n=defs('event_room_policy.py');h=mock()
    r=n['event_aligned_role'](h._completed[0],92,13,2)
    assert r.shape==(13,2) and (r[:,0]>r[:,1]).all() and (r[:,1]>0).all() and (np.diff(r,axis=0)>=0).all()
    q=n['day_count_mixture'](h,2,91,93,288,0.)
    C=lambda x:np.full(2,x)
    heat,cool=n['_firstroom_protect'](q,C(292.),C(291.),C(.6),C(.4),C(.1),294.,298.,r)
    assert np.all(heat>=0) and np.allclose(cool,0.)
    assert heat[0]>heat[1]>0 and np.all(heat<=3.)
    heat,cool=n['_firstroom_protect'](q,C(296.),C(296.),C(.6),C(.4),C(.1),294.,298.,r)
    assert not np.any(heat) and not np.any(cool)
if __name__=='__main__':test_rollout();test_event();print('Whole-day marginal, seven closure/guard aspects and role tests passed.')
if __name__=='__main__':
    ns=defs('deadline_room_policy.py')
    h=mock()
    p=ns['room_first_arrival_cdf'](h._completed[0],92,13,2)
    assert p.shape==(13,2) and (np.diff(p,axis=0)>=0).all()
    assert p[-1,0]>p[0,0] and p[-1,1]==0.
    print('Explicit per-room first-arrival CDF test passed.')
