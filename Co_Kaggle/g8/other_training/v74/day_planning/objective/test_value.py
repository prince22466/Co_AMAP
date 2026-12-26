from types import SimpleNamespace as S
import numpy as np
from pathlib import Path
src=(Path(__file__).parent/'value.py').read_text();exec(src)
def fresh():
 a=S(_v73_note=lambda *args:None,_v73_planner_blocked=False,baseline=S(_v73_complete_mapping=True),_v72_ready=True,response=S(gain=np.ones(2),slab_coupling=np.array([.03,.04]),ua_env=np.array([.008,.01]),SLAB_ALPHA=.022),horizon=6)
 p=np.zeros((288,2,2));p[:,:,1]=1;H=np.full(288,2);v=np.ones(288,bool)
 h=S(_completed=[[(p,H,v)]*3,[]]);a._v72_model=S(model=S(trajectory_history=h))
 for t in range(72,3*288+84):
    h._last_tick=t;day_update(a,np.array([287.,310.]),t//288,t%288/12.)
 return a,h
def test_support():
 a,h=fresh(); assert a._dv['watch'];g=day_grad(a,293.,297.,slice(0,2)); assert g is not None and g[0]<0 and g[1]>0
def test_discontinuity():
 a,h=fresh();day_update(a,np.ones(2)*300,3,7.25)
 assert not a._dv['watch'] and not a._dv['archive'][True]
def test_stale():
 a,h=fresh();h._last_tick-=1;assert day_grad(a,293.,297.,slice(0,2)) is None
def test_blocked():
 a,h=fresh();a._v73_planner_blocked=True;assert day_grad(a,293.,297.,slice(0,2)) is None
def test_no_future():
 a,h=fresh();one=day_grad(a,293.,297.,slice(0,2));a._dv['raw'][:]=900
 assert np.allclose(one,day_grad(a,293.,297.,slice(0,2)))
if __name__=='__main__':
 for fn in (test_support,test_discontinuity,test_stale,test_blocked,test_no_future):fn()
 print('5 tests passed')
