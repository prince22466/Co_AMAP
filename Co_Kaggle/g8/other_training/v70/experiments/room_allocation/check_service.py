"""Deterministic tests of actuator envelope: no building/weather identity and no private inputs."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
W=Path(__file__).parent
n=5
x=np.full(n,295.);un={'run':0,'pressure':0,'supply':1,'recirc':2,'zones':[{'damper':3+i} for i in range(n)]}
class Native:
    def dispatch(self,*a,**kw):
        u,ot,x,demand,lower,low,hi,continuous,discrete=a
        discrete[0]=1;continuous[:]=(0.,-.5,.4,-.5,-.5,-.5,-.5,-.5)
        air=np.full(n,.4);v=np.array([0,0,.4,.25,.25]) if self.mode=='mixed' else np.zeros(n)
        conduction=air*290.+v*50.;return air,conduction,v
    @staticmethod
    def _advance(x,free,gain,mem,air,intercept):
        t=(free+gain*intercept)/(1.+gain*air)
        return t,free+mem*(t-x)
    def _emergency_risk(self,*args):return self.risk,False
ns={'np':np,'AdaptiveBuildingActor':Native};exec((W/'service.py').read_text(),ns)
A=ns['AdaptiveBuildingActor'];a=A()
a.vac70=np.array([True,False,True,True,False]);a.safeq70=np.full(n,.02)
a.slices={id(un):slice(None)};a.areas={id(un):np.ones(n)/n};a.risk=False;a.mode='mixed'
a.response=SimpleNamespace(gain=np.full(n,.1),memory=np.full(n,.5));a.baseline=SimpleNamespace(comfort=(291.,299.))
a.AIR=.5;a.AIR_RHO_CP=1.2;a.MAX_FLOW_M3_S=10.;a.hvac_id=None;a._cur_ahu_idx=0
a.decisions={};a.support70=a.v70_room_count=0
def run(agent,xx=x,free=x):
 c=np.zeros(8);d=np.zeros(1);lo=np.full(n,291.);hi=np.full(n,299.)
 out=agent(un,310.,xx,np.zeros(n),(lo-free)/a.response.gain,lo,hi,c,d)
 return (*out,c,d)
base=run(lambda *args:Native.dispatch(a,*args));mod=run(a.dispatch)
assert np.all(mod[0][[0]]<base[0][[0]]) and mod[2][3]==0. and mod[2].max()==base[2].max()
assert np.array_equal(mod[2][[0,1,2,4]],base[2][[0,1,2,4]])
assert np.array_equal(mod[3][0:3],base[3][0:3]) and np.array_equal(mod[3][4:],base[3][4:])
assert np.array_equal(mod[4],base[4])
for block in ['risk','flow','no_vac','uncertainty','fast_cooling','fast_warming']:
 a.risk=block=='risk';a.MAX_FLOW_M3_S=0.1 if block=='flow' else 10.
 a.vac70=(np.zeros(n,dtype=bool) if block=='no_vac' else np.array([True,False,True,True,False]))
 a.safeq70=np.full(n,10. if block=='uncertainty' else .02)
 free=np.full(n,289. if block=='fast_cooling' else (301. if block=='fast_warming' else 295.))
 candidate=run(a.dispatch,free=free)
 assert all(np.array_equal(aa,bb) for aa,bb in zip(base,candidate)),block
print('Passed: own local cooling and reheat only; native AHU/pump peak and unrelated commands unchanged; no action on emergency, modeled airflow saturation, no supported vacancy, high model error, hot/cold thermal margins.')
