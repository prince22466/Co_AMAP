"""Reheat-only boundary and gain tests with reversible colocated actuators."""
from pathlib import Path
src=(Path('check_service.py').read_text()).replace("exec((W/'service.py').read_text(),ns)","exec((W/'overlay_trim.py').read_text(),ns)")
src=src.split('base=run(')[0]
exec(src)
a.ctx_tank=340.;a.WATER=1.;a.DISCHARGE=324.
base=run(lambda *args:Native.dispatch(a,*args));mod=run(a.dispatch)
assert all(np.array_equal(mod[i],base[i]) for i in [0,3,4])
assert mod[2][2]==base[2][2]==mod[2].max() and np.all(mod[2][[0,1]]==0.)
assert np.all(mod[2][[3,4]]<base[2][[3,4]]),mod[2]
for how in ['tank','emergency','forecast','airflow','uncertainty','freecold','freehot']:
 a.ctx_tank=300 if how=='tank' else 340;a.risk=how=='emergency';a._emergency_risk=lambda *args: (a.risk,how=='forecast')
 a.MAX_FLOW_M3_S=.1 if how=='airflow' else 10.;a.safeq70=np.full(n,10. if how=='uncertainty' else .02)
 free=np.full(n,289. if how=='freecold' else (301. if how=='freehot' else 295.))
 candidate=run(a.dispatch,free=free)
 assert all(np.array_equal(aa,bb) for aa,bb in zip(base,candidate)),how
print('Passed: reheat-only room trim; air, peak water, AHU and all non-reheat commands retained. Unsupported tank, current or forecast risk, capped flow, large uncertainty, excessive heating/cooling abstain.')
