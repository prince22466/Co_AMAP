import numpy as np
from types import SimpleNamespace
from quantile_memory import ThermalErrorMemory
from pathlib import Path
from collections import Counter
# Matured only; repeated callbacks do not double count; gap resets history.
m=ThermalErrorMemory(2,step=.01,limit=.6,decay=1.)
m.observe(10,np.array([297.,296.]));m.enqueue(10,1,np.array([297.,296.]),np.ones(2,bool));m.observe(11,np.array([297.,296.]));assert not m.count.any();m.observe(12,np.array([297.10,295.95]));assert np.array_equal(m.count[1],[1,1]);m.observe(12,np.array([298.,298.]));assert np.array_equal(m.count[1],[1,1]);m.enqueue(12,1,np.array([297.,296.]),np.ones(2,bool));m.observe(14,np.array([297.,296.]));assert not m.count.any()
# Empirical expected hot overshoot matches direct discrete integration.
m=ThermalErrorMemory(2,step=.01,limit=.6,decay=1.)
err=[[-.10,.1],[.02,-.05],[.05,.2],[0.,.04],[.1,0.]]
for j,e in enumerate(err):
 key=j*3;m.observe(key,np.zeros(2));m.enqueue(key,1,np.zeros(2),np.ones(2,bool));m.observe(key+1,np.zeros(2));m.observe(key+2,np.array(e))
x=np.array([[296.99,297.02],[297.0,296.9]]);pred,sup=m.expectation(1,slice(None),x,297.,min_n=1);expected=np.mean(np.maximum(0.,x[:,None,:]+np.array(err)[None,:,:]-297.),axis=1);assert sup.all() and np.allclose(pred,expected,atol=.000001),(pred,expected)
# Recovery latch only records new release, activates on repeated measured
# warm state, and clears after actual recovery. No true occupancy input.
V83_CONFIG={'r4_latch':True,'r4_latch_weak_steps':2,'r4_latch_weak_integral':.35};V82_COUNTER=Counter();exec(Path(__file__).with_name('recovery_latch.py').read_text().split('class AdaptiveBuildingActor')[0]);a=SimpleNamespace(total_zones=2,_v72_call_tick=0,ctx_now=True,ctx_empty=False,ctx_eod_off=False,holiday_mode=False,response=SimpleNamespace(last=np.array([296.95,296.95]),sigma=np.array([.01,.01])),_v83_pocc=np.array([.15,.9]),_r3_flow_gap=np.array([4.,0.]),_r3_flow_count=np.array([0,2]),_r3_heat_prob=np.array([.2,.9]),baseline=SimpleNamespace(comfort=(294.,297.)))
assert not _r4_latch_begin(a,np.array([296.95,296.95]),294,297).any();_r4_latch_mark(a,slice(0,2),np.array([296.95,296.95]),np.array([297.20,296.95]));a._v72_call_tick=1;a.response.last=np.array([297.20,296.95]);x=_r4_latch_begin(a,a.response.last,294,297);assert not x.any();a._v72_call_tick=2;a.response.last=np.array([297.31,296.95]);x=_r4_latch_begin(a,a.response.last,294,297);assert bool(x[0]) and not bool(x[1]);a._v72_call_tick=3;a.response.last=np.array([296.93,296.95]);x=_r4_latch_begin(a,a.response.last,294,297);assert not x.any();print('causal maturity, quantile expected loss, release-only latch, measured reset PASS')
