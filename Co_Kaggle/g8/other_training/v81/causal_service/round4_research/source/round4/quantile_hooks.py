from round4.quantile_memory import ThermalErrorMemory

def _r4_quantile_observe(a,temp):
 cfg=globals().get('V83_CONFIG',{});n=a.total_zones;key=int(getattr(a,'_v72_call_tick',-1))
 if key<0 or n<=0:return
 m=getattr(a,'_r4_qmem',None)
 if m is None or m.n!=n:a._r4_qmem=ThermalErrorMemory(n,decay=float(cfg.get('r4_qmem_decay',.985)));m=a._r4_qmem
 m.observe(key,temp)
def _r4_quantile_enqueue(a,idle,air,intercept,valves):
 m=getattr(a,'_r4_qmem',None);key=int(getattr(a,'_v72_call_tick',-1))
 if m is None or key<0:return
 pred=(idle+a.response.gain*intercept)/(1+a.response.gain*air);mask=(valves<=1.e-8)&np.isfinite(pred)&(air>0)
 m.enqueue(key,m.phase(a),pred,mask)
