"""Optional diagnostic: point at the archived V68 C6 development factual.jsonl.
No hidden V70 panel accessed; each row is on its original V68 trajectory.
"""
import json,numpy as np,sys
from collections import defaultdict, Counter
from types import SimpleNamespace
from pathlib import Path
src=Path(__file__).with_name('coast2.py').read_text()
src=src.split('    def _rollout_score(')[0]
s=src.replace('native = super()._build_candidates(outside, returning, current, idle, gain,\n                                            low, high, real_low, real_high, demand, lower, vacant)','native = self.native').replace('class AdaptiveBuildingActor(AdaptiveBuildingActor):','class Exp:')
ns={'np':np};exec(s,ns);a=ns['Exp']();a._running_limits=lambda:None;a.decisions={};a.response=SimpleNamespace();a.baseline=SimpleNamespace(ahus=[{'unit':1}]);a.slices={id(a.baseline.ahus[0]):slice(None)};a._cur_ahu_idx=0;a.hvac_id=SimpleNamespace(min_damper=.1,min_peak=1.,max_recirc=.7,get_ahu_max_flow=lambda i:18.5);a.AIR=.7635003;a.AIR_RHO_CP=1.2072;a.WATER=.560814;a.DISCHARGE=308.15;a.horizon=10
t=defaultdict(Counter); agg={}
for l in open(sys.argv[1]):
 if '"fairbanks_' not in l[:300]: continue
 d=json.loads(l)
 if d['weather'] not in ['fairbanks_1','fairbanks_2','fairbanks_7'] or d['load']!='heat-only':continue
 g=dict(zip(d['global_feature_names'],d['global_features']));c=dict(zip(d['candidate_feature_names'],d['candidate_features']));r=dict(zip(d['focal_zone_feature_names'],np.array(d['focal_zone_features']).T));a.ctx_now=g['occupied_schedule_now'];a.ctx_soon=g['occupied_schedule_soon'];a.ctx_people=g['observed_people'];a.ctx_tank=g['tank_K'];a.response.memory=r['memory'];a.response.sigma=r['sigma'];a.native=(np.array([bool(c['run'])]),np.array([c['sat_K']]),np.array([c['recirc']]),np.array([c['peak']]),r['candidate_damper'][None,:],r['candidate_air'][None,:],r['candidate_valve'][None,:],[d['candidate_template']])
 ret=a._build_candidates(c['outside_K'],c['return_K'],r['current_K'],r['idle_K'],r['gain'],r['target_low_K'],r['target_high_K'],g['comfort_low_K'],g['comfort_high_K'],r['demand'],r['lower_demand'],r['vacant_inferred']>0)
 run,sat,rec,peak,damper,air,vlv,labels=ret
 t[d['weather']][len(labels)]+=1
 if not c['run']:continue
 supply=np.minimum(sat,rec*c["return_K"]+(1.-rec)*c["outside_K"])[:,None];qrad=np.minimum(vlv*a.WATER*(a.ctx_tank-supply),air*np.maximum(0.,a.DISCHARGE-supply))
 flo=np.maximum(0,(peak*air.sum(1))**2.*0.0)+np.sum(air,axis=1)
 source=d['weather']; aa=agg.setdefault(source,np.zeros(7))
 aa[0]+=1;aa[1]+=flo[0]; aa[3]+=qrad[0].sum()
 if len(labels)>1:
  bins=np.r_[1.,[int(x.split('_')[-1]) for x in labels[1:]]]; eff= flo/bins; egh=qrad.sum(axis=1)/bins; idx=np.argmin(c['w_gas0']*egh+c['w_elec0']*.23*eff*peak**2)
  aa[2]+=eff[idx];aa[4]+=egh[idx];aa[5]+=idx>0;aa[6]+=bins[idx]
 else:aa[2]+=flo[0];aa[4]+=qrad[0].sum();aa[6]+=1
print(t)
print(agg)
import json
print(json.dumps({k:[round(float(x),6) for x in v] for k,v in agg.items()}))
