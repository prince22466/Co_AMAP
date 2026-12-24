"""Offline-only audit of actions as sent; never queried by a policy."""
from collections import Counter
import math,numpy as np
from Co_Kaggle.g8.rl.p24.research.shared_plant.inventory import inventory_kwh

def install(policy,env,version):
    met=Counter();events=[]
    if version in ('v68','v67','hold_only_frozen','tank_hold'):return met,events
    ah=type(policy.actor)
    if version=='equal3_hold':
        ah=next(k for k in ah.mro() if 'dispatch' in k.__dict__)
    par=next(k for k in ah.mro()[1:] if 'dispatch' in k.__dict__)
    if 'dispatch' not in ah.__dict__:return met,events
    old=par.dispatch;new=ah.dispatch
    parent_action=None;oldret=None;emflag=False;foreflag=False
    def saved(self,unit,outside,current,demand,lower,low,high,continuous,discrete,*,flush_only=False):
        nonlocal parent_action,oldret,emflag,foreflag
        keys=('emergency_tail_safe','fallback_extreme','forecast_safe_fallback')
        bef=sum(self.decisions.get(k,0) for k in keys);fore=self.decisions.get('forecast_handled_by_mpc',0)
        tx=old(self,unit,outside,current,demand,lower,low,high,continuous,discrete,flush_only=flush_only)
        parent_action=continuous.copy();oldret=tx;emflag=sum(self.decisions.get(k,0) for k in keys)>bef;foreflag=self.decisions.get('forecast_handled_by_mpc',0)>fore
        return tx
    def traced(self,unit,outside,current,demand,lower,low,high,continuous,discrete,*,flush_only=False):
        nonlocal parent_action
        parent_action=None
        tx=new(self,unit,outside,current,demand,lower,low,high,continuous,discrete,flush_only=flush_only)
        a,b=parent_action,continuous
        if a is None or np.array_equal(a,b):return tx
        d=[z['damper'] for z in unit['zones']];rev={i:k for k,i in self.baseline.fields.items()}
        vv=[env.building.simulator.hvac.vavs[rev[z['temperature']].split('_zone_air_temperature_sensor')[0]] for z in unit['zones']]
        hd=vv[0].air_handler
        def oa(c):
            r=min(hd._max_recirculation,max(0.,(1.+float(c[unit['recirc']]))/2.))
            p=max(hd._min_supply_air_static_pressure,(1.+float(c[unit['pressure']]))*1000.)
            f=np.array([max(1e-5,max(x._min_damper_setting,(1+float(c[j]))/2)*x._max_air_flow_rate*math.sqrt(p/x._max_air_flow_static_pressure)) for j,x in zip(d,vv)])
            return (1.-r)*f*min(1.,hd.max_air_flow_rate/max(f.sum(),1e-15))
        aa,bb=oa(a),oa(b)
        g=self.response.gain[self.slices[id(unit)]];free=low-g*lower
        t1=(free+g*oldret[1])/(1+g*oldret[0]);t2=(free+g*tx[1])/(1+g*tx[0])
        events.append((vv,aa,bb))
        met['changed_ahus']+=1;met['changed_room_commands']+=len(vv)
        met['native_emergency_changed']+=int(emflag)
        met['native_forecast_repair_changed']+=int(foreflag)
        met['native_off_to_new_valves']+=int(np.all(oldret[2]==0.) and np.any(tx[2]>0))
        met['native_heat_to_new_zero_valves']+=int(np.any(oldret[2]>0) and np.all(tx[2]==0.))
        met['max_abs_nominal_350K_predicted_delta_K']=max(met['max_abs_nominal_350K_predicted_delta_K'],float(np.max(abs(t1-t2))))
        return tx
    par.dispatch=saved;ah.dispatch=traced
    return met,events

def observe(met,events):
    for vv,aa,bb in events:
        actual=np.array([v.flow_rate_demand*(1.-v.air_handler.recirculation) for v in vv])
        met['max_command_to_executed_outdoor_m3s_abs']=max(met['max_command_to_executed_outdoor_m3s_abs'],float(abs(actual-bb).max()))
        delta=actual-aa
        met['outdoor_shortfall_room_events_gt_1e-5_m3s']+=int((delta< -1e-5).sum())
        met['worst_outdoor_m3s_shortfall']=max(met['worst_outdoor_m3s_shortfall'],-float(delta.min()))
    events.clear()

def inventory(env):
    try:return inventory_kwh(env.building.simulator)
    except (AttributeError,TypeError):return None
