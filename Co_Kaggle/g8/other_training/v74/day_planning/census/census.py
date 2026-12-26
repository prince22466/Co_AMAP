"""Read-only, post-action meter / comfort attribution for an exact, pinned R3 replay.
The --benchmark implementation and generated FIT index are supplied externally;
no raw room labels or per-tick records are published. Use run_census.sh.
"""
from pathlib import Path
import math, json, sys, hashlib
from collections import Counter, defaultdict
from datetime import timedelta
import numpy as np
import pandas as pd
BINS=("gas","compressor","fan","pump","ashp")
def window(dateidx,occupied,history):
    n=len(occupied); labels=np.empty(n,dtype='U25')
    for day in np.unique(dateidx):
        ix=np.flatnonzero(dateidx==day); opens=ix[occupied[ix]]
        if not len(opens):labels[ix]="no_observed_occupancy_day";continue
        lo,hi=opens[0],opens[-1]
        for j in ix:
            if j<lo: 
                g=lo-j; labels[j]='preopen_le60' if g<=12 else ('preopen_65to180' if g<=36 else 'preopen_gt180')
            elif j>hi:
                g=j-hi;labels[j]='postclose_le60' if g<=12 else ('postclose_65to180' if g<=36 else 'postclose_gt180')
            elif not occupied[j]:labels[j]='within_day_vacancy'
            else: labels[j]='first60_occupied' if j-lo<12 else 'later_occupied'
    return labels
def append_nested(dd,k,vals):
    dd.setdefault(k,Counter()).update(vals)
class Census:
    def __init__(self,env,names):
        self.rows=[];self.rate_cache={};self.names=sorted(names);self.env=env;self.zone_energy={};self.zones={}
        f=env.building.simulator; self.fx=f;hv=f._hvac;room=f.building.room_dict
        for vid,v in hv.vavs.items():
            zs=[z for z in hv.get_zones_for_vav(vid) if z in names]
            if not zs:continue
            cnt=sum(len(room[z]) for z in zs);share={z:len(room[z])/cnt for z in zs}
            old=v.compute_reheat_energy_rate
            def wrapped(*a,_old=old,_vid=vid,_share=share,**kw):
                result=_old(*a,**kw)
                # Record delivered coil heat, not billed fuel. Original value and control are untouched.
                if _vid in self.zone_energy:raise ValueError("solver unexpectedly calls coil more than once per tick")
                self.zone_energy[_vid]=(float(result),_share)
                return result
            v.compute_reheat_energy_rate=wrapped
        self.vav_count=sum(1 for vid in hv.vavs if any(z in names for z in hv.get_zones_for_vav(vid)))
    def rates(self,p):
        d=(p.date(),p.hour)
        if d in self.rate_cache:return self.rate_cache[d]
        rew=self.env.reward_function; rates={}
        w=rew.weights; wsum=sum(w.values());ee=rew._electricity_energy_cost;gg=rew._natural_gas_energy_cost
        for name,method,wkey in [('energy','cost','energy_cost_weight'),('carbon','carbon','carbon_emission_weight')]:
            e,g=getattr(ee,method),getattr(gg,method);duration=p+timedelta(minutes=5)
            div=e(p,duration,rew._max_electricity_rate)+g(p,duration,rew._max_natural_gas_rate)
            assert div>0
            rates[name+'_elec']=float(w[wkey]/wsum*e(p,duration,12000)/div)
            rates[name+'_gas']=float(w[wkey]/wsum*g(p,duration,12000)/div)
        rates['raw_usd_per_kWh_electric']=float(ee.cost(p,p+timedelta(minutes=5),12000))
        self.rate_cache[d]=rates;return rates
    def add(self,info,terms,kwh):
        p=pd.Timestamp(info.start_timestamp.ToJsonString());rate=self.rates(p);rf=self.env.reward_function
        row=dict(steps=1.,**terms,**{'kWh_'+k:v for k,v in kwh.items()})
        for name in ['energy','carbon']:
            for k,v in kwh.items():
                row[name+'_'+k]=v*rate[name+('_gas' if k=='gas' else '_elec')]
            assert math.isclose(sum(row[name+'_'+k] for k in kwh),terms[name],abs_tol=1e-8,rel_tol=1e-6),(terms[name],row)
        names=self.names; units=info.zone_reward_infos; av=np.array([units[z].average_occupancy for z in names]);T=np.array([units[z].zone_air_temperature for z in names]);lo=np.array([units[z].heating_setpoint_temperature for z in names]);hi=np.array([units[z].cooling_setpoint_temperature for z in names])
        cool=np.maximum(T-hi,0); cold=np.maximum(lo-T,0);dev=np.maximum(cold,cool);w=rf._productivity_deviation_ref
        frac=av*np.where(dev<=w,dev/w,1+((dev-w)/w)**2);sp=frac.sum(); D=np.zeros_like(frac) if sp==0 else frac/sp*terms['comfort']
        assert sp>0 or abs(terms['comfort'])<1e-8
        occ=av>0;flow=np.array([units[z].air_flow_rate for z in names]); reheat=dict.fromkeys(names,0.)
        assert set(info.zone_reward_infos)==set(names);assert len(self.zone_energy)==self.vav_count,(len(self.zone_energy),self.vav_count)
        for val,shares in self.zone_energy.values():
            for z,sh in shares.items():reheat[z]+=val*sh/12000.
        self.zone_energy.clear()
        q=np.array([reheat[z] for z in names])
        vals={'roomsteps':np.ones_like(av),'personsteps':av,'comfort':D,'cold_comfort':D*(cold>0),'hot_comfort':D*(cool>0),'flow_m3':300.*flow,'reheat_kWh_th':q,'over2K_occ':(dev>2)&occ}
        row.update(occupied_roomsteps=int(occ.sum()),empty_roomsteps=len(occ)-int(occ.sum()))
        self.rows.append((p,row,vals,occ,rate))
    def report(self):
        rs=self.rows;dates=np.array([r[0].date().isoformat() for r in rs]); occ=np.stack([r[3] for r in rs]);ba=window(dates,occ.any(axis=1),None);ra=np.stack([window(dates,col,None) for col in occ.T]).T
        allv=Counter(); building={};vac={};tar={};shift={};hbins={};days={};room={}
        for i,(p,row,vals,mask,rates) in enumerate(rs):
            allv.update(row);append_nested(building,ba[i],row);append_nested(tar,format(rates['raw_usd_per_kWh_electric'],'.2f'),row);append_nested(hbins,f'{p.hour:02d}',row)
            r=mask.mean();key='empty' if r==0 else ('up_to_25pct_occupied' if r<=.25 else ('25_to_50pct_occupied' if r<=.5 else ('50_to_75pct_occupied' if r<=.75 else ('75_to_100pct_partial' if r<1 else 'fully_occupied'))))
            append_nested(vac,key,row);append_nested(days,dates[i],row)
            for label in np.unique(ra[i]):
                m=ra[i]==label;append_nested(room,label,{k:float(v[m].sum()) for k,v in vals.items()})
        for day in days:
            # Relaxation: reassign each fuel's fixed daily kWh to its own cheapest
            # 5-min interval (unbounded power, no losses, storage or comfort constraints).
            # Use full 24 hours INCLUDING censored start/end dates, favoring the bound.
            pp=pd.Timestamp(str(day),tz='UTC');rates=[self.rates(pp+timedelta(hours=j)) for j in range(24)]
            for f in ('gas','elec'):
                ks=['gas'] if f=='gas' else [k for k in BINS if k!='gas']
                kwh=sum(days[day]['kWh_'+k] for k in ks)
                cost=sum(days[day][term+'_'+k] for k in ks for term in ('energy','carbon'))
                minrate=min(r['energy_'+f]+r['carbon_'+f] for r in rates)
                shift[f]=shift.get(f,0.)+cost-minrate*kwh
        return dict(all=allv,by_building_phase=building,by_room_phase=room,by_occupied_room_share=vac,by_price_usd_kWh=tar,by_tariff_hour=hbins,shift_only_optimistic_upper_bound_score_sums=shift,complete_steps=len(rs),local_day_labels='reward interval start UTC; first and last dates partially observed; no hidden labels in action path')
