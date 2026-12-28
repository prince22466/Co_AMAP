"""Public readings, documented simulator physics, adaptive physical projections."""
from __future__ import annotations
import math
import re
import numpy as np
from public_tools import Registry

RHO_CP = 1.2 * 1006.0
CARBON_KG_PER_MWH = np.array([88.19666493,87.79190866,87.87607686,87.83054163,88.00279618,88.19648183,89.70663283,93.97947901,98.85868291,100.7853521,101.3866866,101.7795612,102.5919168,103.4403736,104.1380294,104.7359292,102.0714466,97.04226176,93.57895651,92.46355045,91.72914657,90.69209747,89.76552213,88.99950995])
WEEKDAY_USD_KWH = np.array([.16]*6+[.18]*6+[.20]*7+[.16]*5)
DEFAULTS = {"fan_efficiency": .9, "cooling_cop": 3.5, "min_pressure_pa": 200., "damper_floor": .1,
            "recirculation_cap": .7, "design_pressure_pa": 2000., "room_sensor_delay_steps": 1}


def tariffs(clock, offset=0):
    h, dow = clock["hour_of_day"], clock["weekday_monday_0"]
    if not (type(h) in (float, int) and math.isfinite(h) and 0 <= h < 24
            and type(dow) is int and 0 <= dow < 7 and type(offset) is int):
        return None, None
    # Public clock is rounded from five-minute cyclic features. Advance the
    # integer slot, so an hour/day boundary cannot land on the wrong tariff
    # because of fractional-hour rounding (e.g. 05:55 + one interval).
    slot = int(round(h * 12))
    if abs(h * 12 - slot) > 1e-3:
        return None, None
    day_shift, within_day = divmod(slot + offset, 288)
    dow = (dow + day_shift) % 7
    hour = within_day // 12
    return float(WEEKDAY_USD_KWH[hour]) if dow < 5 else .16, float(CARBON_KG_PER_MWH[hour]/1000)


def finite(v):
    return np.all(np.isfinite(v))


class Building:
    def __init__(self, archive, overrides=None):
        self.a = archive
        self.c = archive.contract
        self.registry = Registry(self.c)
        self.params = dict(DEFAULTS)
        overrides = overrides or {}
        if set(overrides) - set(DEFAULTS):
            raise ValueError("unknown physics parameter")
        for key, value in overrides.items():
            if type(value) not in (int,float) or not math.isfinite(value):
                raise ValueError(f"invalid physics parameter {key}")
        self.params.update(overrides)
        p = self.params
        if not (0 < p["fan_efficiency"] <= 1 and p["cooling_cop"] > 0 and p["min_pressure_pa"] > 0
                and 0 <= p["damper_floor"] <= 1 and 0 <= p["recirculation_cap"] <= 1
                and p["design_pressure_pa"] > 0 and p["room_sensor_delay_steps"] in (0,1)):
            raise ValueError("invalid physics parameter range")
        self.params["room_sensor_delay_steps"] = int(p["room_sensor_delay_steps"])
        self.param_sources = {k: "explicit public configuration" if k in overrides else "shipped simulator default/prior, unverified for this building" for k in DEFAULTS}
        self.explicit=set(overrides)
        self.obsidx = {x["id"]: i for i, x in enumerate(self.c["observations"])}
        if len(self.obsidx) != len(self.c["observations"]):
            raise ValueError("duplicate observation name")
        assignments = self.c["building"]["ahu_zone_assignments"]
        self.ahus = sorted(assignments, key=lambda x: int(x.split("_")[-1]))
        self.rooms = sorted({r for rs in assignments.values() for r in rs}, key=lambda x: int(x.split("_")[-1]))
        self.groups = [np.array([self.rooms.index(r) for r in assignments[ahu]], dtype=int) for ahu in self.ahus]
        if sorted([i for g in self.groups for i in g]) != list(range(len(self.rooms))) or any(not len(g) for g in self.groups):
            raise ValueError("ambiguous or empty AHU assignment")
        self.vavs = ["VAV_"+r.split("_")[-1] for r in self.rooms]
        self.pressure_floor=np.full(len(self.ahus),p["min_pressure_pa"])
        self.recirc_cap=np.full(len(self.ahus),p["recirculation_cap"])
        self.damper_floor=np.full(len(self.rooms),p["damper_floor"])
        self.limit_calibration={k:{} for k in ("pressure_floor","recirc_cap","damper_floor")}
        self.area = np.ones(len(self.rooms))
        self.area_source = "equal weight fallback (zone geometry mapping unavailable)"
        try:
            from scipy.ndimage import label
            # Explicit bundled geometry only: never follow arbitrary archived paths.
            with np.load(archive.path/"geometry.npz", allow_pickle=False) as g:
                components, n = label(g["zone_map"] == 0)
                sizes = np.bincount(components.ravel())[1:]
            if n == len(self.rooms) and self.rooms == ["room_"+str(i+1) for i in range(n)] and np.all(sizes>0):
                self.area = sizes.astype(float)
                self.area_source = "public zone_map, row-major connected region numbering"
        except (ImportError, OSError, KeyError, ValueError):
            pass

    def unpack(self, packet):
        vals = packet["readings_native"]
        def get(name):
            x = vals[self.obsidx[name]] if name in self.obsidx else None
            return float(x) if type(x) in (int,float) and math.isfinite(x) else np.nan
        def vav(suffix):
            return np.array([get(v+"_"+suffix) for v in self.vavs])
        def ahu(suffix):
            return np.array([get("ahs_"+a+"_"+suffix) for a in self.ahus])
        return {"temp": vav("zone_air_temperature_sensor"), "damper": vav("supply_air_damper_percentage_command"),
                "valve": vav("reheat_valve_percentage_command"), "qmax": vav("supply_air_flowrate_setpoint"),
                "p": ahu("supply_air_static_pressure_sensor"), "q": ahu("supply_air_flowrate_sensor"),
                "sat": ahu("supply_air_temperature_setpoint"), "r": ahu("recirculation_percentage_command"),
                "out": ahu("outside_air_temperature_sensor"), "on": ahu("supervisor_run_command"),
                "hws_on":get("hws_supervisor_run_command"), "tank":get("hws_supply_water_temperature_sensor"),
                "water_p":get("hws_differential_pressure_sensor"), "count":get("num_occupants"),
                "mode":get("comfort_mode_now"), "soon":get("comfort_mode_soon"),
                "low":vav("zone_air_heating_temperature_setpoint_sensor"), "high":vav("zone_air_cooling_temperature_setpoint_sensor"),
                "clock":packet["clock"], "step":packet["step"]}

    def mixed(self, sensor, temp):
        return np.array([sensor["r"][i]*np.average(temp[g], weights=self.area[g])+(1-sensor["r"][i])*sensor["out"][i]
                         for i,g in enumerate(self.groups)])

    def energy(self, sensor, temp, offset=0):
        p = self.params
        mix = self.mixed(sensor,temp)
        fan = np.maximum(0,sensor["q"])*sensor["p"]*(2.0-sensor["r"])/p["fan_efficiency"]
        cooling = np.maximum(0,sensor["q"])*RHO_CP*np.maximum(mix-sensor["sat"],0)/p["cooling_cop"]
        fan = np.where(sensor["q"] == 0,0.,fan); cooling = np.where(sensor["q"] == 0,0.,cooling)
        invalid = (~np.isfinite(sensor["q"])) | (sensor["q"]<0) | (sensor["p"]<0) | (sensor["r"]<0) | (sensor["r"]>1)
        fan[invalid]=np.nan; cooling[invalid]=np.nan
        dt = self.c["step_simulated_seconds"]/3.6e6  # W -> kWh for one interval
        rates = tariffs(sensor["clock"], offset)
        kwh = float(np.sum(fan+cooling)*dt)
        return {"ahus":{a:{"flow_m3_s": float(sensor["q"][i]),"fan_W":float(fan[i]),"cooling_W":float(cooling[i]),
                         "fan_kWh_5min":float(fan[i]*dt),"cooling_kWh_5min":float(cooling[i]*dt), "mixed_air_K":float(mix[i])}
                         for i,a in enumerate(self.ahus)},
                "ahu_electric_kWh":kwh,"estimated_ahu_cost_USD":kwh*rates[0] if rates[0] is not None else None,
                "estimated_ahu_carbon_kg":kwh*rates[1] if rates[1] is not None else None,
                "boiler_gas_kWh":None,"pump_electric_kWh":None,
                "scope":"AHU estimate only; not official loss, gas, boiler, pump or complete building energy"}

    def demand(self,sensor):
        return self._demand(sensor)

    def _demand(self,sensor):
        demand=np.zeros(len(self.rooms))
        for i,g in enumerate(self.groups):
            demand[g]=np.maximum(0,sensor["qmax"][g])*np.maximum(0,sensor["damper"][g])*np.sqrt(np.maximum(0,sensor["p"][i])/self.params["design_pressure_pa"])
        return demand

    def zone_flows(self,sensor):
        d=self.demand(sensor); flow=np.zeros(len(d))
        for i,g in enumerate(self.groups):
            den=np.sum(d[g])
            if not finite(d[g]) or not np.isfinite(sensor["q"][i]) or sensor["q"][i]<0:
                flow[g]=np.nan
            elif den>0:
                flow[g]=d[g]*sensor["q"][i]/den
            else:
                flow[g]=0 if sensor["q"][i]==0 else np.nan
        return flow

    def learn_flow(self,states):
        """Identify effective scale and, only with observed plateau, saturation.
        Uses effective pressure, dampers, zone design-flow readings and measured total flow.
        """
        ds=np.array([self.demand(s) for s in states]); q=np.array([s["q"] for s in states])
        result=[]
        for i,g in enumerate(self.groups):
            x=np.sum(ds[:,g],axis=1); y=q[:,i]
            mask=np.isfinite(x)&np.isfinite(y)&(x>0.02)&(y>0)
            x=x[mask]; y=y[mask]
            n=len(x)
            if n<24:
                result.append({"scale":1.0,"cap":None,"samples":n,"residual_m3_s":None,"support_demand":[None,None],"qualified":False})
                continue
            # Chronological trailing calibration; no future data.
            cut=max(12,int(.8*n)); xx,yy=x[:cut],y[:cut]
            scale=float(np.quantile(yy/xx,.9))
            raw=scale*xx
            cap=None
            upper=float(np.max(yy))
            plateau=(np.abs(yy-upper)<.015*max(upper,.1))&(raw>1.08*upper)
            if np.sum(plateau)>=5 and np.ptp(raw[plateau])>0.05*upper:
                cap=upper
            pred=scale*x[cut:]; pred=np.minimum(pred,cap) if cap is not None else pred
            error=np.abs(pred-y[cut:]); width=float(np.quantile(error,.95))
            # Historical fit quality and input support, not a guarantee of prediction.
            result.append({"scale":scale,"cap":cap,"samples":n,"calibration_samples":n-cut,"residual_m3_s":width,
                           "support_demand":[float(np.min(xx)),float(np.max(xx))],
                           "qualified":bool(n-cut>=8 and width<=max(.10,.10*float(np.median(y[cut:]))))})
        return result

    def calibrate_limits(self,states,packets):
        """Learn clipped physical limits from observed executed-vs-command pairs.
        Requires at least 3 consistent informative observations; no arbitrary
        change when the system has never exposed the limit.
        """
        for kind,names,fields,observed,array,param,direction in (
          ("pressure_floor",self.ahus,["ahs:"+a+"_supply_air_static_pressure_setpoint" for a in self.ahus],"p",self.pressure_floor,"min_pressure_pa",1),
          ("recirc_cap",self.ahus,["ahs:"+a+"_recirculation_percentage_command" for a in self.ahus],"r",self.recirc_cap,"recirculation_cap",-1),
          ("damper_floor",self.rooms,[v+":supply_air_damper_percentage_command" for v in self.vavs],"damper",self.damper_floor,"damper_floor",1)):
            samples=[[] for _ in names]
            for state,packet in zip(states,packets):
                previous=packet["previous_action"]
                if previous is None:continue
                command=self.registry.named(previous)
                for i,key in enumerate(fields):
                    y=state[observed][i]; x=command[key]
                    if kind=="pressure_floor" and state["on"][i]!=1:continue
                    tol=.0001 if kind!="pressure_floor" else .1
                    if finite([x,y]) and direction*(y-x)>tol:
                        samples[i].append(y)
            for i,(name,values) in enumerate(zip(names,samples)):
                med=float(np.median(values)) if values else None
                qualified=bool(len(values)>=3 and np.ptp(values)<=max(.0001,.001*abs(med)))
                if qualified and param not in self.explicit:
                    array[i]=med
                self.limit_calibration[kind][name]={"effective":float(array[i]),"informative_samples":len(values),
                  "source":"observed clipping" if qualified and param not in self.explicit else self.param_sources[param]}

    def project_equipment(self,state,action,flowfit):
        named=self.registry.named(action)
        p=self.params
        s={k:(v.copy() if isinstance(v,np.ndarray) else v) for k,v in state.items()}
        for i,a in enumerate(self.ahus):
            pre="ahs:"+a+"_"
            s["on"][i]=named[pre+"supervisor_run_command"]
            s["p"][i]=max(self.pressure_floor[i], named[pre+"supply_air_static_pressure_setpoint"]) if s["on"][i] else 0
            s["r"][i]=min(self.recirc_cap[i], named[pre+"recirculation_percentage_command"])
            s["sat"][i]=named[pre+"supply_air_temperature_setpoint"]
        s["damper"]=np.array([max(self.damper_floor[i],named[v+":supply_air_damper_percentage_command"]) for i,v in enumerate(self.vavs)])
        s["valve"]=np.array([named[v+":reheat_valve_percentage_command"] for v in self.vavs])
        s["hws_on"]=named["hws:supervisor_run_command"]
        s["water_p"]=named["hws:differential_pressure_setpoint"] if s["hws_on"] else 0.
        # Tank temperature remains current measured temperature; no instantaneous setpoint jump.
        d=self.demand(s); diagnostics=[]
        for i,g in enumerate(self.groups):
            f=flowfit[i]; x=float(np.sum(d[g])); y=x*f["scale"]
            if f["cap"] is not None: y=min(y,f["cap"])
            s["q"][i]=y if s["on"][i] else 0.
            lo,hi=f["support_demand"]; inrange=lo is not None and .9*lo<=x<=1.1*hi
            diagnostics.append({"ahu":self.ahus[i],"support":bool(not s["on"][i] or (f["qualified"] and inrange)),
                                "residual_m3_s":0.0 if not s["on"][i] else f["residual_m3_s"],"demand_m3_s":x})
        return s,diagnostics
