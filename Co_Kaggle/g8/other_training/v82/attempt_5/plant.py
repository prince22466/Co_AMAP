"""Research-only, energy-conserving HWS service-equivalence proposals.
No competition simulator private state or scored feedback at runtime."""
from dataclasses import dataclass
import math
import numpy as np

@dataclass(frozen=True)
class Plant:
    """SI except valve Kv in m3/h/sqrt(bar), pressure in bar."""
    kv: np.ndarray
    header_R: float
    max_pressure_bar: float
    efficiency: float
    C_J_K: float
    UA_W_K: float
    rate_K_min: float
    cp_rho: float=4.18e6
    def validate(self):
        k=np.asarray(self.kv,float)
        if k.ndim!=1 or not k.size or not np.isfinite(k).all() or np.any(k<=0): raise ValueError('Kv')
        if not all(map(math.isfinite,(self.header_R,self.max_pressure_bar,self.efficiency,self.C_J_K,self.UA_W_K,self.rate_K_min))):raise ValueError('invalid plant')
        if not (self.header_R>=0 and self.max_pressure_bar>0 and 0<self.efficiency<=1 and self.C_J_K>0 and self.UA_W_K>=0 and self.rate_K_min>=0):raise ValueError('invalid plant')

def actual_flow(plant,pressure,valves):
    """Simulator's common header equation, allocated to each coil."""
    plant.validate();v=np.asarray(valves,float);k=np.asarray(plant.kv,float)
    if v.shape!=k.shape or np.any(v<0) or np.any(v>1) or not np.isfinite(v).all() or not 0<=pressure<=plant.max_pressure_bar:raise ValueError('action')
    q=v*k;return q*np.sqrt(pressure/(1+plant.header_R*q.sum()**2))/3600.

def coil_heat(plant,Twater,Tair,air_capacity,pressure,valves,discharge_limit=308.15):
    """Signed actual heat; positive heat capped by the legal discharge temperature."""
    Tair=np.asarray(Tair,float);A=np.asarray(air_capacity,float)
    f=actual_flow(plant,pressure,valves);W=plant.cp_rho*f;gap=Twater-Tair
    raw=np.minimum(W,A)*gap
    return np.where(gap>0,np.minimum(raw,A*np.maximum(0.,discharge_limit-Tair)),raw)

def min_pressure_equal_heat(plant,Twater,Tair,air_capacity,heat,discharge_limit=308.15):
    """Lowest pressure and corresponding valves for nonnegative requested watts.
    For equivalent delivered heat, saturated coils need no excess water.
    Returns None if service cannot be delivered under legal constraints."""
    plant.validate();S=np.asarray(Tair,float);A=np.asarray(air_capacity,float);Q=np.asarray(heat,float);K=np.asarray(plant.kv,float)
    if not (S.shape==A.shape==Q.shape==K.shape) or not np.isfinite(np.r_[S,A,Q,Twater]).all() or np.any(A<0) or np.any(Q<0):return None
    gap=Twater-S;cap=A*np.minimum(np.maximum(0.,gap),np.maximum(0.,discharge_limit-S))
    if np.any(Q>cap+1e-6):return None
    flow=np.divide(Q,plant.cp_rho*gap,out=np.zeros_like(Q),where=gap>0)
    ratio=3600.*flow/K;peak=float(ratio.max())
    if peak==0:return 0.,np.zeros_like(Q),0.
    v=ratio/peak;dp=peak**2*(1.+plant.header_R*float((v*K).sum())**2)
    if dp>plant.max_pressure_bar+1e-9:return None
    dp=min(dp,plant.max_pressure_bar)
    q=coil_heat(plant,Twater,S,A,dp,v,discharge_limit)
    if np.max(np.abs(q-Q))>1e-5:return None
    pump=float(actual_flow(plant,dp,v).sum()*dp*1e5/plant.efficiency)
    return dp,v,pump

def choose_charge_target(plant,T,ambient,heat_now,future_heat=None,dt=300.,reserve_temp=310.,terminal_price=1.):
    """Explicit min-charge storage planning for a given forecast demand.
    Future heat and deadlines are predictions; no evaluator future labels.
    Use an achievable near-term reserve; never use a negative boiler charge."""
    plant.validate();load=np.asarray(future_heat if future_heat is not None else [],float)
    if np.any(~np.isfinite(load)) or np.any(load<0) or not all(map(math.isfinite,(T,ambient,heat_now,reserve_temp))):return None
    # Compare legal setpoints against identical predicted load, storage and
    # future continuation. Charge energy is always positive physical input.
    def step(t,goal,heat):
        loss=plant.UA_W_K*max(0.,t-ambient)
        q=max(0.,min(plant.C_J_K*plant.rate_K_min/60.,plant.C_J_K*(goal-t)/dt+heat+loss))
        return t+dt*(q-heat-loss)/plant.C_J_K,q
    reserve=float(np.clip(reserve_temp,310.,350.));opts=[]
    for setpoint in np.unique(np.clip(np.r_[310.,reserve,np.arange(315.,351.,5.),T],310.,350.)):
        t,q=step(T,setpoint,heat_now);cost=q*dt
        for demand in load:
            t,charge=step(t,reserve,float(demand));cost+=charge*dt
        deficit=max(0.,reserve-t)*plant.C_J_K
        cost+=terminal_price*deficit
        opts.append((cost,setpoint,t))
    return min(opts,key=lambda x:(x[0],x[1]))

def horizon_plant_candidates(plant,T,ambient,Tair,air_capacity,desired_heat,future_heat=(),reserve_temp=310.):
    """Shadow candidate menu: service equivalence and minimum feasible pressure
    at distinct delivered water temperatures; price actual input/terminal
    storage instead of the commanded temperature gap. Active-policy use still
    requires verified plant constants, slew and feedback; no SG7 active demand."""
    plant.validate();Q=np.asarray(desired_heat,float)
    out=[]
    for target in np.unique(np.r_[np.arange(310.,351.,2.5),float(np.clip(T,310.,350.))]):
        flow=min_pressure_equal_heat(plant,target,Tair,air_capacity,Q)
        if flow is None:continue
        dp,valves,pump=flow
        plan=choose_charge_target(plant,T,ambient,float(Q.sum()),future_heat= future_heat,reserve_temp=max(reserve_temp,target))
        if plan is None:continue
        out.append({'temperature_K':float(target),'pressure_bar':dp,'valves':valves,'pump_W':pump,'charge_plan':plan})
    return out

def plan_hot_water_trajectory(plant,T,ambient,Tair,air_capacity,desired_heat,
                              energy_price,gas_price,dt=300.,terminal_reserve=310.,
                              temp_bin=.25,maximum_states=120):
    """Causal forecast-driven finite-horizon plant controller.

    Each candidate uses ACTUAL stored T for current coil delivery, not the
    commanded setpoint. The next tank temperature follows exact enthalpy
    balance with nonnegative, capacity-limited charge. Pressure is reset to
    the minimum that delivers the requested coil heat. A node is pruned only
    by a temperature-bin dominance approximation; the retained state itself
    stays exact, with no free energy from rounding.
    Returns a candidate plan, not an instruction to use unverified plant
    parameters or unsupported demand forecasts in a live controller.
    """
    plant.validate()
    Q=np.asarray(desired_heat,float);S=np.asarray(Tair,float);A=np.asarray(air_capacity,float)
    U=np.asarray(ambient,float);we=np.asarray(energy_price,float);wg=np.asarray(gas_price,float)
    if Q.ndim!=2 or Q.shape!=S.shape or Q.shape!=A.shape or Q.shape[1]!=len(plant.kv):return None
    H=len(Q)
    if H<1 or U.shape!=(H,) or we.shape!=(H,) or wg.shape!=(H,) or not np.isfinite(np.r_[Q.ravel(),S.ravel(),A.ravel(),U,we,wg,T,dt,terminal_reserve]).all():return None
    if np.any(Q<0) or np.any(A<0) or np.any(we<0) or np.any(wg<0) or dt<=0 or temp_bin<=0 or maximum_states<1:return None
    # state (exact T, cost, tuple of prior decisions)
    nodes=[(float(T),0.,())]
    for h in range(H):
        bins={}
        active=bool(np.any(Q[h]>1e-8))
        for t,cost,path in nodes:
            flow=min_pressure_equal_heat(plant,t,S[h],A[h],Q[h])
            if flow is None:continue
            dp,valves,pump=flow
            loss=plant.UA_W_K*max(0.,t-U[h]);coil=float(Q[h].sum())
            # At no coil demand the common run command may remain off, or
            # charge with closed valves (zero pump flow and power).
            action_goals=[(True,float(v))for v in np.unique(np.clip(np.r_[np.arange(310,351,2.5),t,terminal_reserve],310,350))]
            if not active:action_goals.insert(0,(False,310.))
            for enabled,target in action_goals:
                want=plant.C_J_K*(target-t)/dt+coil+loss
                charge=max(0.,min(plant.C_J_K*plant.rate_K_min/60.,want)) if enabled else 0.
                tnew=t+dt*(charge-coil-loss)/plant.C_J_K
                if not math.isfinite(tnew) or tnew<270 or tnew>350.01:continue
                rate_cost=dt/3.6e6*(we[h]*pump+wg[h]*charge)
                # A warmer state is useful future service, but never subtract
                # energy from the objective or charge for storage twice.
                cnew=cost+rate_cost
                z={'enabled':enabled,'target_K':target,'tank_start_K':t,'tank_end_K':tnew,
                   'pressure_bar':dp,'valves':valves.copy(),'coil_W':coil,'pump_W':pump,'charge_W':charge,'loss_W':loss,
                   'residual_J':plant.C_J_K*(tnew-t)-dt*(charge-coil-loss)}
                key=round(tnew/temp_bin);old=bins.get(key)
                if old is None or cnew<old[1]:bins[key]=(tnew,cnew,path+(z,))
        if not bins:return None
        # Maintain diverse temperature states, retaining exact states and
        # a nonnegative estimate of terminal storage deficit for pruning.
        vals=list(bins.values());price=float(np.min(wg[h:]))
        vals.sort(key=lambda q:q[1]+price*plant.C_J_K*max(0.,terminal_reserve-q[0])/3.6e6)
        nodes=vals[:maximum_states]
    terminal_price=float(wg[-1])
    winner=min(nodes,key=lambda q:q[1]+terminal_price*plant.C_J_K*max(0.,terminal_reserve-q[0])/3.6e6)
    return {'path':winner[2],'operating_cost':winner[1],
            'terminal_deficit_cost':terminal_price*plant.C_J_K*max(0.,terminal_reserve-winner[0])/3.6e6,
            'end_K':winner[0]}
