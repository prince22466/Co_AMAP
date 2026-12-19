"""One-solve heat routing diagnostic on an unchanged, seeded P23 physical trace.

This is not a controller or a benchmark. It chooses late rooms with hindsight,
uses recorder-only sensors, and solves independent, fixed-state counterfactuals
only during the 12 solves before the first occupied reward in the saved trace.
"""
from argparse import ArgumentParser
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

AIR = 1.2072  # 1006 J/(kg K) * 1.2 kg/m3, converted to kW.
WATER = 4180.0  # kJ/(m3 K)
KWH = 1.0 / 12.0


def step(m, t, plant, ah, reward, idx, target):
    f0, q0, s, w = plant.T.copy()
    q0 *= .001
    r, p0, _, total = ah.T
    go = p0 > 0
    f0[~go[idx]] = 0.  # remove the numerical off-flow sentinel
    assert np.abs(q0[~go[idx]]).max(initial=0.) < 1e-9
    wg = np.maximum(0., w - s)
    cold = AIR * (t - s)
    air_limit = AIR * np.maximum(0., np.minimum(w, m["discharge"]) - s)
    fw = 1. / (WATER * np.maximum(wg, 1e-9))
    eff = float(m["pump_eff"])
    # Actual valve flow is at least the implied uncapped flow. Since
    # pump W = 1e5*dp*flow/eff, this is an UPPER bound on baseline dp.
    ub_dp = np.clip(reward[1] * eff / max(1e-12, 1e5 * (fw @ q0)), 0., 20.)
    kvq = WATER * np.asarray(m["kv"]) / 3600. * wg
    max_air = np.asarray(m["design_flow"]) / np.sqrt(m["design_pa"])
    mfrac = np.asarray(m["damper_floor"])
    efan = np.asarray(m["ahu_fan_eff"])
    p_min = np.asarray(m["ahu_floor"],dtype=float).copy()
    np.maximum.at(p_min,idx,(f0 / max_air) ** 2)
    p_min[~go] = 0.
    fixed_air_fan_pressure_saving_kw = .001 * float(f0 @ (np.maximum(0.,p0-p_min)*(2.-r)/efan)[idx])
    net0 = q0 - cold * f0
    net = np.concatenate((-np.diag(cold), np.eye(len(f0))), axis=1)
    group = np.eye(len(p0))[idx].T
    zz = np.zeros_like(f0)
    # Check that the retained flows use exactly the same AHU total and
    # that the fan meter is reproduced at the frozen state.
    np.testing.assert_allclose(group @ f0, total, atol=1e-3, rtol=0.)
    np.testing.assert_allclose(
        f0 @ (p0*(2.-r)/efan)[idx], reward[2], atol=.05, rtol=0.,
    )
    assert abs(reward[3]) < .02, "consider compressor dependence for a warm case"
    cap0 = np.minimum(air_limit*f0, kvq*np.sqrt(ub_dp))
    assert np.max(q0-cap0) < .02
    cap0 = np.maximum(cap0,q0)
    # Outer bound for fixed-air extra reheat, before funding donors.
    diag_fixed = cap0-q0

    def solve(p, dp, preserve_oa):
        fhi = np.sqrt(p[idx]) * max_air
        flo = fhi * mfrac
        if preserve_oa:
            flo = np.maximum(flo,f0)
        if np.any(flo > fhi + 2e-6):
            return None
        flo = np.minimum(flo,fhi)
        p_f = .001 * (p*(2.-r)/efan)[idx]
        p_w = 100. * dp * fw / eff
        n = len(flo)
        objective = -net[target].sum(axis=0)
        aub = np.vstack((
            np.c_[-np.diag(air_limit),np.eye(n)],
            np.c_[group,np.zeros_like(group)],
            np.r_[zz,np.ones(n)],
            np.r_[p_f,p_w],
            -net,
        ))
        bub = np.r_[np.zeros(n),m["ahu_max_flow"],q0.sum(),reward[1:3].sum()/1000.,-net0]
        # All room net heat at original post-solve T is non-decreasing.
        # Changes in the ducts' cooling coefficients make a fresh thermal solve
        # necessary for temperatures; this screen makes no trajectory claim.
        res = linprog(objective, A_ub=aub, b_ub=bub,
                      A_eq=net[~target], b_eq=net0[~target],
                      bounds=list(itertools.chain(zip(flo,fhi),zip(zz,kvq*np.sqrt(dp)))),
                      method="highs")
        if not res.success:
            return None
        assert np.max(aub@res.x - bub)<1e-6
        f,q = res.x.reshape(2,-1)
        return dict(extra_net_kw=np.maximum(0.,net@res.x-net0), coil_delta_kw=float(q.sum()-q0.sum()),
                    fan_delta_kw=float(p_f@f-reward[2]/1000.),
                    pump_delta_kw=float(p_w@q-reward[1]/1000.),
                    pressure_pa=p.tolist(),water_pressure_bar=float(dp),flows_m3_s=f)

    out = {}
    grid_dp=np.unique(np.clip(np.r_[ub_dp*np.array([.50,.75,.9,.99,1.,1.05,1.20,1.4]),20.],0.,20.))
    for mode in ("fixed_pressure_preserve_oa","fixed_pressure_min_damper","finite_pressure_preserve_oa","finite_pressure_min_damper"):
        preserve_oa=mode.endswith("preserve_oa")
        ps=[p0]
        if mode.startswith("finite"):
            for i in np.unique(idx[target]):
                if not go[i]:
                    continue
                for factor in (1.10,1.25,1.5,2.,3.):
                    p=p0.copy()
                    p[i]=min(2000.,p[i]*factor)
                    ps.append(p)
                # Lower other running groups with spare damper headroom could
                # help; this finite pressure grid deliberately does not test it.
        zero=dict(extra_net_kw=np.zeros_like(f0),coil_delta_kw=0.,fan_delta_kw=0.,
                  pump_delta_kw=0.,pressure_pa=p0.tolist(),water_pressure_bar=None,flows_m3_s=f0)
        best=zero
        feasible=0
        for p in ps:
            for dp in grid_dp:
                val=solve(p,dp,preserve_oa)
                if val is None:
                    continue
                feasible+=1
                if val["extra_net_kw"][target].sum()>best["extra_net_kw"][target].sum()+1e-8:
                    best=val
        best.update(candidates=len(ps)*len(grid_dp),feasible=feasible,
                    room_oa_declines=int(np.count_nonzero(best["flows_m3_s"]<f0-1e-7)))
        out[mode]=best
    # Independent damper opening diagnostic: same pressure and current AHU
    # flow cap, with all other room commands, temperatures and flows frozen.
    free=np.maximum(0.,np.asarray(m["ahu_max_flow"])-total)
    f_hi=np.maximum(f0,np.minimum(np.sqrt(p0[idx])*max_air,f0+free[idx]))
    cap=np.maximum(q0,np.minimum(air_limit*f_hi,kvq*np.sqrt(ub_dp)))
    f_need=np.clip(cap/np.maximum(air_limit,1e-9),f0,f_hi)
    net_cap=cap-q0-cold*(f_need-f0)
    return dict(pump_pressure_upper_bar=float(ub_dp),coil0_kw=q0,
                fixed_air_fan_pressure_saving_kw=fixed_air_fan_pressure_saving_kw,
                fixed_air_upper_extra_coil_kw=diag_fixed,
                fixed_pressure_raise_damper_upper_extra_net_kw=np.maximum(0.,net_cap),rows=out)


def analyze(path):
    with np.load(path,allow_pickle=False) as z:
        m=json.loads(str(z["metadata"]))
        assert m["header_resistance"]==0.
        assert m["row"]["steps"] == 432
        end=int(np.flatnonzero((z["occupancy"]>0).any(axis=1))[0])+1
        assert end==288
        start=end-12
        post=z["post"][start:end]
        initial=z["pre"][start]
        area=np.asarray(m["room_area"])
        people=z["occupancy"][end-1:end+11].sum(axis=0)
        ids=np.asarray(m["vav_ids"])
        ahus=np.asarray(m["ahu_ids"])
        idx=np.array([list(ahus).index(x) for x in m["room_ahu"]])
        ix=np.argsort(post[-1])[:4]
        target=np.isin(np.arange(len(ids)),ix)
        def ranks(decision):
            # The next observation sees VAV temperature sampled just before
            # the preceding solve. That is pre[decision-1], not pre[decision].
            observed=z["pre"][decision-1]
            proxy=np.argsort(np.maximum(0.,294.-observed)*area)[-5:][::-1]
            cold=np.argsort(observed)[:5]
            return dict(observed_solve_1based=decision, decision_solve_1based=decision+1,
                        area_deficit_top5=ids[proxy].tolist(),
                        area_deficit_top4_overlap=int(np.intersect1d(proxy[:4],ix).size),
                        area_deficit_top5_overlap=int(np.intersect1d(proxy,ix).size),
                        temperature_only_top5=ids[cold].tolist(),
                        temperature_only_top5_overlap=int(np.intersect1d(cold,ix).size))
        rank=dict(metric="geometry controlled-cell count times lagged sensor deficit below 294 K; assumes equal nominal coils",
                  nominal_preheat=ranks(start), twenty_minutes_earlier=ranks(start-4))
        rows=[step(m,t,pl,ah,r,idx,target) for t,pl,ah,r in
              zip(post,z["plant"][start:end],z["ahus"][start:end],z["rewards"][start:end],strict=True)]
    rooms=[]
    for j in ix:
        rooms.append(dict(room_id=ids[j],ahu_id=ahus[idx[j]],deadline_k=float(post[-1,j]),
             area_cv_count=int(area[j]), initial_k=float(initial[j]),
             first_occupied_hour_person_steps=float(people[j]),
             baseline_coil_kwh=KWH*sum(row["coil0_kw"][j] for row in rows),
             fixed_air_upper_extra_coil_kwh=KWH*sum(row["fixed_air_upper_extra_coil_kw"][j] for row in rows),
             fixed_pressure_open_damper_unfunded_optimistic_extra_net_kwh=KWH*sum(
                 row["fixed_pressure_raise_damper_upper_extra_net_kw"][j] for row in rows)))
    policies={}
    for mode in rows[0]["rows"]:
        v=[row["rows"][mode] for row in rows]
        policies[mode]=dict(
             screened=sum(row["candidates"] for row in v),
             feasible=sum(row["feasible"] for row in v),
             improving_steps=sum(float(row["extra_net_kw"][target].sum())>1e-6 for row in v),
             extra_net_heat_kwh_by_target=dict(zip(ids[ix],
                 np.sum([row["extra_net_kw"][ix] for row in v],axis=0)*KWH,strict=True)),
             coil_delta_kwh=KWH*sum(row["coil_delta_kw"] for row in v),
             fan_delta_kwh=KWH*sum(row["fan_delta_kw"] for row in v),
             pump_delta_kwh=KWH*sum(row["pump_delta_kw"] for row in v),
             room_step_oa_declines=sum(row["room_oa_declines"] for row in v),
             air_pressure_changed_steps=sum(not np.array_equal(a,b) for a,b in
                 zip([row["pressure_pa"] for row in v],
                     [row["rows"]["fixed_pressure_preserve_oa"]["pressure_pa"] for row in rows],strict=True)))
    return dict(scenario=m["row"]["scenario"],hours=1,one_based_steps=[start+1,end],
        seeds=m["seeds"],trace_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        config_sha256=m["config_sha256"],targets=rooms,scenarios=policies,
        total_reference_window_coil_kwh=KWH*sum(row["coil0_kw"].sum() for row in rows),
        same_air_minimum_pressure_fan_headroom_kwh=KWH*sum(row["fixed_air_fan_pressure_saving_kw"] for row in rows),
        causal_static_ranking=rank,
        scope=("Hindsight targets are 4 lowest deadline room temperatures. Independent frozen origins; no deployment, no training or paired loss measurement. "
               "Freeze run flags, recirculation, supply and tank temperature. LP maximizes four rooms' combined additional net heat, "
               "preserves other rooms' instantaneous net heat, enforces non-increasing coil and combined fan/pump kW. "
               "Pressure search only considers raising one existing target AHU at a time; it is not a general upper bound. "
               "Strict variants preserve every room's original outside-air supply; relaxed variants only enforce simulator actuator damper floors. "
               "Fixed-air/damper-opening diagnostics are generous, with no energy fund, donor comfort, or pump penalty at inferred pressure upper bound."))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("trace",nargs="+",type=Path)
    p.add_argument("--output",type=Path,required=True)
    opt=p.parse_args()
    opt.output.write_text(json.dumps([analyze(f) for f in opt.trace],allow_nan=False,indent=2)+"\n")
