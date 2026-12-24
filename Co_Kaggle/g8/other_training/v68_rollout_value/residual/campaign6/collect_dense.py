"""Dense factual V68 continuation observations and prospective matched first actions.

No model is loaded. Observation hooks are passive on the native parent; normal
robust-feasible first actions only are forked in prespecified pair cases.
"""
import argparse
import csv
from datetime import datetime, timedelta
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
import traceback
from contextlib import contextmanager
from types import SimpleNamespace
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path[:0] = [str(HERE.parent/"campaign4"), str(HERE.parent/"campaign3"), str(HERE.parent/"campaign2"), str(PROJECT/"collector")]
from collect_active import unique_menu
from collect_panel import regime
from collect_zones import save_zone_scores
import collect
from schema import (FEATURE_SCHEMA, GLOBAL_NAMES, BUILDING_ZONE_NAMES, FOCAL_ZONE_NAMES, CANDIDATE_NAMES,
                    finite_value, vector, room_matrix, validate_features, measured_labels, suffix_labels)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r, allow_nan=False, separators=(",",":"))+"\n" for r in rows))

def read_manifest(path):
    with path.open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    collect.check(len(rows) == len({x["case"] for x in rows}), "duplicate manifest case")
    collect.check(all(r["split"] in ("train", "holdout") and r["pair_panel"] in ("0","1") for r in rows), "invalid split/pair flag")
    collect.check(all(r["split"]!="holdout" or r["pair_panel"]=="1" for r in rows), "blind case lacking paired trial")
    return rows

@contextmanager
def worker_slot(generator_seed):
    if generator_seed is None:
        yield
        return
    # Resource scheduling only. At most one memory-heavy geometry process.
    with Path("/tmp/v68-campaign6-geometry.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)

def source_record(r, data, repo):
    """Pin stock source and earlier generator-only provenance without reading outcomes."""
    scenario = r["scenario"]
    folder = data/"smart_buildings/training_scenarios"/scenario
    names = ("config.gin", "config.yaml", "floor_plan.npy", "zone_map.npy")
    hashes = {k:sha(folder/k) for k in names if (folder/k).is_file()}
    collect.check(all(k in hashes for k in ("config.gin", "floor_plan.npy", "zone_map.npy")), "missing scenario source")
    if r["dataset"] == "stock":
        original = repo/"Co_Kaggle/g8/competition_material/Data/smart_buildings/training_scenarios"/scenario
        collect.check(hashes == {k:sha(original/k) for k in names if (original/k).is_file()}, "stock source changed")
    elif r["dataset"] == "campaign4":
        p = HERE.parent/"campaign4/generation/generated_scenarios.json"
        report = json.loads(p.read_text())
        collect.check(int(r["generator_seed"]) in (701,702), "C6 generated development split changed")
        collect.check(hashes==report["scenario_pairs"][scenario]["files_sha256"], "generated C4 source mismatch")
    elif r["dataset"] == "campaign5":
        p = HERE.parent/"campaign5/generation/generated_screen.json"
        report = json.loads(p.read_text())
        collect.check(int(r["generator_seed"])==904 and report["selected_seed"]!=904, "generated blind seed previously used")
        collect.check(hashes==report["candidates"]["904"]["files_sha256"], "generated blind source mismatch")
    else:
        raise ValueError("unknown source dataset")
    return hashes

def stratified(menu, rng):
    if len(menu)==1:
        return [(menu[0], "only", 1.)]
    half=(len(menu)+1)//2
    return [(rng.choice(xs), kind, 1./len(xs))
            for xs,kind in ((menu[:half],"low_native_score"),(menu[half:],"high_native_score")) if xs]

def _patch_text(src):
    # Campaign3 already patches the exact first _advance forecast. Capture the
    # corresponding physically priced h=0 power and loss (one label, 2 corners).
    anchor = "            total_cost += step_loss\n            x, free = x_next, free_next\n"
    collect.check(src.count(anchor)==1, "first-step proxy anchor changed")
    src = src.replace(anchor,
        """            if h == 0:
                _dense_operating = w_elec[h] * (fan_kw + chill_kw + pump_kw) + w_gas[h] * gas_kw
                self._dense_first_proxy = {
                    "fan_kw": np.broadcast_to(fan_kw, (n_rows,)).reshape(n_cand, 2).copy(),
                    "chill_kw": np.broadcast_to(chill_kw, (n_rows,)).reshape(n_cand, 2).copy(),
                    "pump_kw": np.broadcast_to(pump_kw, (n_rows,)).reshape(n_cand, 2).copy(),
                    "heat_kw": np.broadcast_to(gas_kw, (n_rows,)).reshape(n_cand, 2).copy(),
                    "operating_proxy": _dense_operating.reshape(n_cand, 2).copy(),
                    "comfort_proxy": (step_loss - _dense_operating).reshape(n_cand, 2).copy(),
                    "step_score": step_loss.reshape(n_cand, 2).copy(),
                }
""" + anchor)
    anchor = "        low, high = self.targets(baseline, now, soon, readings[2])\n"
    collect.check(src.count(anchor)==1, "whole-building causal context anchor changed")
    src = src.replace(anchor, anchor+"        self._dense_context_probe(locals())\n")
    anchor = '            self.previous_valves = self._normalized_flow(continuous, indices, baseline.water_pressure)\n        return {"continuous_action": continuous, "discrete_action": discrete}\n'
    collect.check(src.count(anchor)==1, "whole-building command anchor changed")
    src = src.replace(anchor, anchor.replace("        return ", "        self._dense_final_probe(locals())\n        return "))
    return src

def make_loader(branches):
    def make(nb, work, load_controller):
        def patch_load(version, *, path):
            if path != nb:
                doc=json.loads(path.read_text())
                cells=[c for c in doc["cells"] if c.get("cell_type")=="code" and "class TransferPolicy(" in "".join(c["source"])]
                collect.check(len(cells)==1, "unexpected policy notebook layout")
                cells[0]["source"]=_patch_text("".join(cells[0]["source"])).splitlines(keepends=True)
                path.write_text(json.dumps(doc))
            return load_controller(version, path=path)
        native, pristine = save_zone_scores(nb, work, patch_load)
        def new_policy(meta, actions):
            p=native(meta, actions)
            p.actor._dense_context_probe = branches.observe_context
            p.actor._dense_final_probe = branches.observe_command
            return p
        return new_policy, pristine
    return make

class DenseBranches(collect.Branches):
    def __init__(self, a, work, out):
        super().__init__(a,work)
        self.out = out
        self.contexts = {}
        self.exogenous = {}
        self.final_hashes = {}
        self.native = {}
        self.prev_cmd = None
        self.pair_state = None
        self.considered = []
        self.plans = {}
        self.skips = {"warning_or_nonfinite":0}
        self.projection_checks=0
        self.child_expected=None

    def observe_context(self, d):
        """Called only before any AHU dispatch, from real gateway-derived state."""
        actor = d["self"]; b = d["baseline"]; t = self.tick
        n = len(d["temperature"]); na = len(b.ahus)
        collect.check(t not in self.contexts and len(d["outdoor"])==na and n>0, "building context shape mismatch")
        tod, time_valid=finite_value(actor.ctx_hod)
        ppl, ppl_valid=finite_value(actor.ctx_people)
        tank, tank_valid=finite_value(actor.ctx_tank)
        prev_tank, prev_tank_valid=finite_value(actor.previous_tank)
        tank_cmd, tank_cmd_valid=finite_value(actor.last_tank_cmd)
        hours, hours_valid=finite_value(actor.hours_until_next_occupancy)
        instant, instant_valid=finite_value(actor.instant_boiler)
        holiday,_=finite_value(actor.holiday_probability)
        prev_valid = self.prev_cmd is not None and self.prev_cmd["tick"]==t-1 and len(self.prev_cmd["air"])==n
        prev = self.prev_cmd if prev_valid else dict(air=np.zeros(n),intercept=np.zeros(n),valves=np.zeros(n),water_run=0)
        outdoors=np.asarray(d["outdoor"],dtype=float)
        gl=dict(remaining_steps_to_fixed_cutoff=self.args.end_tick-t, hour_sin=math.sin(2*math.pi*tod/24),
            hour_cos=math.cos(2*math.pi*tod/24), hour_valid=time_valid, weekday=actor.ctx_weekday,
            occupied_schedule_now=actor.ctx_now, occupied_schedule_soon=actor.ctx_soon, inferred_empty=actor.ctx_empty,
            inferred_eod_off=actor.ctx_eod_off, observed_people=ppl, people_valid=ppl_valid,
            tank_K=tank, tank_valid=tank_valid, time_until_occupancy_h=hours, time_until_occupancy_valid=hours_valid,
            morning_h=b.morning, evening_h=b.evening, comfort_low_K=b.comfort[0], comfort_high_K=b.comfort[1],
            building_zone_count=n, building_ahu_count=na, outside_mean_K=outdoors.mean(), outside_min_K=outdoors.min(),
            outside_max_K=outdoors.max(), boiler_armed=actor.boiler_armed, instant_boiler=instant,
            instant_boiler_valid=instant_valid, previous_tank_K=prev_tank, previous_tank_valid=prev_tank_valid,
            previous_tank_command_K=tank_cmd, previous_tank_command_valid=tank_cmd_valid, ever_heated=actor.ever_heated,
            log1p_steps_since_heat=math.log1p(actor.heated_steps_ago), previous_command_valid=prev_valid,
            previous_total_air=np.sum(prev["air"]), previous_peak_valve=np.max(prev["valves"]),
            previous_total_intercept=np.sum(prev["intercept"]), previous_water_run=prev["water_run"],
            holiday_probability=holiday, holiday_mode=actor.holiday_mode)
        zone_out=[]; weights=[]; slices=[]; lo=0
        for i, unit in enumerate(b.ahus):
            k=len(unit["zones"])
            s=actor.slices.get(id(unit))
            collect.check(s is not None and s.start==lo and s.stop==lo+k and actor._ahu_index(unit)==i,
                          "focal AHU/room ordering mismatch")
            zone_out.extend([outdoors[i]]*k);weights.extend(actor.areas[id(unit)].tolist())
            slices.append((lo,lo+k));lo+=k
        collect.check(lo==n, "room count mismatch")
        zr=dict(observed_K=d["temperature"],modeled_current_K=d["current"],idle_K=d["idle"],
                gain=actor.response.gain,memory=actor.response.memory,sigma=actor.response.sigma,
                target_low_K=d["low"],target_high_K=d["high"],outdoor_K=zone_out,
                area_share_within_ahu=weights,previous_air=prev["air"],previous_intercept=prev["intercept"],
                previous_valve=prev["valves"],previous_command_valid=prev_valid,focal_ahu=0)
        self.contexts[t]=dict(global_features=vector(gl,GLOBAL_NAMES),
            building_zone_features=room_matrix(zr,BUILDING_ZONE_NAMES,n),slices=slices,
            temperature=np.asarray(d["temperature"],dtype=float).tolist())
        # Measured schedule sensor and outside weather (not inferred state).
        self.exogenous[t]=dict(outdoors=outdoors.tolist(), readings=[list(finite_value(v)) for v in d["readings"]],
                             time=[tod,time_valid],dow=list(finite_value(d["dow"])))

    def feature_row(self, d, j, inc, role):
        a=self.args; t=self.tick; actor=d["self"]; ahu=int(actor._cur_ahu_idx)
        ctx=self.contexts[t]; sl=d["sl"]; lo,hi=ctx["slices"][ahu]
        collect.check((lo,hi)==(sl.start,sl.stop), "focal slice mismatch")
        n=hi-lo
        z=dict(observed_K=ctx["temperature"][lo:hi],current_K=d["current"],idle_K=d["idle"],
               gain=d["gain"],memory=d["mem"],sigma=d["sig"],target_low_K=d["low"],target_high_K=d["high"],
               comfort_low_K=d["real_low"],comfort_high_K=d["real_high"],rollout_low_K=d["roll_low"],
               rollout_high_K=d["roll_high"],vacant_inferred=d["vacant"],area_weight=d["w_area"],
               demand=d["demand"],lower_demand=d["lower"],safe_margin_K=d["safe_margin"],
               candidate_air=d["air0"][j],candidate_valve=d["valve0"][j],candidate_damper=d["dampers"][j])
        forecast=actor._observed_zone_forecast
        p=actor._dense_first_proxy
        proxy_mat_shape=(len(d["costs"]),2)
        for key in ("next_K","free_next_K","net_heat_kw","reheat_kw","supply_K"):
            collect.check(forecast[key].shape==(*proxy_mat_shape,n),"first-step forecast shape mismatch")
            for c in range(2):z[f"{key}_c{c}"]=forecast[key][j,c]
        cand=dict(run=d["run0"][j],sat_K=d["sat0"][j],recirc=d["recirc0"][j],peak=d["peak0"][j],
                  return_K=d["returning"],outside_K=d["outside"],w_elec0=d["w_elec"][0],w_gas0=d["w_gas"][0],
                  forecast_occupied_step0=d["occ"][0])
        for key in ("fan_kw","chill_kw","pump_kw","heat_kw","operating_proxy","comfort_proxy","step_score"):
            collect.check(p[key].shape==proxy_mat_shape,"first-step proxy shape mismatch")
            for c in range(2):cand[f"{key}_c{c}"]=p[key][j,c]
        for c in range(2):
            collect.check(math.isclose(cand[f"operating_proxy_c{c}"]+cand[f"comfort_proxy_c{c}"],cand[f"step_score_c{c}"],
                                       abs_tol=1e-12,rel_tol=1e-12),"first-step proxy sum mismatch")
        whole=np.asarray(ctx["building_zone_features"],dtype=float).copy()
        whole[lo:hi,BUILDING_ZONE_NAMES.index("focal_ahu")]=1.
        layout,weather=a.scenario.split("/")
        row=dict(split=a.split,case=a.case,layout=layout,weather=weather,date=a.start.split()[0], reset_at=a.start,
                 state_id=f"{a.case}:{t}:{ahu}",tick=t,ahu=ahu,load=regime(d),role=role,
                 candidate_index=j,incumbent_index=inc,candidate_template=d["labels"][j],native_score=float(d["costs"][j]),
                 raw_argmin_index=int(np.argmin(d["costs"])),remaining_steps=a.end_tick-t,
                 building_zone_count=len(whole),focal_zone_count=n,room_slice=[lo,hi],
                 **FEATURE_SCHEMA,global_features=ctx["global_features"],building_zone_features=whole.tolist(),
                 focal_zone_features=room_matrix(z,FOCAL_ZONE_NAMES,n),candidate_features=vector(cand,CANDIDATE_NAMES))
        validate_features(row)
        return row

    def hook(self,d):
        inc=int(d["best_idx"]);a=self.args;t=self.tick
        if self.child or t<a.warm:
            return inc
        if d["forecast_risk"] or not np.isfinite(d["costs"][inc]):
            self.skips["warning_or_nonfinite"]+=1
            return inc
        row=self.feature_row(d,inc,inc,"native")
        key=(t,row["ahu"])
        collect.check(key not in self.native,"duplicate candidate hook")
        self.native[key]=row
        if not a.pair_panel or self.pair_state is not None or t>=a.probe_steps:
            return inc
        menu,eligible=unique_menu(d)
        if not menu:
            return inc
        rng=random.Random(f"{a.case}:{a.seed}:{t}:{row['ahu']}:c6-random")
        u=rng.random();self.considered.append(dict(tick=t,ahu=row["ahu"],candidate_count=len(menu),draw=u,p_include=.30))
        if u>=.30:
            return inc
        picked=stratified(menu,rng)
        self.pair_state=dict(state_id=row["state_id"],tick=t,ahu=row["ahu"],native_index=inc,
            native_menu_indices=menu,native_menu_scores=[float(d["costs"][j]) for j in menu],
            finite_distinct_candidate_indices=eligible,selected_indices=[j for j,_,_ in picked],
            selection=[dict(candidate_index=j,stratum=kind,probability=prob) for j,kind,prob in picked],
            p_include=.30,draw=u)
        for j,kind,prob in picked:
            self.plans[j]=self.feature_row(d,j,inc,"alternative")
        self.samples=list(self.plans.values())
        from numba import _helperlib as rlib
        streams=(rlib.rnd_get_np_state_ptr,rlib.rnd_get_py_state_ptr)
        py, numpy=random.getstate(),np.random.get_state()
        jit=[rlib.rnd_get_state(ptr()) for ptr in streams]
        for kind,j in [("noop",inc),*((f"alt-{j}",j) for j,_,_ in picked)]:
            pid=os.fork()
            if pid==0:
                self.child=(t,kind);self.trace=[]
                self.child_expected=row if j==inc else self.plans[j]
                self.contexts={t:self.contexts[t]}
                self.exogenous={t:self.exogenous[t]}
                self.final_hashes={}
                self.projection_checks=0
                random.setstate(py);np.random.set_state(numpy)
                for ptr,seedstate in zip(streams,jit):rlib.rnd_set_state(ptr(),seedstate)
                return j
            collect.check(collect.wait_child(pid,a.arm_timeout)==0,f"C6 {kind} fork failed")
        return inc

    def observe_command(self,d):
        """Journal causal previous command, confirm local requested airflow/reheat."""
        t=self.tick
        act={"continuous_action":d["continuous"],"discrete_action":d["discrete"]}
        self.final_hashes[t]=collect.digest(act)
        expected = [self.child_expected] if self.child and t==self.child[0] else (
            [] if self.child else [r for (tick,_),r in self.native.items() if tick==t])
        for row in expected:
            lo,hi=row["room_slice"]
            z=np.asarray(row["focal_zone_features"])
            unit=d["baseline"].ahus[row["ahu"]]
            cand=np.asarray(row["candidate_features"])
            run=int(cand[CANDIDATE_NAMES.index("run")])
            collect.check(int(d["discrete"][unit["run"]])==run,"chosen run command mismatch")
            for field,key in (("air","candidate_air"),("valves","candidate_valve")):
                collect.check(np.allclose(d[field][lo:hi], z[:,FOCAL_ZONE_NAMES.index(key)],atol=1e-10,rtol=1e-10),
                              "chosen AHU air/valve request mismatch")
            if run:
                for field,val in (
                    ("pressure",np.clip(.2*cand[CANDIDATE_NAMES.index("peak")]**2-1,-1,1)),
                    ("supply",np.clip((cand[CANDIDATE_NAMES.index("sat_K")]-295)/10,-1,1)),
                    ("recirc",np.clip(2*cand[CANDIDATE_NAMES.index("recirc")]-1,-1,1))):
                    collect.check(math.isclose(float(d["continuous"][unit[field]]),float(val),abs_tol=1e-7),"chosen continuous command mismatch")
                expected_damper=np.clip(2*z[:,FOCAL_ZONE_NAMES.index("candidate_damper")]-1,-1,1)
                actual=[d["continuous"][zone["damper"]] for zone in unit["zones"]]
                collect.check(np.allclose(actual,expected_damper,atol=1e-7,rtol=1e-7),"chosen damper command mismatch")
            self.projection_checks+=1
        self.prev_cmd=dict(tick=t,air=np.array(d["air"],copy=True),intercept=np.array(d["intercept"],copy=True),
                           valves=np.array(d["valves"],copy=True),water_run=int(d["discrete"][d["baseline"].water_run]))

    def _attached_audit(self, row, contexts):
        lo,hi=row["room_slice"];t=row["tick"]
        return {f"observed_sensor_next{k if k==2 else ''}_K":contexts[t+k]["temperature"][lo:hi] if t+k in contexts else None
                for k in (1,2)}

    def finish_child(self):
        if not self.child:
            return
        start,kind=self.child
        for t,hash_ in self.final_hashes.items():
            collect.check(hash_==self.trace[t-start]["action"],"fork gateway digest mismatch")
        collect.check(self.projection_checks==1,"fork first candidate command not checked")
        result=dict(trace=self.trace, exogenous=self.exogenous,
                    # Retain actual next sensor measurements only for audit.
                    observed={k:{"temperature":v["temperature"]} for k,v in self.contexts.items() if start<k<=start+2},
                    projection_checks=self.projection_checks)
        self.trace_path(start,kind).write_text(json.dumps(result,allow_nan=False))
        os._exit(0)

    def build_outputs(self):
        a=self.args
        collect.check(len(self.trace)==a.end_tick and self.projection_checks==len(self.native),"native dense projection count mismatch")
        collect.check(datetime.fromisoformat(self.trace[-1]["end"]).replace(tzinfo=None)==a.fixed_end,"fixed endpoint mismatch")
        for t,hash_ in self.final_hashes.items():
            collect.check(hash_==self.trace[t]["action"],"native final gateway digest mismatch")
        labels=suffix_labels(self.trace)
        factual=[]
        for (t,ahu),feat in sorted(self.native.items()):
            row=dict(feat,**labels(t),**self._attached_audit(feat,self.contexts),
                     emitted_action_sha256=self.trace[t]["action"],observation_after_sha256=self.trace[t]["obs"])
            factual.append(row)
        collect.check(factual, "no normal feasible factual candidate hook reached")
        factual_by_key={(r["tick"],r["ahu"]):r for r in factual}
        rows=[];receipts=[];noops=0;paired_traces={}
        if self.pair_state is not None:
            t=self.pair_state["tick"];ahu=self.pair_state["ahu"];base=self.trace[t:]
            noop=json.loads(self.trace_path(t,"noop").read_text())
            paired_traces["noop"]=noop
            matched_exog={str(k):v for k,v in self.exogenous.items() if k>=t}
            collect.check(noop["trace"]==base and noop["exogenous"]==matched_exog, "native exact no-change parity failure")
            native=factual_by_key[t,ahu]
            seen={base[0]["action"]}
            attempts=[]
            for j,row in self.plans.items():
                item=json.loads(self.trace_path(t,f"alt-{j}").read_text())
                paired_traces[f"alt-{j}"]=item
                alt=item["trace"]
                collect.check(len(alt)==len(base) and all(x["occ_hash"]==y["occ_hash"] and x["end"]==y["end"] for x,y in zip(base,alt)),
                    "exogenous occupancy/timestamp mismatch")
                # Common outside/weather and raw observed headcount/schedule.
                # If a changed action causes a native context-hook bypass, absence
                # is reported, not invented; common available observations must match.
                common=set(item["exogenous"])&set(matched_exog)
                collect.check(all(item["exogenous"][k]==matched_exog[k] for k in common),"observed weather/schedule mismatch")
                attempt=dict(candidate_index=j,first_action_sha256=alt[0]["action"],
                             compared_exogenous_ticks=len(common),missing_exogenous_ticks=len(set(item["exogenous"])^set(matched_exog)))
                if alt[0]["action"] in seen:
                    attempt["status"]="duplicate_gateway";attempts.append(attempt);noops+=1;continue
                seen.add(alt[0]["action"])
                attempt["status"]="paired";attempts.append(attempt)
                obs={int(k):v for k,v in item["observed"].items()}
                challenger=dict(row,**measured_labels(alt,0,len(alt)),**self._attached_audit(row,obs),
                                emitted_action_sha256=alt[0]["action"],observation_after_sha256=alt[0]["obs"])
                pair=dict(split=a.split,case=a.case,layout=native["layout"],weather=native["weather"],
                          state_id=native["state_id"],candidate_index=j,incumbent=native,challenger=challenger)
                ev=dict(state_id=native["state_id"],candidate_id=j,matched_noop_steps=len(noop["trace"]),
                        components=list(collect.COMPONENTS),next_opening=None)
                for k,n in (("10",10),("48",48),("end",len(base))):
                    if n<=len(base):
                        pair[f"adv_{k}"],ev[f"outcome_{k}"]=collect.label(base,alt,n)
                    else:
                        pair[f"adv_{k}"]=ev[f"outcome_{k}"]=None
                opening=collect.verified_opening(base)
                ev["safety"]={k:dict(full=collect.safety_window(path),
                                     opening_first_hour=collect.safety_window(path[opening:opening+12]) if opening is not None else None)
                              for k,path in (("incumbent",base),("challenger",alt))}
                if opening is not None:
                    ev["next_opening"]=dict(opening_tick_end=base[opening]["end"], **ev["outcome_end"])
                pair["outcome_receipt"]=ev
                rows.append(pair);receipts.append(ev)
            self.pair_state.update(attempts=attempts,retained_alternatives=len(rows),matched_noop_steps=len(base),
                                   base_first_action_sha256=base[0]["action"])
        write_jsonl(self.out/"factual.jsonl",factual)
        write_jsonl(self.out/"native_trace.jsonl",self.trace)
        (self.out/"native_exogenous.json").write_text(json.dumps(self.exogenous,allow_nan=False,separators=(",",":")))
        (self.out/"native_sensor_observed.json").write_text(json.dumps({k:{"temperature":v["temperature"],"slices":v["slices"]} for k,v in self.contexts.items()},allow_nan=False,separators=(",",":")))
        (self.out/"paired_trace.json").write_text(json.dumps(paired_traces,allow_nan=False,separators=(",",":")))
        self.factual_count=len(factual)
        return rows,receipts,noops

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--data-root",type=Path,required=True)
    p.add_argument("--manifest",type=Path,default=HERE/"manifest.tsv")
    p.add_argument("--case",required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    matches=[r for r in read_manifest(args.manifest) if r["case"]==args.case]
    collect.check(len(matches)==1,"case missing or ambiguous")
    r=matches[0]
    start=datetime.fromisoformat(r["start"])
    fixed=datetime.combine(start.date()+timedelta(days=1),datetime.strptime("10:05","%H:%M").time())
    end_tick=int((fixed-start).total_seconds()//300)-1 # pinned evaluator's step timestamps
    collect.check(end_tick>int(r["probe_steps"])+48,"fixed horizon too short")
    a=SimpleNamespace(repo=args.repo.resolve(),case=r["case"],scenario=r["scenario"],split=r["split"],
        start=r["start"],seed=int(r["seed"]),samples=2,warm=8,spacing=1,probe_steps=int(r["probe_steps"]),
        end_tick=end_tick,fixed_end=fixed,safety_details=True,arm_timeout=2400,pair_panel=r["pair_panel"]=="1",
        generator_seed=int(r["generator_seed"]) if r["generator_seed"] else None)
    root=args.data_root.resolve()
    src_hashes=source_record(r,root,a.repo)
    args.out.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(a.repo))
    from Co_Kaggle.g8.rl.common import simulator as sim
    sim.default_data_root=lambda:root
    with worker_slot(a.generator_seed), tempfile.TemporaryDirectory() as tmp:
        b=DenseBranches(a,Path(tmp),args.out.resolve())
        collect.make_policies=make_loader(b)
        try:
            collect.simulate(a,args.out.resolve(),Path(tmp),b)
        except BaseException:
            if b.child:
                traceback.print_exc();os._exit(2)
            raise
    p=args.out/"receipt.json"
    rec=json.loads(p.read_text())
    rec.update(case=a.case,split=a.split,cohort=r["cohort"],dataset=r["dataset"],source_files_sha256=src_hashes,
               generator_seed=a.generator_seed,fixed_end_sim_clock=fixed.isoformat(),
               manifest_sha256=sha(args.manifest),factual_rows=b.factual_count,
               factual_sha256=sha(args.out/"factual.jsonl"),pairs_sha256=sha(args.out/"pairs.jsonl"),
               trace_sha256=sha(args.out/"native_trace.jsonl"),exogenous_sha256=sha(args.out/"native_exogenous.json"),
               sensor_observed_sha256=sha(args.out/"native_sensor_observed.json"),paired_trace_sha256=sha(args.out/"paired_trace.json"),
               pair_panel=a.pair_panel,pair_state=b.pair_state,considered_state_events=b.considered,
               skips=b.skips,pristine_parent_action_checks=a.end_tick,projection_checks=b.projection_checks)
    p.write_text(json.dumps(rec,indent=2,allow_nan=False)+"\n")
    print(f"{b.factual_count} factual normal candidate states, {rec['pairs']} real matched first-action alternatives")

if __name__=="__main__":
    main()
