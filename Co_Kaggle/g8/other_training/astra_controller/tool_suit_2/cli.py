"""tool_suit_2 command line: inspect, compile, compare. Never submits commands."""
from __future__ import annotations
import argparse
import json
import math
import numpy as np
from pathlib import Path
from public_tools import PublicArchive, Registry, load
from physics import Building
from adaptive import Adaptive


def clean(v):
    if isinstance(v,np.ndarray): return clean(v.tolist())
    if isinstance(v,np.generic): return clean(v.item())
    if isinstance(v,dict): return {str(k):clean(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)): return [clean(x) for x in v]
    if isinstance(v,float) and not math.isfinite(v): return None
    return v


def execute(args):
    a=PublicArchive(args.agent_io,args.archive_step)
    r=Registry(a.contract)
    report={"tool_suit":"tool_suit_2","mode":a.mode,"step":a.step,"run_id":a.run_id,"request_id":a.current["request_id"],
            "writes_or_submits_commands":False}
    if args.operation=="compile":
        data=load(args.input)
        if set(data)-{"intents","base","comment","run_id","step","request_id"} or "intents" not in data:
            raise ValueError("invalid compile input keys")
        for k in ("run_id","step","request_id"):
            if k not in data or data[k]!=a.current[k] or (k=="step" and type(data[k]) is not int):
                raise ValueError("compile input must identify current request exactly")
        report.update(r.compile(a.current,data["intents"],data.get("base"),data.get("comment","")))
        return report
    b=Building(a,load(args.parameters) if args.parameters else None)
    if args.operation=="inspect":
        s=b.unpack(a.current)
        report.update({"energy":b.energy(s,s["temp"]),"geometry_source":b.area_source,
                       "parameters":b.params,"parameter_sources":b.param_sources,
                       "note":"Instantaneous public-readings estimate for an equipment state; lagged sensors may not align with meter."})
        return report
    data=load(args.input)
    if set(data)-{"candidates","base","run_id","step","request_id"} or not isinstance(data.get("candidates"),list):
        raise ValueError("invalid compare input keys")
    for k in ("run_id","step","request_id"):
        if k not in data or data[k]!=a.current[k] or (k=="step" and type(data[k]) is not int):
            raise ValueError("compare input must identify current request exactly")
    if not 1<=len(data["candidates"])<=12:
        raise ValueError("provide 1..12 candidate alternatives")
    adaptive=Adaptive(b,a.packets(args.history_steps))
    report.update({"diagnostics":adaptive.diagnostics(),"parameter_sources":b.param_sources,"parameters":b.params,
                   "geometry_source":b.area_source,"candidates":[]})
    listed=set()
    for c in [{"label":"hold","intents":[]}]+data["candidates"]:
        if set(c)!={"label","intents"} or not isinstance(c["label"],str) or not c["label"] or c["label"] in listed:
            raise ValueError("candidate label must be unique nonempty text; 'hold' is reserved")
        listed.add(c["label"])
        command=r.compile(a.current,c["intents"],data.get("base"))
        projected=adaptive.candidate(command["gateway_roundtrip_native"],args.horizon)
        report["candidates"].append({"label":c["label"],"command_preview":command,"forecast":projected})
    base=report["candidates"][0]["forecast"]
    for row in report["candidates"]:
        f=row["forecast"]
        f["delta_from_hold_ahu_kWh"]=f["predicted_ahu_electric_kWh"]-base["predicted_ahu_electric_kWh"]
        f["delta_from_hold_ahu_cost_USD"]=f["predicted_ahu_cost_USD"]-base["predicted_ahu_cost_USD"]
        f["delta_from_hold_ahu_carbon_kg"]=f["predicted_ahu_carbon_kg"]-base["predicted_ahu_carbon_kg"]
    if not args.detail:
        # Keep the default tool result short enough for a controller context.
        for row in report["candidates"]:
            preview=row["command_preview"]
            row["command_preview"]={"intent_preview":preview["intent_preview"]}
            trajectory=row["forecast"]["trajectory"]
            for t in trajectory:
                rooms=t.pop("rooms")
                hot=sorted(rooms.items(),key=lambda x: (x[1]["hot_bound_excursion_K"] if math.isfinite(x[1]["hot_bound_excursion_K"]) else math.inf),reverse=True)
                cold=sorted(rooms.items(),key=lambda x: (x[1]["cold_bound_excursion_K"] if math.isfinite(x[1]["cold_bound_excursion_K"]) else math.inf),reverse=True)
                t["worst_hot_rooms"]=[{"room":r,**d} for r,d in hot[:3]]
                t["worst_cold_rooms"]=[{"room":r,**d} for r,d in cold[:3]]
                t["unsupported_rooms"]=[r for r,d in rooms.items() if not d["historical_feature_support"]]
    report["note"]="Advisory only. No ranking or automatic selection. Unknown plant costs and forecast uncertainty preclude claiming overall loss or safety."
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent-io",type=Path,required=True)
    parser.add_argument("--archive-step",type=int,help="offline replay only: cap history at previously released request")
    parser.add_argument("--parameters",type=Path,help="optional publicly known physics parameter overrides")
    sub=parser.add_subparsers(dest="operation",required=True)
    sub.add_parser("inspect")
    comp=sub.add_parser("compile");comp.add_argument("--input",type=Path,required=True)
    cf=sub.add_parser("compare");cf.add_argument("--input",type=Path,required=True)
    cf.add_argument("--history-steps",type=int,default=1440)
    cf.add_argument("--horizon",type=int,choices=range(1,13),default=6)
    cf.add_argument("--detail",action="store_true",help="include every room and full wire previews")
    a=parser.parse_args()
    try:
        print(json.dumps(clean(execute(a)),allow_nan=False,indent=2))
    except (ValueError,TypeError,KeyError,OSError,np.linalg.LinAlgError,OverflowError) as e:
        parser.exit(2,f"NOT PROJECTED / NOT SENT: {e}\n")


if __name__=="__main__":
    main()
